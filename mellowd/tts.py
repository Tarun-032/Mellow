"""Text to speech on device with KittenTTS 2 Nano or Kokoro-82M, both on ONNX Runtime, or a hosted voice."""

import asyncio
import logging
import re
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Awaitable, Callable
from urllib.parse import quote

import httpx
import numpy as np
import sounddevice as sd

from mellowd import config, errors, kitten, models, perf, wav

log = logging.getLogger("mellowd.tts")

# What Kokoro and Kitten emit. A hosted voice may use any rate
SAMPLE_RATE = 24_000
MAX_CHARS = 180  # force a sentence break past this so speech can start

# A single sentence. Longer than this and the pause is worse than the silence.
CLOUD_TIMEOUT = 30.0

# What to ask each provider for. wav everywhere it is offered
CLOUD_FORMATS = {"openrouter": "pcm"}

# ponytail: assumed only when raw PCM arrives with no rate in the content type.
CLOUD_PCM_RATE = 24_000

# ElevenLabs clamps voice_settings.speed to this range and 422s outside it, but Mellow's slider goes
ELEVEN_SPEED = (0.7, 1.2)
# wav, not the default mp3, for the same reason as _cloud_synth
ELEVEN_FORMAT = "wav_24000"

# The files each on-device engine needs, in models.URLS.
ENGINE_FILES = {
    "kokoro": ("kokoro-v1.0.onnx", "voices-v1.0.bin"),
    "kitten": tuple(kitten.FILES.values()),
}
_engines: dict = {}
_load_lock = threading.Lock()


def available(engine: str) -> bool:
    """True only when every file an engine needs is complete."""
    return all(models.available(name) for name in ENGINE_FILES[engine])


def local_available(cfg: dict | None = None) -> bool:
    """The chosen on-device engine is downloaded."""
    return available((cfg or config.load())["tts"]["local_engine"])


def _open(engine: str, progress):
    paths = [models.ensure(name, progress) for name in ENGINE_FILES[engine]]
    if engine == "kitten":
        return kitten.Kitten(dict(zip(kitten.FILES, paths)))
    from kokoro_onnx import Kokoro

    return Kokoro(str(paths[0]), str(paths[1]))


def _create(engine: str, k, text: str, section: dict, speed: float):
    if engine == "kitten":
        return k.create(text, voice=section["kitten_voice"], speed=speed)
    return k.create(text, voice=section["local_voice"], speed=speed, lang="en-us")


def load(progress=None, cfg: dict | None = None):
    """Download if needed, load once per engine and keep warm."""
    cfg = cfg or config.load()
    engine = cfg["tts"]["local_engine"]
    # Checked before the lock too, so speech never waits behind another engine's download.
    # The files must still be there, or a deleted model would "download" instantly and stay missing.
    if engine in _engines and available(engine):
        return _engines[engine]
    with _load_lock:
        if engine in _engines and available(engine):
            return _engines[engine]
        k = _open(engine, progress)
        # Constructing the model proves nothing — the step 3 CUDA bug hid behind exactly this.
        samples, rate = _create(engine, k, "ready", cfg["tts"], 1.0)
        if samples is None or len(samples) == 0:
            raise RuntimeError(f"{engine} loaded but produced no audio")
        _engines[engine] = k
    log.info("%s ready, %s, %dHz", engine, backend(cfg), rate)
    return k


_MARKDOWN = re.compile(r"[*_`#>|]+")
_EMOJI = re.compile(
    "[" "\U0001f300-\U0001faff" "\U00002600-\U000027bf" "\U0001f1e6-\U0001f1ff" "]+"
)


# Typographic punctuation, mapped to the ASCII a phoneme frontend expects.
_PUNCTUATION = str.maketrans(
    {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "‑": "-", "‒": "-", "–": "-", "—": ",",
        "…": "...", " ": " ", "⁄": "/", "·": " ",
    }
)


# Markers that slipped past main._pass.
_MARKER = re.compile(
    r"\[look\](?![0-9A-Za-z])|\[POINT:[^\]]*\]|\[\s*(?:RE)?SEARCH\s*:[^\]]*\]",
    re.IGNORECASE,
)


def clean_for_speech(text: str) -> str:
    """Small models leak asterisks and emoji despite the prompt banning markdown, and Kokoro will happily"""
    text = text.translate(_PUNCTUATION)
    text = _MARKDOWN.sub("", text)
    text = _MARKER.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


# Requires whitespace or end-of-string after the punctuation
_SENTENCE = re.compile(r"(.*?[.!?…]+[\"')\]]*)(?=\s|$)", re.S)


class SentenceBuffer:
    """Accumulates streamed LLM text and yields whole sentences."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        out = []
        while True:
            m = _SENTENCE.match(self._buf)
            if m:
                out.append(m.group(1).strip())
                self._buf = self._buf[m.end() :].lstrip()
                continue
            # No punctuation in sight
            if len(self._buf) > MAX_CHARS:
                cut = self._buf.rfind(" ", 0, MAX_CHARS) or MAX_CHARS
                out.append(self._buf[:cut].strip())
                self._buf = self._buf[cut:].lstrip()
                continue
            break
        return [s for s in out if s]

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


FIRST_CLAUSE = 80  # synthesis time grows with length; the first clip gates audio


def _first_clause(sentence):
    """A long opening sentence split at its first clause boundary, so audio starts sooner."""
    if len(sentence) > FIRST_CLAUSE:
        for match in re.finditer(r"[,;:—–]\s+", sentence):
            if 25 <= match.start() <= FIRST_CLAUSE + 40:
                return [sentence[:match.start() + 1].strip(), sentence[match.end():]]
    return [sentence]


def _beat_chunks(text):
    """Natural spoken sentences, with bounded word breaks for long beats."""
    buffer = SentenceBuffer()
    sentences = [*buffer.feed(text), *buffer.flush()]
    sentences[:1] = _first_clause(sentences[0]) if sentences else []
    for sentence in sentences:
        while len(sentence) > MAX_CHARS:
            cut = sentence.rfind(" ", 0, MAX_CHARS + 1)
            if cut < 1:
                cut = MAX_CHARS
            yield sentence[:cut].strip()
            sentence = sentence[cut:].lstrip()
        if sentence:
            yield sentence


def _pcm_rate(content_type: str) -> int:
    """`audio/pcm; rate=44100` if the provider bothered to say, else the guess."""
    for part in content_type.split(";")[1:]:
        name, _, value = part.partition("=")
        if name.strip() in ("rate", "sample_rate") and value.strip().isdigit():
            return int(value.strip())
    return CLOUD_PCM_RATE


def _decode_audio(response: httpx.Response) -> tuple[np.ndarray, int]:
    """Whatever the provider sent, as (float32, rate)."""
    data = response.content
    if data[:4] == b"RIFF":
        return wav.decode(data)
    rate = _pcm_rate(response.headers.get("content-type", ""))
    # 16-bit mono little-endian, which is what /audio/speech pcm is everywhere.
    pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2")
    log.info("raw pcm: %d samples at %dHz", len(pcm), rate)
    return np.ascontiguousarray(pcm.astype(np.float32) / 32767.0), rate


def _ok(response: httpx.Response, section: dict) -> httpx.Response:
    """One error shape for every hosted call, so a wrong key reads the same whichever provider rejected it."""
    if not response.is_success:
        raise errors.provider_error(
            response.status_code, response.text, section["provider"], section["model"]
        )
    return response


def _cloud_synth(text: str, section: dict) -> tuple[np.ndarray, int]:
    """One sentence from an OpenAI-compatible /audio/speech endpoint."""
    url = f"{section['base_url'].rstrip('/')}/audio/speech"
    headers = {"Authorization": f"Bearer {section['api_key']}"} if section["api_key"] else {}
    payload = {
        "model": section["model"],
        "input": text,
        "speed": section["speech_speed"],
        "response_format": CLOUD_FORMATS.get(section["provider"], "wav"),
    }
    # Only when the user set one. Several hosted models have a single voice and either ignore the field
    if voice := section.get("voice"):
        payload["voice"] = voice
    response = _ok(
        httpx.post(url, headers=headers, json=payload, timeout=CLOUD_TIMEOUT), section
    )
    return _decode_audio(response)


def _elevenlabs_synth(text: str, section: dict) -> tuple[np.ndarray, int]:
    """One sentence from ElevenLabs, which is not OpenAI-compatible."""
    low, high = ELEVEN_SPEED
    response = _ok(
        httpx.post(
            f"{section['base_url'].rstrip('/')}/text-to-speech/{quote(section['voice'])}",
            params={"output_format": ELEVEN_FORMAT},
            headers={"xi-api-key": section["api_key"]},
            json={
                "text": text,
                "model_id": section["model"],
                "voice_settings": {"speed": min(high, max(low, section["speech_speed"]))},
            },
            timeout=CLOUD_TIMEOUT,
        ),
        section,
    )
    return _decode_audio(response)


def voices(cfg: dict | None = None) -> list[dict]:
    """The account's ElevenLabs voices, for the settings dropdown."""
    section = (cfg or config.load())["tts"]
    if section["provider"] != "elevenlabs":
        raise RuntimeError("only ElevenLabs can list its voices")
    base = section["base_url"].rstrip("/")
    # The voice list is a v2 endpoint while everything else here is v1
    url = f"{base[:-3]}/v2/voices" if base.endswith("/v1") else f"{base}/voices"
    response = _ok(
        httpx.get(
            url,
            params={"page_size": 100},
            headers={"xi-api-key": section["api_key"]},
            timeout=CLOUD_TIMEOUT,
        ),
        section,
    )
    found = response.json().get("voices") or []
    return [
        {"id": v["voice_id"], "name": v.get("name") or v["voice_id"]}
        for v in found
        if v.get("voice_id")
    ]


@perf.timed("speech_synthesis")
def synth(text: str, cfg: dict | None = None) -> tuple[np.ndarray, int]:
    """Blocking."""
    cfg = cfg or config.load()
    section = cfg["tts"]
    if section["mode"] != "cloud":
        return _create(section["local_engine"], load(cfg=cfg), text, section, section["speech_speed"])
    if section["provider"] == "elevenlabs":
        return _elevenlabs_synth(text, section)
    return _cloud_synth(text, section)


def backend(cfg: dict | None = None) -> str:
    """Takes a cfg so an unsaved settings form can be reported accurately."""
    section = (cfg or config.load())["tts"]
    if section["mode"] == "cloud":
        return f"{section['provider']}/{section['model']}"
    engine = section["local_engine"]
    return f"{engine}/{section[config.TTS_ENGINES[engine][2]]}"


# How many synthesised sentences may sit ahead of the one being played.
LOOKAHEAD = 2


@dataclass
class _Beat:
    text: str
    before: Callable[[], Awaitable[bool]]


class Speaker:
    """Speech for one WebSocket connection."""

    def __init__(self, ws, send) -> None:
        self._ws = ws
        self._send = send
        self._queue: asyncio.Queue[str | _Beat | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._talking = False
        self._opening = False

    def begin(self) -> None:
        self._queue = asyncio.Queue()
        self._talking = False
        self._opening = True
        self._task = asyncio.create_task(self._run())

    async def speak(self, text: str) -> None:
        if text := clean_for_speech(text):
            # A long first sentence starts at its first comma: synthesis time grows with length.
            pieces = _first_clause(text) if self._opening else [text]
            self._opening = False
            for piece in pieces:
                await self._queue.put(piece)

    async def speak_beat(self, text: str, before: Callable[[], Awaitable[bool]]) -> None:
        """Prebuffer speech, but verify/move its pointer only at playback time.

        Long explanations use the existing sentence/lookahead pipeline so the
        first audio need not wait for the whole paragraph to be synthesized.
        `before` runs exactly once before its first clip; returning False ends
        the sequence without playing this clip or any prefetched later one.
        """
        if text := clean_for_speech(text):
            self._opening = False
            for index, chunk in enumerate(_beat_chunks(text)):
                await self._queue.put(_Beat(chunk, before) if index == 0 else chunk)

    async def finish(self) -> None:
        """Wait until every queued sentence has actually finished playing."""
        if self._task is None:
            return
        task = self._task
        await self._queue.put(None)
        try:
            with suppress(asyncio.CancelledError):
                await task
        finally:
            if self._task is task:
                self._task = None

    async def stop(self) -> None:
        """Barge-in. Cuts off playback immediately."""
        if not _ack_idle.is_set():
            # A quick reply plays outside the queue; it stops with everything else.
            sd.stop()
            heard()
        if self._task is None or self._task.done():
            if self._task is not None:
                # An explicit interruption discards a completed failure, but
                # still retrieves it so the worker cannot log an unhandled
                # exception after this connection is closed.
                with suppress(asyncio.CancelledError):
                    self._task.exception()
            self._task = None
            return
        # sd.stop() FIRST
        sd.stop()
        heard()
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        log.info("speech interrupted")

    async def _run(self) -> None:
        """Runs the two stages and owns the cleanup of both."""
        clips: asyncio.Queue = asyncio.Queue(maxsize=LOOKAHEAD)
        fetch = asyncio.create_task(self._fetch(clips))
        play = asyncio.create_task(self._play(clips))
        try:
            done, _ = await asyncio.wait((fetch, play), return_when=asyncio.FIRST_COMPLETED)
            # A synth error ends fetch without a sentinel. Propagate its
            # original exception instead of leaving playback waiting forever.
            # If playback ends first (a failed visual gate), the finally block
            # cancels its producer rather than waiting for a full clip queue.
            if fetch in done:
                await fetch
            await play
        finally:
            fetch.cancel()
            play.cancel()
            sd.stop()
            await asyncio.gather(fetch, play, return_exceptions=True)
            self._talking = False

    async def _fetch(self, clips: asyncio.Queue) -> None:
        """Text in, audio out. Blocks on `clips` once the lookahead is full."""
        while True:
            item = await self._queue.get()
            if item is None:
                await clips.put(None)
                return
            text = item.text if isinstance(item, _Beat) else item
            before = item.before if isinstance(item, _Beat) else None
            await clips.put((await asyncio.to_thread(synth, text), before))

    async def _play(self, clips: asyncio.Queue) -> None:
        while True:
            clip = await clips.get()
            if clip is None:
                return
            (samples, rate), before = clip
            if before is not None:
                # Each guided beat can put the pet into its preparation pose
                # while its final-stroke/source/arrival gate runs. Reset only
                # the playback flag here, so its speaking pose is restored
                # after that gate even within one continuous audio pipeline.
                self._talking = False
                if not await before():
                    return
            # Preparing audio can take seconds. A guided beat must also reach
            # its visual target before Mellow adopts the speaking pose.
            if not self._talking:
                self._talking = True
                await self._send(self._ws, type="state", state="talking")
            await asyncio.to_thread(self._submit, samples, rate)

    @staticmethod
    def _submit(samples, rate):
        # The answer never talks over a quick reply that is still playing.
        _ack_idle.wait(ACK_WAIT)
        perf.mark("first_audio_submitted")
        perf.mark("first_sound")
        try:
            sd.play(samples, rate, blocking=True)
        finally:
            heard()


ACK_WAIT = 2.0  # longest an answer waits behind a quick reply
_ack_idle = threading.Event()
_ack_idle.set()
_last_sound = 0.0  # time.monotonic() when Mellow's speaker last went quiet


def heard() -> None:
    """Mellow's own sound ends now (played out or cut off)."""
    global _last_sound
    _last_sound = time.monotonic()


def last_sound() -> float:
    return _last_sound


def _tone(start_hz: float, end_hz: float, seconds: float = 0.045, level: float = 0.12):
    """A short soft sweep with smooth edges: a cue, not a word."""
    n = int(SAMPLE_RATE * seconds)
    phase = 2 * np.pi * np.cumsum(np.linspace(start_hz, end_hz, n)) / SAMPLE_RATE
    return (np.sin(phase) * np.hanning(n) * level).astype(np.float32)


# Press rises, release falls; the same in every voice.
CUES = {"press": _tone(660, 990), "release": _tone(880, 590)}


def cue(name: str) -> None:
    """Non-blocking. Only the press cue may play while the mic is live; it never reaches a transcript."""
    sd.play(CUES[name], SAMPLE_RATE)


def play_ack(samples, rate) -> None:
    """A quick reply, outside the sentence queue. Blocking; run it in a thread."""
    _ack_idle.clear()
    perf.mark("first_sound")
    try:
        sd.play(samples, rate, blocking=True)
    finally:
        heard()
        _ack_idle.set()
