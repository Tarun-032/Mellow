"""Quick spoken replies ("Let me look.") in the active voice, made once per voice and kept on disk.

A clip only ever plays in the voice that made it: the set is keyed by engine, voice,
model and speed, so after a voice change the new set is made in the background and
nothing is said until it is ready.
"""

import hashlib
import logging
import random
import threading
import time

import numpy as np

from mellowd import config, wav

log = logging.getLogger("mellowd.acks")

# What Mellow is about to do -> what he may say the moment he knows. No neutral "Mm.":
# a filler before every reply reads as a tic. Plain questions get none; "wait" is only
# for an answer that is slow to start. A few wordings each, never the same twice running.
PHRASES = {
    "do": ("Sure, doing that.", "On it.", "Okay, doing that now."),
    "look": ("Let me look.", "Looking.", "One sec, looking."),
    "write": ("Sure, writing it.", "Writing that now.", "On it, writing."),
    "wait": ("One moment.", "Just a moment.", "Give me a second."),
}
RETRY_AFTER = 300.0  # a voice that failed (offline cloud, bad key) is retried after this

_sets: dict[str, dict] = {}
_making: set[str] = set()
_failed: dict[str, float] = {}
_lock = threading.Lock()


def key(cfg: dict) -> str:
    """Everything that changes how a clip sounds."""
    t = cfg["tts"]
    if t["mode"] == "cloud":
        parts = [t["provider"], t["base_url"], t["model"], t.get("voice", "")]
    else:
        engine = t["local_engine"]
        parts = [engine, t[config.TTS_ENGINES[engine][2]]]
    parts.append(f"{float(t['speech_speed']):.2f}")
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


_last: dict[str, int] = {}


def clip(cfg: dict, name: str):
    """(text, samples, rate) in the current voice, a different wording than last time,
    or None until prepare() has made its set."""
    if not cfg["tts"].get("speak"):
        return None
    with _lock:
        ready = _sets.get(key(cfg))
    if ready is None or name not in PHRASES:
        return None
    options = [i for i in range(len(PHRASES[name])) if i != _last.get(name)] or [0]
    i = random.choice(options)
    _last[name] = i
    samples, rate = ready[(name, i)]
    return PHRASES[name][i], samples, rate


def prepare(cfg: dict) -> None:
    """Load or make the current voice's set in the background. Never waits, never downloads:
    called at startup and after a settings save, not from a turn."""
    from mellowd import tts

    t = cfg["tts"]
    if not t.get("speak") or (t["mode"] != "cloud" and not tts.available(t["local_engine"])):
        return
    k = key(cfg)
    with _lock:
        if k in _sets or k in _making or time.monotonic() - _failed.get(k, -RETRY_AFTER) < RETRY_AFTER:
            return
        _making.add(k)
    threading.Thread(target=_make, args=(cfg, k), daemon=True, name="acks").start()


def _make(cfg: dict, k: str) -> None:
    from mellowd import tts

    folder = config.CONFIG_DIR / "acks" / k
    try:
        folder.mkdir(parents=True, exist_ok=True)
        made = {}
        for name, texts in PHRASES.items():
            for i, text in enumerate(texts):
                path = folder / f"{name}-{i}.wav"
                if path.is_file():
                    made[(name, i)] = wav.decode(path.read_bytes())
                    continue
                audio, rate = tts.synth(text, cfg)
                if not isinstance(audio, np.ndarray) or audio.size < rate * 0.1:
                    raise RuntimeError("the voice returned no usable audio")
                part = path.with_suffix(".part")
                part.write_bytes(wav.encode(audio, rate))
                part.replace(path)
                made[(name, i)] = wav.decode(path.read_bytes())
        with _lock:
            _sets[k] = made
        log.info("quick replies ready for %s", tts.backend(cfg))
    except Exception as e:
        log.warning("quick replies could not be made for this voice: %s", e)
        with _lock:
            _failed[k] = time.monotonic()
    finally:
        with _lock:
            _making.discard(k)
