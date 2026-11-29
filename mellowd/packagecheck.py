"""Small, model-free proof that the frozen sidecar contains its native stack."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def run() -> None:
    # Imports here are deliberate.
    import ctranslate2
    from ddgs import DDGS  # web research; primp is native
    import espeakng_loader
    import faster_whisper
    import kokoro_onnx
    import mss
    import onnx_asr
    import onnxruntime
    import sounddevice
    import pyaudiowpatch
    import uiautomation
    from PIL import Image
    from pycaw.pycaw import AudioUtilities
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import InMemoryRandomAccessStream

    checks: dict[str, object] = {}
    checks["portaudio"] = sounddevice.get_portaudio_version()[1]
    checks["meeting_portaudio"] = pyaudiowpatch.get_portaudio_version_text()
    from mellowd.meetings import router
    checks["meeting_routes"] = len(router.routes)
    import numpy as np
    from mellowd.meeting_aec import EchoCanceller, SAMPLES
    from faster_whisper.vad import get_speech_timestamps
    aec = EchoCanceller()
    try:
        silence = np.zeros(SAMPLES, dtype=np.float32)
        cleaned = aec.process_pair(silence, silence)
        if cleaned.shape != silence.shape or not np.isfinite(cleaned).all():
            raise RuntimeError("the packaged meeting AEC returned invalid audio")
    finally:
        aec.close()
    if get_speech_timestamps(np.zeros(16000, dtype=np.float32)):
        raise RuntimeError("the packaged meeting VAD detected speech in silence")
    checks["meeting_echo_cancellation"] = "webrtc-aec3"
    checks["meeting_speech_detection"] = "silero"

    espeak_library = Path(espeakng_loader.get_library_path())
    espeak_data = Path(espeakng_loader.get_data_path())
    if not espeak_library.is_file() or not espeak_data.is_dir():
        raise RuntimeError("the packaged espeak-ng runtime is incomplete")
    if espeakng_loader.load_library() is None:
        raise RuntimeError("the packaged espeak-ng DLL did not load")
    checks["espeak"] = espeak_library.name

    preprocessor = Path(onnx_asr.__file__).parent / "preprocessors" / "data" / "nemo128.onnx"
    if not preprocessor.is_file():
        raise RuntimeError("onnx-asr preprocessing data is missing")
    checks["onnx_asr_data"] = preprocessor.name
    from mellowd.meeting_speakers import session
    speaker_preprocessor = preprocessor.with_name("wespeaker.onnx")
    features, lengths = session(speaker_preprocessor).run(None, {
        "waveforms": np.random.default_rng(4).normal(0, 1000, (1, 16000)).astype(np.float32),
        "waveforms_lens": np.array([16000], dtype=np.int64),
    })
    if features.shape[-1] != 80 or lengths[0] < 90 or not np.isfinite(features).all():
        raise RuntimeError("packaged speaker feature extraction failed")
    checks["speaker_preprocessor"] = speaker_preprocessor.name

    # GetRootControl constructs the real COM client.
    root = uiautomation.GetRootControl()
    if root is None:
        raise RuntimeError("Windows UI Automation did not return a root control")
    checks["uia"] = root.ControlTypeName
    from mellowd import writing, writing_input
    if writing_input.clean_text("one\ntwo\x1b", terminal=True) != "one two":
        raise RuntimeError("packaged writing text validation failed")
    writing.parse_draft('{"text":"Package check","say":"I put that in."}')
    checks["screen_writing"] = True

    # Prove the generated WinRT extensions were collected.
    checks["winrt"] = all(
        item is not None
        for item in (Language, BitmapDecoder, OcrEngine, InMemoryRandomAccessStream)
    )
    checks["audio_sessions"] = len(AudioUtilities.GetAllSessions())
    checks["pillow"] = Image.__version__
    checks["mss"] = getattr(mss, "__version__", "present")
    checks["onnxruntime"] = onnxruntime.__version__
    checks["ctranslate2"] = ctranslate2.__version__
    checks["faster_whisper"] = faster_whisper.__version__
    checks["kokoro_onnx"] = getattr(kokoro_onnx, "__version__", "present")

    # Kitten's text front end: misaki + spaCy's model must load offline, without misaki's pip fallback.
    import spacy
    from misaki import en
    from mellowd.kitten_norm import normalize

    spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    phonemes, _ = en.G2P(trf=False, british=False, fallback=None, unk="")(normalize("Ready at 3:45 PM."))
    if not phonemes:
        raise RuntimeError("the packaged Kitten text front end produced no phonemes")
    checks["kitten_frontend"] = phonemes

    # The release's hard size/security boundary
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError("torch is present in the sidecar package")
    checks["torch"] = False

    print(json.dumps({"ok": True, "checks": checks}, sort_keys=True))
