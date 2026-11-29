"""Model weights we host ourselves, downloaded on first use."""

import logging
import hashlib
import threading
from pathlib import Path

import httpx

from mellowd.config import CONFIG_DIR

log = logging.getLogger("mellowd.models")

MODELS_DIR = CONFIG_DIR / "models"

_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
URLS = {
    "kokoro-v1.0.onnx": f"{_BASE}/kokoro-v1.0.onnx",
    "voices-v1.0.bin": f"{_BASE}/voices-v1.0.bin",
}
_SEGMENTATION = "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx"
SPEAKER_MODELS = {
    "meeting-segmentation.onnx": (5992913, "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
    "wespeaker_en_voxceleb_CAM++_LM.onnx": (29292687, "e197af7e9d473030cf486b3124149a19bf37014d0e4485e4c70c483b0ec10cb2"),
}
URLS.update({"meeting-segmentation.onnx": _SEGMENTATION,
             "wespeaker_en_voxceleb_CAM++_LM.onnx": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B_LM.onnx"})
# KittenTTS 2 Nano, English (Apache 2.0), pinned to one revision of the model repo
_KITTEN = "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/0843ae614780b04e4260c91b601e374c4b81250d"
KITTEN_MODELS = {
    "kitten-nano-en.onnx": ("kitten_tts_2_nano_en.onnx", 17364795, "3a63a18b3f5cb1dbd99d7f53cb60fdb995e23a21e98d21f9f32d378668dab98e"),
    "kitten-nano-voices-en.npz": ("voices_en.npz", 5224846, "8dd673489b0130f23dd32d8c8b7cd49cf454cad029eaa6f0cd8c0f386c374e3e"),
    "kitten-nano-vocab.json": ("vocab.json", 1313, "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046"),
    "kitten-cmu-misaki-us.json": ("g2p/cmu_misaki_us.json", 3418388, "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04"),
    "kitten-g2p-bart-en-us.safetensors": ("g2p/g2p_bart_en_us/model.safetensors", 3011692, "dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5"),
}
URLS.update({name: f"{_KITTEN}/{src}" for name, (src, _, _) in KITTEN_MODELS.items()})
# Files whose exact size and sha256 we know.
CHECKED = {**SPEAKER_MODELS, **{name: (size, digest) for name, (_, size, digest) in KITTEN_MODELS.items()}}
_verified = set()
_locks = {name: threading.Lock() for name in URLS}


def verify(name: str, path: Path | None = None) -> bool:
    path = path or MODELS_DIR / name
    try:
        if not path.is_file():
            return False
        stat = path.stat()
        if name not in CHECKED:
            return stat.st_size > 0
        size, digest = CHECKED[name]
        if stat.st_size != size:
            return False
        signature = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if signature not in _verified:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    return False
            _verified.add(signature)
        return True
    except OSError:
        return False


def available(name: str) -> bool:
    """Whether one complete hosted model file is already on this device."""
    if name not in URLS:
        raise KeyError(f"unknown model file: {name!r}")
    path = MODELS_DIR / name
    try:
        size = path.stat().st_size
        return path.is_file() and (size == CHECKED[name][0] if name in CHECKED else size > 0)
    except OSError:
        # Antivirus, cleanup, or another process may remove the file between the two filesystem checks.
        return False


def ensure(name: str, progress=None, *, cancelled=None) -> Path:
    with _locks[name]:
        return _ensure(name, progress, cancelled)


def _ensure(name: str, progress=None, cancelled=None) -> Path:
    """Return the local path, downloading it if missing."""
    if name not in URLS:
        raise KeyError(f"unknown model file: {name!r}")

    path = MODELS_DIR / name
    if verify(name):
        if progress:
            size = path.stat().st_size
            progress(name, size, size)
        return path

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Download to .part and rename only on success
    part = path.with_suffix(path.suffix + ".part")
    log.info("downloading %s ...", name)

    if cancelled and cancelled():
        raise InterruptedError("Model preparation cancelled")
    with httpx.stream("GET", URLS[name], follow_redirects=True, timeout=5.0 if cancelled else 60.0) as r:
        r.raise_for_status()
        # Compressed responses carry no length; the pinned size keeps the progress bar honest.
        total = int(r.headers.get("content-length", 0)) or CHECKED.get(name, (0,))[0]
        done = last_pct = 0
        if progress:
            progress(name, 0, total)
        with part.open("wb") as f:
            for block in r.iter_bytes(1 << 20):
                if cancelled and cancelled():
                    raise InterruptedError("Model preparation cancelled")
                f.write(block)
                done += len(block)
                if progress:
                    progress(name, done, total)
                if total and (pct := done * 100 // total) >= last_pct + 10:
                    last_pct = pct
                    log.info("  %s %d%% (%.0f/%.0f MB)", name, pct, done / 1e6, total / 1e6)

    if cancelled and cancelled():
        raise InterruptedError("Model preparation cancelled")
    if not verify(name, part):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Model integrity check failed: {name}")
    part.replace(path)
    log.info("downloaded %s (%.0f MB)", name, path.stat().st_size / 1e6)
    return path
