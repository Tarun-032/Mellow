# Vendored from KittenTTS (kittenml 0.9.8: kittentts2_tiny/model.py, frontend/__init__.py,
# frontend/english.py, frontend/phonemize_v1.py), Copyright KittenML, Apache License 2.0:
# https://github.com/KittenML/KittenTTS
# Changed for Mellow: English only, flat model files, and the torch BART G2P re-implemented in numpy.
"""KittenTTS 2 Nano on ONNX Runtime, no torch: text -> misaki phonemes -> 24 kHz audio."""

from __future__ import annotations

import json
import math
import re
import struct
import unicodedata
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
GAP_S = 0.15
END_TOKEN = 10
MAX_PHON = 350
SENT_MULTI = re.compile(r"(?<=[.!?…।])\s+|(?<=[。！？])")

# Downloaded file names (models.URLS) for each part of the model.
FILES = {
    "onnx": "kitten-nano-en.onnx",
    "voices": "kitten-nano-voices-en.npz",
    "vocab": "kitten-nano-vocab.json",
    "cmu": "kitten-cmu-misaki-us.json",
    "bart": "kitten-g2p-bart-en-us.safetensors",
}

# The training fold table (phonemize_v1.FOLD); only these can appear in English output.
FOLD = {
    "̪": "", "̩": "", "̍": "", "̯": "", "ɭ": "l", "ɫ": "l",
    "ɵ": "ø", "ε": "ɛ", "\u0005": "", "\u0006": "", "\u0007": "", "\u0008": "",
    "{": "", "}": "", "[": "", "]": "", "¿": "", "¡": "", " ": " ",
}

DIGITS = "zero one two three four five six seven eight nine".split()
TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "ß": "ss", "æ": "ae", "Æ": "AE",
                          "œ": "oe", "Œ": "OE", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
                          "’": "'"})


# ---- the 0.75M-param character BART (PeterReid/graphemes_to_phonemes_en_us), in numpy ----

GRAPHEMES = "____AIOWYbdfhijklmnpstuvwz'-.BCDEFGHJKLMNPQRSTUVXZacegoqrxy"
PHONEMES = "____AIOWYbdfhijklmnpstuvwzæðŋɑɔəɛɜɡɪɹɾʃʊʌʒʔʤʧˈˌθᵊᵻ"
BART_MAX = 64  # max_position_embeddings; generate()'s max_length
_SAFE_DTYPES = {"F32": np.float32}


def _safetensors(path: Path) -> dict[str, np.ndarray]:
    """safetensors without the package: u64 header length, JSON header, raw little-endian arrays."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        out[name] = np.frombuffer(raw[base + start:base + end],
                                  dtype=_SAFE_DTYPES[spec["dtype"]]).reshape(spec["shape"])
    return out


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7); exact-erf GELU is what the BART was trained with
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


class _Bart:
    """Greedy decoding of HF BartForConditionalGeneration, 1 layer each side, 1 head, post-LN."""

    def __init__(self, path: Path):
        self.w = {k.removeprefix("model."): v.astype(np.float32) for k, v in _safetensors(path).items()}

    def _lin(self, x, name):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def _attn(self, x, kv, name, causal=False):
        q = self._lin(x, f"{name}.q_proj") * (x.shape[-1] ** -0.5)
        k, v = self._lin(kv, f"{name}.k_proj"), self._lin(kv, f"{name}.v_proj")
        s = q @ k.T
        if causal:
            s = s + np.triu(np.full(s.shape, -np.inf, dtype=np.float32), 1)
        s = np.exp(s - s.max(-1, keepdims=True))
        return self._lin((s / s.sum(-1, keepdims=True)) @ v, f"{name}.out_proj")

    def _embed(self, ids, side):
        h = self.w["shared.weight"][ids] + self.w[f"{side}.embed_positions.weight"][np.arange(len(ids)) + 2]
        return _norm(h, self.w[f"{side}.layernorm_embedding.weight"], self.w[f"{side}.layernorm_embedding.bias"])

    def _block(self, h, name, ln):
        return _norm(h, self.w[f"{name}.{ln}.weight"], self.w[f"{name}.{ln}.bias"])

    def _ffn(self, h, name):
        return self._block(h + self._lin(_gelu(self._lin(h, f"{name}.fc1")), f"{name}.fc2"), name, "final_layer_norm")

    def generate(self, ids: list[int]) -> list[int]:
        e, enc = self._embed(np.array(ids), "encoder"), "encoder.layers.0"
        e = self._block(e + self._attn(e, e, f"{enc}.self_attn"), enc, "self_attn_layer_norm")
        e = self._ffn(e, enc)
        out, dec = [1], "decoder.layers.0"
        while len(out) < BART_MAX:
            h = self._embed(np.array(out), "decoder")
            h = self._block(h + self._attn(h, h, f"{dec}.self_attn", causal=True), dec, "self_attn_layer_norm")
            h = self._block(h + self._attn(h, e, f"{dec}.encoder_attn"), dec, "encoder_attn_layer_norm")
            h = self._ffn(h, dec)
            logits = h[-1] @ self.w["shared.weight"].T + self.w["final_logits_bias"][0]
            # forced_eos_token_id: the last allowed position must be </s>
            nxt = 2 if len(out) == BART_MAX - 1 else int(logits.argmax())
            out.append(nxt)
            if nxt == 2:
                break
        return out


class _Fallback:
    """misaki's `fallback=` hook: a word its lexicon lacks -> CMUdict, else the BART."""

    RATING = 2

    def __init__(self, bart: Path, cmu: Path):
        self.cmu = json.loads(cmu.read_text(encoding="utf-8"))
        self.bart = _Bart(bart)
        self.g2i = {c: i for i, c in enumerate(GRAPHEMES) if i > 3}
        self.i2p = {i: c for i, c in enumerate(PHONEMES) if i > 3}
        letters = re.escape("".join(self.g2i))
        self._pieces = re.compile(rf"(\d+)|([{letters}]+)|(.)", re.S)
        self._memo: dict[str, str] = {}
        self.skipped: list[str] = []

    def _bart(self, word: str) -> str:
        if word not in self._memo:
            out, step = [], BART_MAX - 2
            for i in range(0, len(word), step):
                gen = self.bart.generate([1] + [self.g2i[c] for c in word[i:i + step]] + [2])
                out.append("".join(self.i2p.get(t, "") for t in gen))
            self._memo[word] = "".join(out).replace("ɾ", "T").replace("ʔ", "t")
        return self._memo[word]

    def _cmu(self, word: str):
        w = word.lower()
        if w in self.cmu:
            return self.cmu[w]
        if w.endswith("'s") and w[:-2] in self.cmu:
            stem = self.cmu[w[:-2]]
            return stem + ("s" if stem[-1] in "ptkfθ" else "ᵻz" if stem[-1] in "szʃʒʧʤ" else "z")
        return None

    def _word(self, word: str) -> str:
        ps = self._cmu(word)
        if ps is None and "-" in word:
            return " ".join(self._word(p) for p in word.split("-") if p)
        return ps or self._bart(word)

    def say(self, text: str) -> str:
        t = unicodedata.normalize("NFKD", text.translate(TRANSLIT))
        t = "".join(c for c in t if not unicodedata.combining(c))
        out = []
        for digits, letters, other in self._pieces.findall(t):
            if digits:
                out.append(" ".join(self._word(DIGITS[int(d)]) for d in digits))
            elif letters.strip("'-."):
                out.append(self._word(letters.strip("'-.")))
            elif other.strip():
                self.skipped.append(other)
        return " ".join(p for p in out if p)

    def __call__(self, token):
        ps = self.say(token.text)
        if not ps:
            self.skipped.append(token.text)
            return None, None
        return ps, self.RATING


class Kitten:
    """create(text, voice, speed) -> (float32 audio, 24000), like kokoro_onnx.Kokoro.create."""

    def __init__(self, files: dict[str, Path]):
        import onnxruntime as ort
        from misaki import en

        from mellowd.kitten_norm import normalize

        vocab = json.loads(files["vocab"].read_text(encoding="utf-8"))
        # English filters with the v1 symbol set (vocab minus U+0289), as in training
        self.vocab = {k: v for k, v in vocab.items() if k != "ʉ"}
        self.ids = vocab
        self._normalize = normalize
        self.fallback = _Fallback(files["bart"], files["cmu"])
        self.g2p = en.G2P(trf=False, british=False, fallback=self.fallback, unk="")
        self.session = ort.InferenceSession(str(files["onnx"]), providers=["CPUExecutionProvider"])
        with np.load(files["voices"]) as z:
            self.packs = {k: z[k].astype(np.float32) for k in z.files}

    def phonemize(self, text: str, normalise: bool = True) -> str:
        text = self._normalize(text) if normalise else text
        self.fallback.skipped = []
        ps, _ = self.g2p(text)
        ps = (ps or "").strip()
        for src, dst in FOLD.items():
            ps = ps.replace(src, dst)
        return "".join(c for c in ps if c in self.vocab)

    def chunks(self, text: str) -> list[str]:
        """Phoneme chunks of at most MAX_PHON, cut at sentence ends then spaces (frontend.front_end)."""
        text = text or ""
        whole = self.phonemize(text)
        if len(whole) <= MAX_PHON:
            return [whole] if whole else []
        out, cur = [], ""
        for sent in SENT_MULTI.split(self._normalize(text)):
            if not sent.strip():
                continue
            ps = self.phonemize(sent, normalise=False)
            while ps:
                cut = len(ps) if len(ps) <= MAX_PHON else ps.rfind(" ", 0, MAX_PHON)
                cut = cut if cut > 0 else MAX_PHON
                piece, ps = ps[:cut], ps[cut:].strip()
                if cur and len(cur) + 1 + len(piece) > MAX_PHON:
                    out.append(cur)
                    cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
        if cur:
            out.append(cur)
        return out

    def _tokens(self, phonemes: str) -> list[int]:
        ids = [self.ids[c] if c in self.ids else self.ids[","] for c in phonemes if c in self.ids or c in "()"]
        return [0] + ids + [END_TOKEN, 0]

    def _chunk(self, voice: str, phonemes: str, speed: float, keep_start: bool) -> np.ndarray:
        tok = self._tokens(phonemes)
        pack = self.packs[voice]
        style = pack[min(len(tok) - 1, pack.shape[0] - 1)][None]
        wav, dur = self.session.run(None, {
            "input_ids": np.array([tok], dtype=np.int64), "style": style.astype(np.float32),
            "speed": np.array([speed], dtype=np.float32)})
        w = np.clip(wav.astype(np.float32), -1, 1)
        spf = max(1, round(len(w) / max(int(dur.sum()), 1)))
        lead = 0 if keep_start else max(0, int(dur[0]) - 1) * spf
        trail = max(0, int(dur[-1]) - 1) * spf
        if lead + trail + spf < len(w):
            w = w[lead: len(w) - trail] if trail else w[lead:]
        w = np.ascontiguousarray(w)
        f = min(120, len(w) // 8)
        if f:
            w[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            w[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        return w

    def create(self, text: str, voice: str = "grace", speed: float = 1.0) -> tuple[np.ndarray, int]:
        gap = np.zeros(int(GAP_S * SAMPLE_RATE), dtype=np.float32)
        out = []
        for i, ps in enumerate(self.chunks(text)):
            out += [self._chunk(voice, ps, float(speed), keep_start=(i == 0)), gap]
        return (np.concatenate(out[:-1]) if out else np.zeros(0, dtype=np.float32)), SAMPLE_RATE
