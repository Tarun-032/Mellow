"""What is on the screen right now, so the model can point at one of it."""

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from collections import deque
from dataclasses import dataclass

from mellowd import capture, perf

log = logging.getLogger(__name__)

_OCR_LOCK = threading.Lock()
_OCR_POOL: ThreadPoolExecutor | None = None
_OCR_LOCAL = threading.local()
_OCR_MISSING = object()
_EVIDENCE_LOCK = threading.Lock()
_EVIDENCE_CACHE = None
EVIDENCE_TTL = 20.0

# Bounds on the UIA walk.
MAX_NODES = 3000
MAX_DEPTH = 30
UIA_BUDGET = 2.5

# Windows' OCR reads a 1080p screen in about 0.2s
OCR_BUDGET = 8.0

# How much bigger the frame is made before OCR reads it. Measured, see _read.
SCALE = 2

# How many rows the model is shown. Two real screens came to 55 and 89 after deduplication
MAX_ITEMS = 90

# Longest a row may be and still be something you click.
MAX_WORDS = 5
MAX_CHARS = 80

# How much of the captured screen a document has to cover before it is believed to be the page.
MIN_PAGE = 0.2

# How many of the rows may be the browser's own furniture.
MAX_CHROME = 12

# Control types worth pointing at, and what to call them in front of the model.
INTERACTIVE = {
    "ButtonControl": "button",
    "SplitButtonControl": "button",
    "HyperlinkControl": "link",
    "MenuItemControl": "menu item",
    "TabItemControl": "tab",
    "ListItemControl": "list item",
    "CheckBoxControl": "checkbox",
    "RadioButtonControl": "radio button",
    "ComboBoxControl": "dropdown",
    "EditControl": "text box",
    "TreeItemControl": "tree item",
}

# A match has to clear this to become a bone.
THRESHOLD = 0.65

# A model-free pointer must be substantially more certain than the ordinary
# candidate ladder because there is no vision pass to resolve ambiguity.
FAST_SCORE = 0.75
FAST_MARGIN = 0.20

# A control whose box is most of the screen is the window
MAX_SPAN = (0.6, 0.4)

# Query words that do not identify the target.
STOP = frozenset("""
    a an the this that these those my your it its is are was were be am
    i me we you they he she him her us them
    do does did done doing can could would should shall will
    what which where when who how why whose
    to at in on of for from with by into onto towards toward near beside
    and or but if then than so as
    please show tell find locate point take get go open click clicking press
    pressing tap hit push select choose use using need want let s
    button buttons icon icons option options thing something anything
    screen page window here there now again
    hey hi hello hiya yo mellow please kindly pls thanks thank
    menu menus toolbar sidebar dropdown panel dialog box field link links
    item items section area list bar
""".split())


@dataclass
class Target:
    """Where the bone goes, already in the transport's own units."""

    nx: float
    ny: float
    label: str
    source: str
    score: float
    # What kind of control it is, in plain words
    kind: str = ""
    # True when this is the browser's own furniture rather than the page
    chrome: bool = False
    # Physical desktop rectangle.
    bounds: tuple[float, float, float, float] | None = None
    # Physical monitor containing this target.
    monitor: dict | None = None
    # Accessibility state. OCR rows use the safe visible/enabled defaults.
    enabled: bool = True
    visible: bool = True
    # A collapsed expander: opening it reveals controls not on screen yet.
    expands: bool = False
    # UIA's document viewport from this same screen snapshot. Drawing can
    # distinguish browser content without a second accessibility walk.
    page_bounds: tuple[float, float, float, float] | None = None
    # Visual media is measured separately from controls; it is not clickable
    # merely because UIA exposes an image rectangle.
    is_image: bool = False
    # The model's one to four words for the bone itself ("Type here", "x + y").
    tag: str = ""


# OCR whitespace is unreliable, so matching uses alphanumerics only.

_ALNUM = re.compile(r"[^a-z0-9]+")


def squash(text: str) -> str:
    """Lowercase alphanumerics only. "API Keys" and "APIKeys" both become one."""
    return _ALNUM.sub("", text.lower())


def terms(query: str) -> list[str]:
    """The words in a question that name the thing, in the order they appear."""
    words = _ALNUM.sub(" ", query.lower()).split()
    kept = [w for w in words if w not in STOP and len(w) > 1]
    # Keep a fallback for stopword-only questions.
    return kept or [w for w in words if len(w) > 2]


def phrases(words: list[str]) -> list[tuple[int, str]]:
    """(how many words, the run squashed together), longest run first."""
    out = []
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            out.append((size, "".join(words[start : start + size])))
    return out


def score(name: str, wanted: list[str]) -> float:
    """How much this row looks like an answer to that question, 0 to 1."""
    cand = squash(name)
    if not cand or not wanted:
        return 0.0

    for size, phrase in phrases(wanted):
        at = cand.find(phrase)
        if at < 0:
            continue
        # Coverage says how much of the label the match accounts for, and how much of the question it used.
        covers = len(phrase) / len(cand)
        uses = len(phrase) / max(1, len("".join(wanted)))
        # Straight penalty for only using some of what they asked for, and it is load-bearing twice
        whole = 0.35 + 0.65 * size / len(wanted)
        return (0.55 + 0.45 * max(covers, uses)) * whole

    # No run of words survives as a phrase
    parts = [p for p in re.split(r"(?<=[a-z])(?=[A-Z])|[^A-Za-z0-9]+", name) if p]
    if not parts:
        return 0.0
    hit = sum(
        1
        for p in parts
        if any(
            squash(p).startswith(w) or w.startswith(squash(p))
            for w in wanted
            if len(w) >= 3 and len(squash(p)) >= 3
        )
    )
    return hit / len(parts) * 0.8


def semantic_score(name: str, query: str) -> float:
    """Small, deterministic UI vocabulary for common differently-named controls."""
    label = squash(name)
    spoken = _ALNUM.sub(" ", query.lower())
    if re.search(
        r"\b(?:new|write|compose|start)\b.*\b(?:email|mail)\b"
        r"|\bopen\b.*\bnew\b.*\b(?:email|mail)\b",
        spoken,
    ):
        if label in {"compose", "newmessage", "composemail"}:
            return 1.0
    if re.search(r"\b(?:new|start)\b.*\b(?:chat|conversation)\b", spoken):
        if label in {"new", "newchat", "newconversation", "startnewchat"}:
            return 1.0
    if re.search(r"\b(?:profile|account|avatar)\b", spoken):
        if any(word in label for word in ("profile", "account", "avatar")):
            return 0.92
    return 0.0


# --- tier 1: the accessibility tree -----------------------------------------


class _CachedControl:
    """One-turn raw-view property snapshot, with live fallbacks per operation."""

    def __init__(self, element, request, auto):
        self.element, self.request, self.auto = element, request, auto

    def _property(self, name):
        try:
            return getattr(self.element, "Cached" + name)
        except Exception:
            return getattr(self.element, "Current" + name)

    @property
    def Name(self):
        return self._property("Name")

    @property
    def ControlTypeName(self):
        return self.auto.ControlTypeNames[self._property("ControlType")]

    @property
    def BoundingRectangle(self):
        box = self._property("BoundingRectangle")
        return self.auto.Rect(box.left, box.top, box.right, box.bottom)

    @property
    def AutomationId(self):
        return self._property("AutomationId")

    @property
    def HelpText(self):
        return self._property("HelpText")

    @property
    def IsEnabled(self):
        return self._property("IsEnabled")

    @property
    def IsOffscreen(self):
        return self._property("IsOffscreen")

    def value(self, property_id):
        try:
            return self.element.GetCachedPropertyValue(property_id)
        except Exception:
            return self.element.GetCurrentPropertyValue(property_id)

    def GetChildren(self):
        try:
            # One parent and its immediate children, never an unbounded subtree.
            snapshot = self.element.BuildUpdatedCache(self.request)
            children = snapshot.GetCachedChildren()
            return [
                _CachedControl(children.GetElement(i), self.request, self.auto)
                for i in range(children.Length)
            ] if children else []
        except Exception:
            return self.auto.Control(element=self.element).GetChildren()


def _cache_root(root, auto):
    try:
        # Keep the package-private native accessor isolated behind a fallback.
        from uiautomation.uiautomation import _AutomationClient
        client = _AutomationClient.instance().IUIAutomation
        request = client.CreateCacheRequest()
        request.TreeScope = 3  # TreeScope_Element | TreeScope_Children
        request.TreeFilter = client.RawViewCondition
        for name in (
            "Name", "ControlType", "BoundingRectangle", "AutomationId",
            "HelpText", "IsEnabled", "IsOffscreen",
            # Whether a control reveals more when opened ("More", a tree node).
            "IsExpandCollapsePatternAvailable", "ExpandCollapseExpandCollapseState",
        ):
            request.AddProperty(getattr(auto.PropertyId, name + "Property"))
        # Full references (the default) permit refreshing children and live fallback.
        return _CachedControl(root.Element, request, auto)
    except Exception:
        log.debug("UIA caching unavailable; using live property reads", exc_info=True)
        return root


# ExpandCollapseState values that mean "opening this shows more".
_REVEALS = (0, 2)  # Collapsed, PartiallyExpanded


def _expands(node, auto) -> bool:
    """A collapsed expander, which is where a hidden requested item lives."""
    try:
        ids = auto.PropertyId
        read = node.value if isinstance(node, _CachedControl) else node.Element.GetCurrentPropertyValue
        return bool(read(ids.IsExpandCollapsePatternAvailableProperty)) and (
            read(ids.ExpandCollapseExpandCollapseStateProperty) in _REVEALS
        )
    except Exception:
        return False


@perf.timed("uia")
def uia_candidates(hwnd: int = 0) -> tuple[list[tuple], tuple | None]:
    """(every named visible control, where the page inside it starts)."""
    try:
        import uiautomation as auto
    except Exception:
        log.warning("uiautomation is not installed; the exact tier is off")
        return [], None
    if capture.above_us(hwnd):
        # Reading an administrator window's controls hangs for minutes; OCR still works.
        log.info("uia skipped: the window runs as administrator")
        return [], None
    out = []
    page = None
    capture.uia_first()
    try:
        # uiautomation owns CoInitialize
        with auto.UIAutomationInitializerInThread(debug=False):
            root = auto.ControlFromHandle(hwnd) if hwnd else auto.GetForegroundControl()
            if root is None:
                return [], None
            deadline = time.monotonic() + UIA_BUDGET
            queue, seen = deque([(_cache_root(root, auto), 0)]), 0
            while queue and seen < MAX_NODES and time.monotonic() < deadline:
                node, depth = queue.popleft()
                seen += 1
                try:
                    name, kind, box = node.Name, node.ControlTypeName, node.BoundingRectangle
                except Exception:
                    continue
                role = INTERACTIVE.get(kind, "")
                try:
                    enabled = bool(node.IsEnabled)
                except Exception:
                    enabled = True
                try:
                    visible = not bool(node.IsOffscreen)
                except Exception:
                    visible = True
                # Icon-only controls are exactly the things OCR cannot save.
                if box.width() > 0 and visible and (name or role or kind == "ImageControl"):
                    automation = ""
                    help_text = ""
                    if not name:
                        try:
                            automation = str(node.AutomationId or "")
                        except Exception:
                            pass
                        try:
                            help_text = str(node.HelpText or "")
                        except Exception:
                            pass
                    label = str(name or help_text or automation or role or "Image")
                    out.append(
                        (
                            label, box.left, box.top, box.width(), box.height(),
                            role, "uia", enabled, visible, _expands(node, auto), kind == "ImageControl",
                        )
                    )
                # The biggest document in the tree is the page being read.
                if kind == "DocumentControl" and box.width() > 0:
                    size = box.width() * box.height()
                    if page is None or size > page[4]:
                        page = (box.left, box.top, box.width(), box.height(), size)
                if depth < MAX_DEPTH:
                    try:
                        queue.extend((child, depth + 1) for child in node.GetChildren())
                    except Exception:
                        pass
            log.info("uia walked %d nodes, %d named", seen, len(out))
    except Exception:
        log.exception("uia walk failed")
    return out, page[:4] if page else None


# --- tier 2: what the screen actually says ----------------------------------

@perf.timed("ocr")
async def _read(pixels) -> list[tuple]:
    """Windows' own OCR engine, over one frame."""
    import io

    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    from PIL import Image

    buffer = io.BytesIO()
    frame = Image.fromarray(pixels)
    # Twice the size, and this is not a nicety.
    frame = frame.resize((frame.width * SCALE, frame.height * SCALE), Image.LANCZOS)
    # BMP rather than PNG: no compression to do on the way in or out
    frame.save(buffer, format="BMP")
    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream.get_output_stream_at(0))
    writer.write_bytes(buffer.getvalue())
    await writer.store_async()
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()

    engine = getattr(_OCR_LOCAL, "engine", None)
    if engine is None:
        engine = OcrEngine.try_create_from_language(
            Language("en-US")
        ) or OcrEngine.try_create_from_user_profile_languages()
        _OCR_LOCAL.engine = engine
    if engine is None:
        log.warning("no OCR language pack installed; the text tier is off")
        return []
    read = await engine.recognize_async(bitmap)

    out = []
    for line in read.lines:
        # Materialised, because these are WinRT vectors
        words = [w for w in line.words if w.text.strip()]
        if not words:
            continue
        boxes = [w.bounding_rect for w in words]
        tall = max(b.height for b in boxes)
        gaps = [b.x - (a.x + a.width) for a, b in zip(boxes, boxes[1:])]
        # The line or its words
        phrase = len(words) > 1 and all(g <= tall * 0.6 for g in gaps)
        if phrase:
            first, last = boxes[0], boxes[-1]
            out.append(
                (
                    line.text,
                    first.x / SCALE,
                    first.y / SCALE,
                    (last.x + last.width - first.x) / SCALE,
                    tall / SCALE,
                    "",
                    "ocr",
                )
            )
            continue
        for word, box in zip(words, boxes):
            out.append(
                (word.text, box.x / SCALE, box.y / SCALE,
                 box.width / SCALE, box.height / SCALE, "", "ocr")
            )
    return out


@dataclass
class _OCRJob:
    worker: object
    done: list
    deadline: float
    expired: bool = False


@dataclass
class _PoolWorker:
    future: object

    def join(self, timeout: float) -> None:
        try:
            self.future.result(timeout=timeout)
        except FutureTimeout:
            pass


def ocr_candidates(pixels) -> list[tuple]:
    """Every word on screen, with its box."""
    return _collect_ocr(_start_ocr(pixels))


def start_ocr(pixels):
    """Begin OCR so callers can overlap it with unrelated evidence work."""
    return _start_ocr(pixels)


def _start_ocr(pixels):
    """Start the existing WinRT worker; its deadline includes overlapped work."""
    if pixels is None:
        return None
    import asyncio
    from contextvars import copy_context

    # winsdk is async all the way down
    done: list = []

    def work():
        try:
            rows = asyncio.run(_read(pixels))
            done.append((time.monotonic(), rows))
        except Exception:
            log.exception("ocr failed")

    context = copy_context()
    worker = _PoolWorker(_ocr_executor().submit(context.run, work))
    deadline = time.monotonic() + OCR_BUDGET
    return _OCRJob(worker, done, deadline)


def _collect_ocr(pending) -> list[tuple]:
    if pending is None:
        return []
    if isinstance(pending, list):
        return pending
    if pending.expired:
        return []
    worker, done, deadline = pending.worker, pending.done, pending.deadline
    worker.join(max(0.0, deadline - time.monotonic()))
    if not done or done[0][0] > deadline:
        pending.expired = True
        log.warning("ocr gave nothing back within %.1fs", OCR_BUDGET)
        perf.mark("ocr_unavailable")
        return []
    out = done[0][1]
    log.info("ocr read %d words and lines", len(out))
    return out


def collect_ocr(pending) -> list[tuple]:
    """Finish a prestarted OCR read so its rows can be reused safely."""
    return _collect_ocr(pending)


def _screen_fingerprint(pixels):
    """Small visual signature used only to reject stale in-memory evidence."""
    import numpy as np
    from PIL import Image

    gray = Image.fromarray(pixels).convert("L").resize((96, 54), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.int16)


def cached_evidence(hwnd: int, mon: dict, pixels):
    """Return UIA/OCR rows only for the same recent, visually unchanged window."""
    import numpy as np

    key = (hwnd, mon["left"], mon["top"], mon["width"], mon["height"])
    fingerprint = _screen_fingerprint(pixels)
    with _EVIDENCE_LOCK:
        cached = _EVIDENCE_CACHE
        if cached is None or cached[0] != key or time.monotonic() - cached[1] > EVIDENCE_TTL:
            return None
        moved = np.abs(fingerprint - cached[2]) > 12
        # At this resolution even a small label/state change affects several
        # samples. Cursor movement may forfeit the cache, which is preferable
        # to reusing stale target evidence.
        if moved.mean() > 0.0004:
            return None
        perf.mark("point_evidence_cache_hit")
        return cached[3], list(cached[4])


def remember_evidence(hwnd: int, mon: dict, pixels, accessible, ocr_rows) -> None:
    """Keep one metadata-and-text evidence snapshot in memory, never on disk."""
    global _EVIDENCE_CACHE
    key = (hwnd, mon["left"], mon["top"], mon["width"], mon["height"])
    value = (key, time.monotonic(), _screen_fingerprint(pixels), accessible, list(ocr_rows))
    with _EVIDENCE_LOCK:
        _EVIDENCE_CACHE = value


def _ocr_executor() -> ThreadPoolExecutor:
    global _OCR_POOL
    with _OCR_LOCK:
        if _OCR_POOL is None:
            _OCR_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mellow-ocr")
        return _OCR_POOL


def _warm_ocr_thread() -> None:
    """Initialize WinRT OCR on its long-lived thread without reading a screen."""
    try:
        from winsdk.windows.globalization import Language
        from winsdk.windows.media.ocr import OcrEngine

        if getattr(_OCR_LOCAL, "engine", None) is None:
            _OCR_LOCAL.engine = OcrEngine.try_create_from_language(
                Language("en-US")
            ) or OcrEngine.try_create_from_user_profile_languages()
    except Exception:
        log.debug("OCR warm-up unavailable", exc_info=True)


def warm_ocr() -> None:
    """Prepare only the OCR engine; never capture or inspect the display."""
    _ocr_executor().submit(_warm_ocr_thread)


def stop_ocr() -> None:
    global _OCR_POOL, _EVIDENCE_CACHE
    with _OCR_LOCK:
        pool, _OCR_POOL = _OCR_POOL, None
    with _EVIDENCE_LOCK:
        _EVIDENCE_CACHE = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


# --- the ladder -------------------------------------------------------------


def monitor() -> dict | None:
    """The primary monitor in physical pixels, and the reason we are DPI-aware."""
    try:
        import mss

        with mss.mss() as sct:
            return dict(sct.monitors[1])
    except Exception:
        log.exception("could not read the monitor")
        return None


# what is on screen


# Words that are never a thing you click.
NOISE = frozenset("""
    a an the this that and or of to in on at is are was were be am it its as by
    for from with if so no up we my me you i do can will not but out off
""".split())


def _trim(name: str) -> str:
    """Drop an orphan glyph OCR glued onto the front of a real label."""
    parts = name.split()
    while len(parts) > 1 and len(parts[0]) == 1 and not parts[0].isdigit():
        parts = parts[1:]
    while len(parts) > 1 and len(parts[-1]) == 1 and not parts[-1].isalnum():
        parts = parts[:-1]
    return " ".join(parts) if parts else name


_HOTKEY = re.compile(
    r"\s*\((?=[^)]*(?:ctrl|shift|alt|win|cmd|command|\+|f\d+))[^)]*\)",
    re.IGNORECASE,
)
_BADGE = re.compile(
    r"\s*[-\u2013\u2014,]\s*\d+\s+(?:pending\s+)?(?:changes?|problems?|"
    r"notifications?|items?|results?).*$",
    re.IGNORECASE,
)


def _display(name: str, source: str) -> str:
    """A compact label for the model without throwing the control away."""
    name = " ".join(name.replace("\n", " ").split())
    if source == "uia":
        name = _HOTKEY.sub("", name)
        name = _BADGE.sub("", name)
    return _trim(name).strip()[:MAX_CHARS]


def _fit(name: str, kind: str = "", source: str = "ocr") -> bool:
    """Could this be a thing you click, or is it prose, or is it noise?"""
    # UIA already identifies an interactive control. Its accessible name can
    # legitimately be "To", "From", "On", or a single character; OCR's word
    # noise filter must not erase real form fields and toggle buttons.
    if source == "uia" and kind in INTERACTIVE.values():
        return bool(name.strip())
    words = squash(name)
    return (
        len(words) >= 2
        and (bool(kind) or len(name.split()) <= MAX_WORDS)
        and words not in NOISE
        and not name.strip().isdigit()
    )


def _shared(rect: tuple, mon: dict) -> float:
    """How much of `rect` is actually on the monitor being captured, in pixels."""
    left = max(rect[0], mon["left"])
    top = max(rect[1], mon["top"])
    right = min(rect[0] + rect[2], mon["left"] + mon["width"])
    bottom = min(rect[1] + rect[3], mon["top"] + mon["height"])
    return max(0, right - left) * max(0, bottom - top)


def _covers(outer: tuple, inner: tuple, slack: float = 2.0) -> bool:
    """Is `inner`'s box inside `outer`'s, give or take a pixel or two?"""
    return (
        inner[1] >= outer[1] - slack
        and inner[2] >= outer[2] - slack
        and inner[1] + inner[3] <= outer[1] + outer[3] + slack
        and inner[2] + inner[4] <= outer[2] + outer[4] + slack
    )


@perf.timed("screen_evidence")
def candidates(
    query: str,
    pixels=None,
    mon: dict | None = None,
    limit: int | None = MAX_ITEMS,
    hwnd: int = 0,
    accessible: tuple[list[tuple], tuple | None] | None = None,
    pending_ocr=_OCR_MISSING,
) -> list[Target]:
    """Everything on screen worth offering, best guesses first."""
    mon = mon or monitor()
    if mon is None:
        return []
    if pending_ocr is _OCR_MISSING:
        pending_ocr = _start_ocr(pixels)
    tree, page = accessible if accessible is not None else uia_candidates(hwnd)
    # Ignore a document that belongs to another monitor.
    if page is not None and _shared(page, mon) < MIN_PAGE * mon["width"] * mon["height"]:
        log.info("point: the document is not on this screen; no split")
        page = None
    raw = []
    rows = tree + _collect_ocr(pending_ocr)
    for row in rows:
        name, left, top, width, height, kind, source = row[:7]
        enabled = bool(row[7]) if len(row) > 7 else True
        visible = bool(row[8]) if len(row) > 8 else True
        expands = bool(row[9]) if len(row) > 9 else False
        is_image = bool(row[10]) if source == "uia" and len(row) > 10 else False
        if not name or not name.strip():
            continue
        # OCR boxes are local to the captured bitmap
        if source == "ocr":
            left += mon["left"]
            top += mon["top"]
        raw.append(
            (
                _display(name, source), left, top, width, height, kind, source,
                enabled, visible, expands, is_image,
            )
        )

    def furniture(row) -> bool:
        """Is this the browser around the page rather than the page itself?"""
        if page is None:
            return False
        left, top, width, height = row[1], row[2], row[3], row[4]
        cx, cy = left + width / 2, top + height / 2
        return not (
            page[0] <= cx <= page[0] + page[2]
            and page[1] <= cy <= page[1] + page[3]
        )

    keep = []
    for row in raw:
        name, left, top, width, height, _, _ = row[:7]
        if width <= 0 or height <= 0 or not (row[10] or _fit(name, row[5], row[6])):
            continue
        if width > mon["width"] * MAX_SPAN[0] and height > mon["height"] * MAX_SPAN[1]:
            # The window, or a pane repeating a child's name. Never the thing to click
            continue
        cx, cy = left + width / 2, top + height / 2
        if not (
            mon["left"] <= cx < mon["left"] + mon["width"]
            and mon["top"] <= cy < mon["top"] + mon["height"]
        ):
            # A second monitor
            continue
        keep.append(row)

    # A list item holding a set of choices ("Small Standard Large") is not one thing to
    # click: its centre lands on whichever choice sits in the middle. Offer the choices.
    choices = [r for r in keep if r[6] == "uia" and r[5] in ("radio button", "checkbox")]
    keep = [r for r in keep if not (r[6] == "uia" and r[5] == "list item"
                                    and sum(_covers(r, c) for c in choices) >= 2)]

    # Same words in the same place from both tiers
    merged: list[tuple] = []
    by_text: dict[str, list[tuple]] = {}
    for row in sorted(keep, key=lambda r: (r[6] != "uia", not r[5], r[3] * r[4])):
        text = squash(row[0])
        matching = by_text.setdefault(text, [])
        duplicate = next((other for other in matching
                          if _covers(other, row) or _covers(row, other)), None)
        if duplicate is not None:
            # An image can also be exposed as its enclosing hyperlink. Keep
            # the original candidate/rank and carry image identity only when
            # both measured rectangles agree, not for an arbitrary parent.
            if row[10] and not duplicate[10] and _covers(duplicate, row) and _covers(row, duplicate):
                media = (*duplicate[:10], True)
                merged[merged.index(duplicate)] = media
                matching[matching.index(duplicate)] = media
            continue
        merged.append(row)
        matching.append(row)

    wanted = terms(query)
    scores = {
        name: max(score(name, wanted), semantic_score(name, query))
        for name in dict.fromkeys(r[0] for r in merged)
    }
    # Relevance first, and being a real control only breaks ties.
    def rank(rows):
        return sorted(rows, key=lambda r: (-scores[r[0]], not r[5], r[3] * r[4]))

    inside = rank([r for r in merged if not furniture(r)])
    around = rank([r for r in merged if furniture(r)])
    if not inside:
        # Belt and braces for the same failure: whatever the rectangles said
        inside, around = around, []
    around = around[:MAX_CHROME]
    if limit is None:
        ranked = inside + around
    else:
        ranked = inside[: max(0, limit - len(around))] + around[:limit]
    log.info(
        "point: %d on screen, offering %d in the page and %d around it",
        len(merged), len(ranked) - len(around), len(around),
    )
    return [
        Target(
            nx=(left + width / 2 - mon["left"]) / mon["width"],
            ny=(top + height / 2 - mon["top"]) / mon["height"],
            label=name[:MAX_CHARS],
            source=source,
            score=scores[name],
            kind=kind,
            chrome=furniture(row),
            bounds=(left, top, width, height),
            monitor=dict(mon),
            enabled=enabled,
            visible=visible,
            expands=expands,
            page_bounds=page,
            is_image=is_image,
        )
        for row in ranked
        for name, left, top, width, height, kind, source, enabled, visible, expands, is_image in [row]
    ]


def _same_place(a: Target, b: Target) -> bool:
    """Whether two accessibility/OCR rows describe the same physical hitbox."""
    if not a.bounds or not b.bounds:
        return False
    al, at, aw, ah = a.bounds
    bl, bt, bw, bh = b.bounds
    left, top = max(al, bl), max(at, bt)
    right, bottom = min(al + aw, bl + bw), min(at + ah, bt + bh)
    shared = max(0.0, right - left) * max(0.0, bottom - top)
    smaller = min(aw * ah, bw * bh)
    if smaller > 0 and shared / smaller >= 0.55:
        return True
    ac = (al + aw / 2, at + ah / 2)
    bc = (bl + bw / 2, bt + bh / 2)
    return abs(ac[0] - bc[0]) <= 4 and abs(ac[1] - bc[1]) <= 4


def confident_match(cands: list[Target], hidden: tuple[str, ...] = ()) -> Target | None:
    """Return one safe, spatially unique accessible match without a model call.

    `hidden` names controls that exist on the page but are not visible. A visible
    row carrying one of those names is a decoy - the word "Spam" in a subject
    line while the Spam folder sits behind "More" - so no model-free bone.
    """
    interactive = set(INTERACTIVE.values())
    eligible = [
        candidate
        for candidate in cands
        if not candidate.chrome
        and candidate.enabled
        and candidate.visible
        and (
            (candidate.source == "uia" and candidate.kind in interactive)
            # A bone is only visual guidance, so the center of one exact,
            # unique OCR label is also a safe target without a UIA hitbox.
            or (candidate.source == "ocr" and candidate.score >= 0.92)
        )
        and candidate.bounds is not None
        and candidate.score >= FAST_SCORE
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda candidate: candidate.score, reverse=True)
    best = eligible[0]

    # Repeated labels such as two "View" buttons need vision or user context.
    label = squash(best.label)
    if label in {squash(name) for name in hidden}:
        return None
    if any(
        other is not best
        and squash(other.label) == label
        and not _same_place(best, other)
        for other in cands
    ):
        return None

    # A close lexical runner-up means the words alone do not identify one box.
    alternatives = sorted(
        (
            other
            for other in cands
            if other is not best
            and not other.chrome
            and other.bounds is not None
            and not _same_place(best, other)
        ),
        key=lambda candidate: candidate.score,
        reverse=True,
    )
    runner_up = alternatives[0] if alternatives else None
    if runner_up is not None and best.score - runner_up.score < FAST_MARGIN:
        return None
    return best


def describe(cands: list[Target]) -> str:
    """The numbered list, as the model sees it."""
    def line(i, c):
        return '%d "%s"%s %d,%d' % (
            i, c.label, " " + c.kind if c.kind else "",
            round(c.nx * 100), round(c.ny * 100),
        )

    inside = [line(i, c) for i, c in enumerate(cands, 1) if not c.chrome]
    around = [line(i, c) for i, c in enumerate(cands, 1) if c.chrome]
    out = (
        "\n\nON SCREEN right now, one per line: number, what it says, what"
        " kind of control it is when that is known, then how far across and"
        " down the screen it sits as percentages."
        "\n\nIN THE PAGE OR APP THEY ARE USING - the answer is almost always"
        " one of these:\n" + "\n".join(inside)
    )
    if around:
        out += (
            "\n\nTHE BROWSER'S OWN WINDOW around that page - its tabs, its"
            " address bar, its bookmarks and extensions. These are not part of"
            " what they are looking at, and picking one of them because it"
            " happens to contain the right word is the single most common way"
            " to get this wrong:\n" + "\n".join(around)
        )
    return out
