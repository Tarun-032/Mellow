"""Reflexes: requests code can do at once, with no model call and no screenshot.

A careful word list in front of the model. Only whole, plain orders match; anything that asks how,
where or why, or wants something composed or formatted, goes to the model as before.
"""

import ctypes as C
import ctypes.wintypes as W
import logging
import os
import re
from dataclasses import dataclass

from mellowd import capture, click, perf

log = logging.getLogger(__name__)
_F = re.I | re.X

# Words around an order that change nothing: "hey Mellow, can you please ... for me now".
_LEAD = re.compile(rf"^\W*{capture._POLITE}", _F)
_TAIL = re.compile(r"(?:\W+(?:please|for\s+me|now|right\s+now|thanks|thank\s+you|real\s+quick|quickly))+\W*$", re.I)
# A question, a request for help, or a negative is never a reflex.
_ASKS = re.compile(r"\?|\b(?:how|where|why|what|which|when|who|help|explain|should|could\s+i|can\s+i|do\s+i"
                   r"|is\s+there|don'?t|do\s+not|never|not)\b", re.I)

_THIS = r"(?:(?:this|the|that|my|current|it)\b\s*)?"
_WINDOW = r"(?:\s*(?:window|app|application|program))?"


@dataclass(frozen=True)
class Reflex:
    intent: str
    keys: tuple = ()      # click.KEYS names, pressed in order
    says: str = ""
    screen: bool = True   # acts on the window in front (needs Use my computer)


def _presses(amount: str) -> int:
    """"a bit" = 1, plain = 3, "a lot" = 5 (2% each)."""
    amount = (amount or "").lower()
    if re.search(r"\b(?:bit|little|tad|touch|notch|slightly)\b", amount):
        return 1
    if re.search(r"\b(?:lot|way|much|loads?|max)\b", amount):
        return 5
    return 3


# How much is read from the whole order by _presses, so this group needs no name.
_AMOUNT = r"(?:\s+(?:a\s+)?(?:little\s+)?(?:bit|little|tad|touch|notch|lot|way|much|more|slightly)(?:\s+more)?)*"

# (intent, pattern over the whole cleaned order, builder)
_RULES = [
    ("new_tab", rf"(?:open|make|create|start|add)?\s*(?:a\s+|another\s+)?new\s+tab", lambda m: Reflex("new_tab", ("ctrl+t",), "Opened a new tab.")),
    ("close_tab", rf"close\s+{_THIS}tab", lambda m: Reflex("close_tab", ("ctrl+w",), "Closed the tab.")),
    ("next_tab", r"(?:go\s+to\s+|switch\s+to\s+|move\s+to\s+)?(?:the\s+)?next\s+tab", lambda m: Reflex("next_tab", ("ctrl+tab",), "Next tab.")),
    ("prev_tab", r"(?:go\s+(?:back\s+)?to\s+|switch\s+to\s+)?(?:the\s+)?(?:previous|last)\s+tab|go\s+back\s+a\s+tab",
     lambda m: Reflex("prev_tab", ("ctrl+shift+tab",), "Previous tab.")),
    ("new_item", r"(?:open|make|create|start)?\s*(?:a\s+)?new\s+(?:window|document|doc|file|note)",
     lambda m: Reflex("new_item", ("ctrl+n",), "Opened a new one.")),
    ("snap", rf"(?:snap|move|put|dock)\s+{_THIS}(?:window\s+)?(?:to\s+)?(?:the\s+)?(?P<side>left|right)(?:\s+side)?",
     lambda m: Reflex("snap_" + m["side"].lower(), ("win+" + m["side"].lower(),), f"Snapped it {m['side'].lower()}.")),
    # "Full screen" means maximize: F11 would hide the tabs and taskbar too.
    ("maximize", rf"maximi[sz]e\s*{_THIS}{_WINDOW}"
                 rf"|(?:make|put|turn|set|go)\s+(?:{_THIS}{_WINDOW}\s*)?(?:to\s+|in(?:to)?\s+)?full[\s-]*screen(?:\s+mode)?"
                 rf"|full[\s-]*screen\s*{_THIS}{_WINDOW}",
     lambda m: Reflex("maximize", (), "Maximized.")),
    ("minimize", rf"minimi[sz]e\s*{_THIS}{_WINDOW}", lambda m: Reflex("minimize", (), "Minimized.")),
    ("mute", r"(?P<un>un)?mute(?:\s+(?:the\s+)?(?:sound|volume|audio|computer|pc|speakers?))?",
     lambda m: Reflex("unmute" if m["un"] else "mute", (), "Sound's back on." if m["un"] else "Muted.", screen=False)),
    ("volume", rf"(?:turn|put|bring)\s+(?:the\s+)?(?:volume|sound|it)\s+(?P<dir>up|down){_AMOUNT}"
               rf"|(?:turn|bring)\s+(?P<dir2>up|down)\s+(?:the\s+)?(?:volume|sound){_AMOUNT}"
               rf"|(?:volume|sound)\s+(?P<dir3>up|down){_AMOUNT}"
               rf"|(?:make\s+it\s+)?(?P<dir4>louder|quieter|softer){_AMOUNT}",
     lambda m: _volume(m)),
    ("media", r"(?P<what>pause|resume|unpause)(?:\s+(?:the\s+)?(?:music|song|video|track|media|playback|podcast))?"
              r"|play\s+(?:the\s+)?(?:music|video)",
     lambda m: Reflex("play_pause", ("play_pause",), "Paused." if (m["what"] or "").lower() == "pause" else "Playing.", screen=False)),
    ("track", r"(?:play\s+(?:the\s+)?|skip\s+to\s+(?:the\s+)?|go\s+to\s+(?:the\s+)?)?(?P<which>next|previous|last)\s+(?:song|track)"
              r"|skip\s+(?:this\s+|the\s+)?(?:song|track)",
     lambda m: Reflex("prev_track" if (m["which"] or "").lower() in ("previous", "last") else "next_track",
                      ("prev_track",) if (m["which"] or "").lower() in ("previous", "last") else ("next_track",),
                      "Previous track." if (m["which"] or "").lower() in ("previous", "last") else "Skipped.", screen=False)),
    ("screenshot", r"(?:take|grab|capture)\s+(?:a\s+)?(?:screenshot|screen\s*shot|screen\s+capture)|screenshot(?:\s+(?:this|the\s+screen))?",
     lambda m: Reflex("screenshot", ("win+prtsc",), "Screenshot saved to Pictures.", screen=False)),
]
_COMPILED = [(name, re.compile(rf"^(?:{pattern})$", _F), build) for name, pattern, build in _RULES]


def _volume(m) -> Reflex:
    word = (m["dir"] or m["dir2"] or m["dir3"] or m["dir4"]).lower()
    up = word in ("up", "louder")
    n = _presses(m.string)
    key = "volume_up" if up else "volume_down"
    return Reflex("volume_up" if up else "volume_down", (key,) * n, "Turned it up." if up else "Turned it down.", screen=False)


def clean(text: str) -> str:
    """The bare order: polite lead-in, filler tail and end punctuation removed."""
    text = _LEAD.sub("", text.strip())
    text = _TAIL.sub("", text)
    return re.sub(r"[\s.!,;]+$", "", text).strip()


def match(text: str) -> Reflex | None:
    """A reflex only when the whole request is one plain order."""
    if not text or _ASKS.search(text):
        return None
    order = clean(text)
    for _name, pattern, build in _COMPILED:
        found = pattern.match(order)
        if found:
            return build(found)
    return None


# ---- Orders that name a window ------------------------------------------------

_WIN_VERB = re.compile(r"^(?:move|snap|put|drag|push|shift|take|send|dock|make|minimi[sz]e|maximi[sz]e)\b", re.I)
_NAMED = re.compile(r"\b(?:the|my)\s+(?P<name>[a-z][\w.+-]*)", re.I)
_NOT_A_NAME = {"left", "right", "side", "screen", "window", "top", "bottom", "whole", "current", "front", "same", "other",
               "it", "this", "that", "the", "my", "a", "an", "to", "everything", "them"}
# Spoken names whose window goes by another name.
ALIASES = {"terminal": ("windowsterminal", "openconsole", "conhost", "powershell", "cmd.exe", "terminal", "command prompt"),
           "explorer": ("explorer.exe", "file explorer"), "files": ("explorer.exe", "file explorer")}


def window_order(text: str) -> tuple[str, str] | None:
    """(intent, name) for "move/snap/minimize/maximize the <name> ...", else None.

    Unnamed orders ("move it to the left") stay with match(); this is only for a named window.
    """
    if not text or _ASKS.search(text):
        return None
    order = clean(text)
    if not _WIN_VERB.match(order):
        return None
    low = order.lower()
    intent = ("minimize" if re.search(r"\bminimi[sz]e", low) else
              "maximize" if re.search(r"\bmaximi[sz]e|\bfull\s*screen", low) else
              "snap_left" if re.search(r"\bleft\b", low) else
              "snap_right" if re.search(r"\bright\b", low) else None)
    # "Make" only orders a window about full screen: "make the text left" is not one.
    if intent is None or (low.startswith("make") and intent != "maximize"):
        return None
    # "move chrome ..." names it right after the verb; "take the terminal and ..." after "the".
    after_verb = re.match(r"^\w+\s+(?P<name>[a-z][\w.+-]*)", order, re.I)
    for found in [after_verb, *_NAMED.finditer(order)]:
        if found and found["name"].lower() not in _NOT_A_NAME:
            return intent, found["name"].lower()
    return None


def names(name: str, app: str, title: str) -> bool:
    """Does this window go by the spoken name?"""
    haystack = f"{app} {title}".lower()
    return any(word in haystack for word in ALIASES.get(name, (name,)))


def windows_named(name: str) -> list[int]:
    """Visible top-level windows (not Mellow's) that go by `name`."""
    user, found = C.windll.user32, []

    def each(hwnd, _):
        if user.IsWindowVisible(hwnd) and not user.GetWindow(hwnd, 4) and not _ours(hwnd):  # GW_OWNER: top level only
            n = user.GetWindowTextLengthW(hwnd)
            if n:
                buf = C.create_unicode_buffer(n + 1)
                user.GetWindowTextW(hwnd, buf, n + 1)
                if names(name, capture._process_name(_pid(hwnd)), buf.value):
                    found.append(int(hwnd))
        return True

    # capture.py declares EnumWindows' callback type; ctypes accepts only that one.
    declared = user.EnumWindows.argtypes
    proc = declared[0] if declared else C.WINFUNCTYPE(C.c_bool, W.HWND, W.LPARAM)
    user.EnumWindows(proc(each), 0)
    return found


# What people call an app, by its process name; any other process goes by its own name.
SPOKEN = {"windowsterminal": ("terminal",), "explorer": ("file explorer", "explorer"),
          "code": ("vs code", "visual studio code"), "msedge": ("edge",), "winword": ("word",),
          "powerpnt": ("powerpoint",), "olk": ("outlook",), "ms-teams": ("teams",)}


def open_app_named(text: str) -> str:
    """The app a sentence names that has a window showing right now ("… in Claude"), or ""."""
    user, low, found = C.windll.user32, (text or "").lower(), []

    def each(hwnd, _):
        if (user.IsWindowVisible(hwnd) and not user.IsIconic(hwnd) and not user.GetWindow(hwnd, 4)
                and user.GetWindowTextLengthW(hwnd) and not _ours(hwnd)):
            stem = os.path.splitext(capture._process_name(_pid(hwnd)).lower())[0]
            for name in SPOKEN.get(stem, (stem,) if len(stem) >= 4 and stem.isalpha() else ()):
                if re.search(rf"\b{re.escape(name)}\b", low):
                    found.append(name)
                    return False
        return True

    declared = user.EnumWindows.argtypes
    proc = declared[0] if declared else C.WINFUNCTYPE(C.c_bool, W.HWND, W.LPARAM)
    user.EnumWindows(proc(each), 0)
    return found[0] if found else ""


def for_window(intent: str) -> Reflex:
    if intent.startswith("snap_"):
        side = intent[5:]
        return Reflex(intent, ("win+" + side,), f"Snapped it {side}.")
    return Reflex(intent, (), "Minimized." if intent == "minimize" else "Maximized.")


# ---- Dictation shortcut -------------------------------------------------------

_DICTATE = re.compile(
    r"^\W*(?:please\s+)?(?:type\s+(?:this\s+)?exactly|type\s+this(?=\s*[:,-])|type(?:\s+out)?"
    r"|write\s+(?:this\s+)?down|take\s+(?:this\s+)?down|dictate)"
    r"\s*(?::|,|-)?\s+(?P<words>.+)$", re.I | re.S)
# "type in notepad, hello" -> "hello"
_PLACE = re.compile(r"^(?:in|into|on)\s+[^,]{1,40},\s*", re.I)
# Only a plain ask for shape goes to the model ("… as a list", "my to do list: …"); words that
# merely appear in a long sentence ("first … then", "about") never do. Any length is typed at once.
_STRUCTURE = re.compile(r"""
    \b(?:as|in(?:to)?)\s+(?:a\s+)?(?:numbered\s+|bulleted\s+|bullet\s+)?(?:list|bullets|bullet\s+points|checklist|table)\b
  | ^(?:me\s+)?(?:a|an|my|the|this)\s+(?:[\w-]+\s+){0,2}?(?:list|checklist|agenda|outline)\b
  | ^(?:the\s+)?steps\b | \b(?:numbered|bulleted|neatly|formatted)\b
  | \b(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:things|items|tasks|points|steps|ideas|reasons)\b
""", _F)
_COMPOSE = re.compile(r"""
    ^(?:me\s+)?(?:an?|the|my|some)\s+(?:email|e-mail|mail|message|text|reply|response|answer|prompt|letter|note|poem|story|essay
       |summary|tweet|post|caption|paragraph|bio|description|intro(?:duction)?|cover\s+letter|report)\b
  | ^(?:to|for)\s+\w+(?:\s+\w+)?\s+(?:saying|asking|telling)\b
  | ^(?:something|anything)\b
""", _F)


def verbatim(text: str) -> str | None:
    """The exact words for "type ..." / "write this down ...", or None for the model.

    Any length; only a plain ask for a list or for something composed goes to the model.
    """
    found = _DICTATE.match(text or "")
    if not found:
        return None
    words = _PLACE.sub("", found["words"].strip())
    if not words or _STRUCTURE.search(words) or _COMPOSE.search(words):
        return None
    # "Type hello there." spoken: the words open a sentence, so they start with a capital.
    if re.match(r"^\W*[A-Z]", text) and not words[1:2].isupper():  # never "iPhone" -> "IPhone"
        words = words[:1].upper() + words[1:]
    return words


def dictated(text: str) -> bool:
    """"Type …" with the user's own words, a list of their items included: tidy and shape, never write anew.

    "milk, eggs and bread as a list" gives the items; "a list of steps to make tea" asks for them.
    """
    found = _DICTATE.match(text or "")
    if not found:
        return False
    words = _PLACE.sub("", found["words"].strip())
    if _COMPOSE.search(words):
        return False
    return not _STRUCTURE.search(words) or bool(re.search(r",|:|\band\b", words))


# ---- Splitting "open notepad and type hello" ------------------------------------

_VERB = (r"(?:open|launch|start|close|type|write|search|google|look\s+up|go\s+to|play|pause|resume|mute|unmute"
         r"|turn|snap|maximi[sz]e|minimi[sz]e|take|switch\s+to|skip|new\s+tab)")
# A joint only where a command verb follows: "salt and pepper" stays whole.
_JOINT = re.compile(rf"\s*(?:,\s*)?\b(?:and\s+then|then|and)\s+(?={_VERB}\b)|\s*[,;]\s+(?={_VERB}\b)", re.I)
MAX_CLAUSES = 6  # guard rail against runaway chains


def split(text: str) -> list[str]:
    """Clauses of a chained order, or [text] when it isn't one.

    After a "type ..." clause the rest is its text and is never split again.
    A question, or more than MAX_CLAUSES parts, stays whole.
    """
    text = (text or "").strip()
    if not text or _ASKS.search(text):
        return [text]
    parts, rest = [], text
    while rest:
        if _DICTATE.match(rest):
            parts.append(rest)
            break
        joint = _JOINT.search(rest)
        if not joint or joint.start() == 0:
            parts.append(rest)
            break
        parts.append(rest[:joint.start()])
        rest = rest[joint.end():]
    parts = [re.sub(r"[\s.!,;]+$", "", p).strip() for p in parts]
    parts = [p for p in parts if p]
    return parts if 1 < len(parts) <= MAX_CLAUSES else [text]


# ---- Doing it -----------------------------------------------------------------

def _front() -> int:
    return C.windll.user32.GetForegroundWindow()


def _ours(hwnd: int) -> bool:
    pid = W.DWORD()
    C.windll.user32.GetWindowThreadProcessId(hwnd, C.byref(pid))
    return pid.value == os.getpid() or capture._process_name(pid.value).lower() in {"mellow.exe", "mellowd.exe"}


def _mute(on: bool) -> bool:
    """Set the speakers' mute to exactly `on` (a toggle could do the opposite)."""
    import comtypes
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    comtypes.CoInitialize()
    try:
        device = AudioUtilities.GetSpeakers()
        endpoint = getattr(device, "EndpointVolume", None)
        if endpoint is None:
            from comtypes import CLSCTX_ALL
            endpoint = C.cast(device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None),
                              C.POINTER(IAudioEndpointVolume))
        endpoint.SetMute(1 if on else 0, None)
        perf.mark("action_sent")
        return True
    finally:
        comtypes.CoUninitialize()


def run(reflex: Reflex) -> str:
    """Do it; returns what to say, or "" when it could not be done safely."""
    hwnd = _front()
    if reflex.screen and (not hwnd or _ours(hwnd)):
        return ""
    if reflex.intent in ("mute", "unmute"):
        return reflex.says if _mute(reflex.intent == "mute") else ""
    if reflex.intent in ("maximize", "minimize"):
        if not hwnd or _ours(hwnd) or click.elevated(_pid(hwnd)):
            return ""
        C.windll.user32.ShowWindow(hwnd, 3 if reflex.intent == "maximize" else 6)  # SW_MAXIMIZE / SW_MINIMIZE
        perf.mark("action_sent")
        return reflex.says
    for combo in reflex.keys:
        if not click.keys(combo, hwnd):
            return ""
    return reflex.says


def _pid(hwnd: int) -> int:
    pid = W.DWORD()
    C.windll.user32.GetWindowThreadProcessId(hwnd, C.byref(pid))
    return pid.value
