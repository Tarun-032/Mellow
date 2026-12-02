"""Real mouse and keyboard input on a verified target: click, scroll, a few shortcuts."""

import ctypes as C
import ctypes.wintypes as W
import os
import re
import time

from mellowd import capture, guide, perf
from mellowd.writing_input import _Input

# Labels that change or send something: these wait for a spoken yes.
RISKY = re.compile(
    r"\b(?:send|submit|delete|remove|pay|buy|purchase|order|post|publish|confirm|"
    r"sign\s*out|log\s*out|uninstall|format|discard|erase|reset|shut\s*down|restart)\b",
    re.I,
)

OFF = "That's switched off right now, so I left it alone."

# How long the app gets to react before the result is checked.
SETTLE = 0.25


def risky(label: str) -> bool:
    return bool(RISKY.search(label or ""))


def _user():
    user = C.WinDLL("user32", use_last_error=True)
    user.GetForegroundWindow.restype = W.HWND
    user.WindowFromPoint.argtypes = [W.POINT]
    user.WindowFromPoint.restype = W.HWND
    user.GetAncestor.argtypes = [W.HWND, W.UINT]
    user.GetAncestor.restype = W.HWND
    user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    user.GetAsyncKeyState.argtypes = [C.c_int]
    user.GetAsyncKeyState.restype = C.c_short
    user.SendInput.argtypes = [W.UINT, C.POINTER(_Input), C.c_int]
    return user


def centre(target) -> tuple[int, int]:
    left, top, width, height = target.bounds
    return round(left + width / 2), round(top + height / 2)


def under(target) -> tuple[str, bool]:
    """(name, enabled) of the real control at the click point; ('', True) when unknown.

    The model may pick a spot by sight, so the label and state it carries are not
    trusted on their own.
    """
    try:
        import uiautomation as auto

        with auto.UIAutomationInitializerInThread(debug=False):
            control = auto.ControlFromPoint(*centre(target))
            # Mellow's own window catches the point while the pointer rests on him.
            if control is None or _ours(control.ProcessId):
                return "", True
            return str(control.Name or "").strip(), bool(control.IsEnabled)
    except Exception:
        return "", True


# Kept as a module name so checks can replace it.
elevated = capture.elevated


def _ours(pid: int) -> bool:
    return pid == os.getpid() or capture._process_name(pid).lower() in {"mellow.exe", "mellowd.exe"}


def _beneath(user, top, x: int, y: int):
    """The first window under Mellow's own at (x, y). press() re-checks once the pointer moves."""
    user.GetWindow.argtypes, user.GetWindow.restype = [W.HWND, W.UINT], W.HWND
    user.GetWindowLongW.argtypes = [W.HWND, C.c_int]
    dwm = C.WinDLL("dwmapi")
    rect, pid, cloaked = W.RECT(), W.DWORD(), W.DWORD()
    window = top
    while window := user.GetWindow(window, 2):  # GW_HWNDNEXT, down the z-order
        user.GetWindowThreadProcessId(window, C.byref(pid))
        cloaked.value = 0
        dwm.DwmGetWindowAttribute(W.HWND(window), 14, C.byref(cloaked), 4)  # DWMWA_CLOAKED: hidden by the shell
        if (user.IsWindowVisible(window) and not cloaked.value and not _ours(pid.value)
                and not user.GetWindowLongW(window, -20) & 0x20  # WS_EX_TRANSPARENT
                and user.GetWindowRect(window, C.byref(rect))
                and rect.left <= x < rect.right and rect.top <= y < rect.bottom):
            return window
    return None


def blocked(target, hwnd: int, enabled: bool = True) -> str:
    """Why this target must not be clicked now, or '' when it is safe."""
    if not target.bounds or not hwnd:
        return "I couldn't measure that well enough to click it."
    if not target.enabled or not enabled:
        return OFF
    user = _user()
    # The window that would receive the click. It need not be the active one:
    # a real click activates it, exactly as the user's own click would.
    top = user.GetAncestor(user.WindowFromPoint(W.POINT(*centre(target))), 2)  # GA_ROOT
    pid = W.DWORD()
    user.GetWindowThreadProcessId(top, C.byref(pid))
    # The pet's full-screen window catches the point while the pointer rests on him
    # (always, right after typing to him); judge the window under it.
    if top and _ours(pid.value) and not guide.same_app(top, hwnd):
        top = _beneath(user, top, *centre(target))
        user.GetWindowThreadProcessId(top, C.byref(pid))
    # A menu or dialog of the same app may sit on top; another app may not.
    if not top or not guide.same_app(top, hwnd):
        return "Something is covering that, so I didn't click."
    if _ours(pid.value):
        return "That's my own window, so I won't click it."
    # Windows silently drops input sent to a higher-privilege window.
    if elevated(pid.value) and not elevated(os.getpid()):
        return "That app runs as administrator, so Windows won't let me click it."
    # With an administrator window in front, Windows will not even move the pointer.
    front = W.DWORD()
    user.GetWindowThreadProcessId(user.GetForegroundWindow(), C.byref(front))
    if front.value and front.value != pid.value and elevated(front.value) and not elevated(os.getpid()):
        return "An administrator window is in front, so Windows won't let me click right now."
    if user.GetAsyncKeyState(1) & 0x8000 or user.GetAsyncKeyState(2) & 0x8000:
        return "You're holding a mouse button, so I left it to you."
    return ""


def changed(before, after) -> bool:
    """Did the clicked window change at all? Sensitive on purpose: one new digit counts."""
    import numpy as np

    if (after.hwnd != before.hwnd or after.monitor != before.monitor
            or after.pixels.shape != before.pixels.shape):
        return True
    a, b = before.pixels, after.pixels
    if before.window:
        left, top, width, height = (int(v) for v in before.window)
        x0, y0 = max(0, left - before.monitor["left"]), max(0, top - before.monitor["top"])
        a, b = a[y0:y0 + height, x0:x0 + width], b[y0:y0 + height, x0:x0 + width]
    delta = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)).max(axis=2)
    return int(np.count_nonzero(delta > 30)) >= 12


def _at(user, x: int, y: int) -> bool:
    """Is the real pointer on the target? Windows can refuse the move, and the user can move it."""
    now = W.POINT()
    user.GetCursorPos(C.byref(now))
    return abs(now.x - x) <= 2 and abs(now.y - y) <= 2


def pointer() -> tuple[int, int]:
    now = W.POINT()
    _user().GetCursorPos(C.byref(now))
    return now.x, now.y


def go_home(state: dict) -> None:
    """End of a task: the pointer goes back where the user left it, unless they moved it since."""
    home, last = state.pop("pointer_home", None), state.pop("pointer_last", None)
    if home and last and _at(_user(), *last):
        _user().SetCursorPos(*home)


def press(target, hwnd: int, double: bool = False, wheel: int = 0, restore: bool = True) -> bool:
    """Move the pointer there, left-click (or turn the wheel), and put the pointer back.

    `wheel` is notches to scroll instead of clicking: positive is up.
    restore=False leaves the pointer on the target: a hover submenu (Docs' File > Download)
    closes the moment the pointer leaves it.

    False, with nothing clicked, when the pointer is not on the target or
    something other than the app is under it.
    """
    user = _user()
    x, y = centre(target)
    old = W.POINT()
    user.GetCursorPos(C.byref(old))
    # Each button event carries the exact spot, so it cannot land anywhere else.
    left, top = user.GetSystemMetrics(76), user.GetSystemMetrics(77)
    width, height = user.GetSystemMetrics(78), user.GetSystemMetrics(79)
    if width < 2 or height < 2:
        return False
    dx, dy = round((x - left) * 65535 / (width - 1)), round((y - top) * 65535 / (height - 1))
    # Swapped buttons: the primary click is the physical right button.
    down, up = (0x0008, 0x0010) if user.GetSystemMetrics(23) else (0x0002, 0x0004)
    flags = (0x0800,) if wheel else (down, up)  # WHEEL, or button down and up
    events = (_Input * len(flags))()
    for event, flag in zip(events, flags):
        event.type, event.mi.dx, event.mi.dy = 0, dx, dy
        event.mi.flags = flag | 0x0001 | 0x8000 | 0x4000  # MOVE | ABSOLUTE | VIRTUALDESK
        event.mi.data = (wheel * 120) & 0xFFFFFFFF
    try:
        user.SetCursorPos(x, y)
        time.sleep(0.03)  # let the control, and any overlay, see the pointer first
        # Moving the pointer can wake an overlay or a tooltip: check again, then press at once.
        deadline = time.monotonic() + 0.25
        while True:
            top_window = user.GetAncestor(user.WindowFromPoint(W.POINT(x, y)), 2)  # GA_ROOT
            if top_window and guide.same_app(top_window, hwnd):
                break
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        if not _at(user, x, y):
            return False
        for _ in range(2 if double and not wheel else 1):
            sent = user.SendInput(len(events), events, C.sizeof(_Input))
            perf.mark("action_sent")
            if sent == 1 and not wheel:
                # Never leave the button held down.
                user.SendInput(1, C.cast(C.byref(events, C.sizeof(_Input)), C.POINTER(_Input)), C.sizeof(_Input))
            if sent != len(events):
                raise RuntimeError("Windows did not accept the input.")
            time.sleep(0.06)
        return True
    finally:
        if restore:
            user.SetCursorPos(old.x, old.y)


# The only keys Mellow presses. Enter can send or run something: callers ask first.
_VK = {"ctrl": 0x11, "enter": 0x0D, "escape": 0x1B, "end": 0x23, "a": 0x41, "c": 0x43,
       "s": 0x53, "t": 0x54, "v": 0x56, "w": 0x57, "z": 0x5A,
       # Reflex keys (mellowd/reflex.py).
       "shift": 0x10, "tab": 0x09, "n": 0x4E, "win": 0x5B, "left": 0x25, "right": 0x27, "prtsc": 0x2C,
       "volume_up": 0xAF, "volume_down": 0xAE, "play_pause": 0xB3, "next_track": 0xB0, "prev_track": 0xB1}
KEYS = ("enter", "escape", "ctrl+s", "ctrl+t", "ctrl+w", "ctrl+a", "ctrl+c", "ctrl+v", "ctrl+z", "ctrl+end",
        "ctrl+n", "ctrl+tab", "ctrl+shift+tab", "win+left", "win+right", "win+prtsc",
        "volume_up", "volume_down", "play_pause", "next_track", "prev_track")


def window_alive(hwnd: int) -> bool:
    """Is the window still open and showing? A clicked Close takes it away."""
    user = C.windll.user32
    return bool(hwnd) and bool(user.IsWindow(hwnd)) and bool(user.IsWindowVisible(hwnd))


def in_front(hwnd: int) -> bool:
    """Is this app's window the one that receives keys right now?"""
    user = _user()
    front = user.GetForegroundWindow()
    return bool(front) and guide.same_app(front, hwnd)


def keys(combo: str, hwnd: int) -> bool:
    """Press one allowed shortcut in the app in front.

    False, with nothing pressed, when another app is in front, the user is
    holding a modifier key, or Windows would drop the keys.
    """
    user = _user()
    front = user.GetForegroundWindow()
    if combo not in KEYS or not front or not guide.same_app(front, hwnd):
        return False
    pid = W.DWORD()
    user.GetWindowThreadProcessId(front, C.byref(pid))
    if pid.value == os.getpid() or (elevated(pid.value) and not elevated(os.getpid())):
        return False
    # A held Shift, Ctrl, Alt or Windows key would turn this into another shortcut.
    if any(user.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
        return False
    codes = [_VK[name] for name in combo.split("+")]
    strokes = [(code, 0) for code in codes] + [(code, 2) for code in reversed(codes)]  # 2 = KEYUP
    events = (_Input * len(strokes))()
    for event, (code, flag) in zip(events, strokes):
        event.type, event.ki.vk, event.ki.flags = 1, code, flag
    sent = user.SendInput(len(events), events, C.sizeof(_Input))
    perf.mark("action_sent")
    if sent != len(events):
        # Release whatever went down.
        ups = (_Input * len(codes))()
        for event, code in zip(ups, codes):
            event.type, event.ki.vk, event.ki.flags = 1, code, 2
        user.SendInput(len(ups), ups, C.sizeof(_Input))
        return False
    return True
