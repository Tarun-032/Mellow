"""What can Mellow open or change right now, and how one of them happens."""

import functools
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field

from mellowd import perf, point

log = logging.getLogger(__name__)

# How many rows the model is shown. Same reasoning as point.MAX_ITEMS
MAX_ITEMS = 20

# Below this, nothing on the catalog is really what they said
THRESHOLD = 0.75

# Reading the Start Menu costs a PowerShell subprocess
APPS_TTL = 900.0

# Files are scanned live but not on every keystroke of a conversation.
FILES_TTL = 60.0

# How deep into the user's own folders to look
FILE_DEPTH = 3
MAX_FILES = 1200

# Windows' own names for the folders people ask for by name.
PLACES = {
    "Downloads": "shell:Downloads",
    "Desktop": "shell:Desktop",
    "Documents": "shell:Personal",
    "Pictures": "shell:My Pictures",
    "Music": "shell:My Music",
    "Videos": "shell:My Video",
    "This PC": "shell:MyComputerFolder",
    "Recycle Bin": "shell:RecycleBinFolder",
    "Downloads folder": "shell:Downloads",
}

# Settings pages by name (not the Settings app itself).
SETTINGS = {
    "Bluetooth settings": ("ms-settings:bluetooth", ("bluetooth",)),
    "Wi-Fi settings": ("ms-settings:network-wifi", ("wifi", "wi fi", "wireless")),
    "Display settings": ("ms-settings:display", ("display", "screen resolution", "monitor settings")),
    "Sound settings": ("ms-settings:sound", ("sound", "audio settings", "speakers")),
    "Battery settings": ("ms-settings:batterysaver", ("battery", "battery saver")),
    "Windows Update": ("ms-settings:windowsupdate", ("updates", "check for updates")),
    "Installed apps": ("ms-settings:appsfeatures", ("apps and features", "uninstall a program")),
    "Storage settings": ("ms-settings:storagesense", ("storage", "disk space")),
    "Default apps": ("ms-settings:defaultapps", ("default apps", "default programs")),
    "Mouse settings": ("ms-settings:mousetouchpad", ("mouse", "touchpad")),
    "Printers and scanners": ("ms-settings:printers", ("printers", "scanners", "printer settings")),
    "Notification settings": ("ms-settings:notifications", ("notifications", "do not disturb")),
    "Night light settings": ("ms-settings:nightlight", ("night light", "blue light")),
    "About this PC": ("ms-settings:about", ("about this pc", "system info", "pc specs")),
}

# Spoken aliases that acronyms won't invent.
APP_ALIASES = {
    "Calculator": ("calc",),
    "Command Prompt": ("cmd", "command line", "terminal"),
    # Bare "computer": direct() already strips leading my/the.
    "File Explorer": ("explorer", "windows explorer", "computer", "file manager"),
    "Task Manager": ("task mgr", "taskmgr", "processes"),
    "Control Panel": ("control panel",),
    "Snipping Tool": ("snip", "screenshot tool", "screen clipping"),
    "Character Map": ("charmap", "special characters"),
    "System Information": ("sysinfo", "msinfo", "system specs"),
    "Resource Monitor": ("resmon", "resource usage"),
    "On-Screen Keyboard": ("osk", "virtual keyboard"),
    "Visual Studio Code": ("vs code", "vscode", "code editor"),
    "Windows PowerShell": ("powershell", "posh"),
    "Windows Terminal": ("terminal", "wt"),
    "Remote Desktop Connection": ("rdp", "remote desktop"),
    "Notepad": ("text editor",),
    "Settings": ("windows settings", "system settings"),
}

# Named sites and optional in-site search URLs ({} = quoted query).
SITES = {
    "Google Drive": ("https://drive.google.com", "https://drive.google.com/drive/search?q={}"),
    "Gmail": ("https://mail.google.com", "https://mail.google.com/mail/u/0/#search/{}"),
    "Google Calendar": ("https://calendar.google.com", ""),
    "Google Docs": ("https://docs.google.com", ""),
    "YouTube": ("https://www.youtube.com", "https://www.youtube.com/results?search_query={}"),
    "Stripe dashboard": ("https://dashboard.stripe.com", ""),
    "GitHub": ("https://github.com", "https://github.com/search?q={}"),
    "WhatsApp Web": ("https://web.whatsapp.com", ""),
    "ChatGPT": ("https://chatgpt.com", ""),
    "Claude": ("https://claude.ai", ""),
    "Google Maps": ("https://maps.google.com", "https://www.google.com/maps/search/{}"),
    "Amazon": ("https://www.amazon.in", "https://www.amazon.in/s?k={}"),
    "Netflix": ("https://www.netflix.com", "https://www.netflix.com/search?q={}"),
    "LinkedIn": ("https://www.linkedin.com", "https://www.linkedin.com/search/results/all/?keywords={}"),
    "Wikipedia": ("https://en.wikipedia.org", "https://en.wikipedia.org/w/index.php?search={}"),
    "Reddit": ("https://www.reddit.com", "https://www.reddit.com/search/?q={}"),
}


# Searchable sites, longest name first ("google maps" before "google").
SEARCHABLE = sorted(
    (name for name, (_, template) in SITES.items() if template),
    key=len,
    reverse=True,
)


@dataclass
class Thing:
    """One row of the catalog, and the only thing `run` will act on."""

    label: str
    kind: str
    target: str
    # What the free text after the marker means for this row
    wants: str = ""
    score: float = 0.0
    # Spoken names beyond the Windows label.
    aliases: tuple[str, ...] = ()


# --- what is on this machine ------------------------------------------------


def _powershell(script: str, budget: float = 15.0) -> str:
    """Run one PowerShell line and give back stdout. Never raises."""
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=budget,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return done.stdout or ""
    except Exception:
        log.exception("powershell failed")
        return ""


_apps: tuple[float, list[Thing]] = (0.0, [])


# Vendor prefixes people usually drop when speaking.
_VENDORS = ("microsoft ", "google ", "windows ", "adobe ", "nvidia ", "intel ")


def app_aliases(label: str) -> tuple[str, ...]:
    """Hand aliases, acronym (3+ words), and vendor-stripped name."""
    out = list(APP_ALIASES.get(label, ()))
    words = [w for w in re.split(r"[^A-Za-z0-9]+", label) if w]
    # Acronyms only help once there are three words.
    if len(words) >= 3:
        out.append("".join(w[0] for w in words).lower())
    low = label.lower()
    for vendor in _VENDORS:
        if low.startswith(vendor) and len(low) > len(vendor) + 2:
            out.append(low[len(vendor):])
            break
    return tuple(dict.fromkeys(out))


def apps() -> list[Thing]:
    """Everything on the Start Menu, the way Windows itself lists it."""
    global _apps
    when, cached = _apps
    if cached and time.monotonic() - when < APPS_TTL:
        return cached
    raw = _powershell(
        "Get-StartApps | ForEach-Object { $_.Name + '|' + $_.AppID }"
    )
    out = []
    for line in raw.splitlines():
        name, _, app_id = line.strip().partition("|")
        if name and app_id:
            out.append(Thing(label=name, kind="app", target=app_id,
                             aliases=app_aliases(name)))
    log.info("act: %d apps on the start menu", len(out))
    if out:
        _apps = (time.monotonic(), out)
    return out


# DriveTypeW → Explorer-style kind when the volume has no label.
_DRIVE_KIND = {2: "USB Drive", 3: "Local Disk", 4: "Network Drive", 5: "DVD Drive"}


def drives() -> list[Thing]:
    """Drives as Explorer labels them, e.g. "Local Disk (C:)". Aliases cover
    spoken forms; `point.terms` drops single letters so C vs D needs `direct`.
    """
    out: list[Thing] = []
    try:
        import ctypes as C
        from ctypes import wintypes as W

        kernel = C.WinDLL("kernel32", use_last_error=True)
        kernel.GetDriveTypeW.argtypes = [W.LPCWSTR]
        kernel.GetVolumeInformationW.argtypes = [
            W.LPCWSTR, W.LPWSTR, W.DWORD, C.POINTER(W.DWORD), C.POINTER(W.DWORD),
            C.POINTER(W.DWORD), W.LPWSTR, W.DWORD,
        ]
        mask = kernel.GetLogicalDrives()
    except Exception:
        log.exception("act: could not enumerate drives")
        return out
    for index in range(26):
        if not mask & (1 << index):
            continue
        letter = chr(ord("A") + index)
        root = f"{letter}:\\"
        kind = _DRIVE_KIND.get(kernel.GetDriveTypeW(root), "Drive")
        name = C.create_unicode_buffer(261)
        try:
            # Empty media may error; the letter still exists.
            kernel.GetVolumeInformationW(root, name, len(name), None, None, None, None, 0)
        except Exception:
            pass
        volume = (name.value or "").strip()
        aliases = [f"{letter} drive", f"drive {letter}", f"{letter}:", f"{letter}: drive",
                   f"{kind} {letter}", f"{letter} colon"]
        if volume:
            aliases += [volume, f"{volume} drive"]
        out.append(Thing(label=f"{volume or kind} ({letter}:)", kind="place",
                         target=root, aliases=tuple(aliases)))
    return out


def places() -> list[Thing]:
    """The folders people ask for by name, plus whatever drives exist."""
    out = [Thing(label=n, kind="place", target=t) for n, t in PLACES.items()]
    return out + drives() + settings()


def settings() -> list[Thing]:
    """The pages inside the Settings app, which the app itself cannot offer."""
    out = []
    for name, (uri, extra) in SETTINGS.items():
        # Both "bluetooth" and "bluetooth settings" — direct() is exact.
        aliases = list(extra)
        aliases += [f"{a} settings" for a in extra if not a.endswith("settings")]
        out.append(Thing(label=name, kind="setting", target=uri,
                         aliases=tuple(dict.fromkeys(aliases))))
    return out


def sites() -> list[Thing]:
    return [Thing(label=n, kind="site", target=u[0]) for n, u in SITES.items()]


_files: tuple[float, list[Thing]] = (0.0, [])


# Known-folder GUIDs (not path guesses).
_KNOWN = {
    "Desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "Videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


def known_folder(name: str) -> str:
    """Resolve a known folder via Windows; ~/Name fails under OneDrive backup."""
    try:
        import ctypes as C
        from ctypes import wintypes as W

        class _GUID(C.Structure):
            _fields_ = [("a", W.DWORD), ("b", W.WORD), ("c", W.WORD), ("d", C.c_byte * 8)]

        shell = C.WinDLL("shell32", use_last_error=True)
        ole = C.WinDLL("ole32", use_last_error=True)
        guid = _GUID()
        if C.WinDLL("ole32").IIDFromString(_KNOWN[name], C.byref(guid)) != 0:
            raise OSError("bad folder id")
        out = C.c_wchar_p()
        shell.SHGetKnownFolderPath.argtypes = [
            C.POINTER(_GUID), W.DWORD, W.HANDLE, C.POINTER(C.c_wchar_p)]
        if shell.SHGetKnownFolderPath(C.byref(guid), 0, None, C.byref(out)) != 0:
            raise OSError("no path for " + name)
        try:
            return out.value or ""
        finally:
            ole.CoTaskMemFree(out)
    except Exception:
        log.warning("act: falling back to ~/%s", name)
        return os.path.join(os.path.expanduser("~"), name)


def files() -> list[Thing]:
    """Their own documents, shallowly. This is "open my resume"."""
    global _files
    when, cached = _files
    if cached and time.monotonic() - when < FILES_TTL:
        return cached
    out: list[Thing] = []
    for folder in ("Desktop", "Downloads", "Documents", "Pictures", "Videos"):
        root = known_folder(folder)
        if not root or not os.path.isdir(root):
            continue
        for here, dirs, names in os.walk(root):
            depth = here[len(root) :].count(os.sep)
            if depth >= FILE_DEPTH:
                dirs[:] = []
            # Somebody's node_modules is not something they will ever ask for by name
            dirs[:] = [d for d in dirs if not d.startswith((".", "node_modules", "__"))]
            for name in names:
                if name.startswith("~$") or name.startswith("."):
                    continue
                out.append(
                    Thing(label=name, kind="file", target=os.path.join(here, name))
                )
                if len(out) >= MAX_FILES:
                    break
            if len(out) >= MAX_FILES:
                break
        if len(out) >= MAX_FILES:
            break
    _files = (time.monotonic(), out)
    return out


def verbs() -> list[Thing]:
    """The rows that do something *to* a thing rather than opening one."""
    return [
        Thing(
            label="Play a song or video on YouTube",
            kind="youtube",
            target="",
            wants="the song or video to play",
        ),
        Thing(
            label="Search for a song on Spotify",
            kind="spotify",
            target="",
            wants="the song to search for",
        ),
        Thing(
            label="Search Google",
            kind="google",
            target="",
            wants="what to search for",
        ),
        Thing(
            label="Search a website and show the results",
            kind="site_search",
            target="",
            wants="the site, then a colon, then what to search for, like: "
            "youtube: rust programming. Sites: " + ", ".join(SEARCHABLE),
        ),
        Thing(
            label="Set an app's volume",
            kind="volume",
            target="",
            wants="the app name and a percentage, like: spotify 50",
        ),
        Thing(
            label="Set a reminder",
            kind="remind",
            target="",
            wants="when, then what it is about, like: in 10 minutes take the "
            "pizza out. Pass on what they said - the when is worked out here, "
            "so you do not need to know the time",
        ),
        Thing(
            label="Start a focus timer (pomodoro)",
            kind="pomodoro",
            target="",
            wants="how many minutes to focus for, or nothing for the usual 25",
        ),
        Thing(
            label="Stop the focus timer",
            kind="pomodoro_stop",
            target="",
        ),
    ]


# --- the catalog ------------------------------------------------------------


def catalog(query: str) -> list[Thing]:
    """What could be done about this sentence, likeliest first."""
    try:
        rows = apps() + places() + sites() + files() + verbs()
    except Exception:
        log.exception("act: could not read the catalog")
        return []
    wanted = point.terms(query)
    if not wanted:
        return []
    for row in rows:
        if row.kind in VERBS:
            # A verb row is about the sentence's verb, never its own label
            row.score = _verb_score(query, row.kind)
        else:
            # Best score across label and aliases.
            row.score = max(
                [point.score(row.label, wanted)]
                + [point.score(name, wanted) for name in row.aliases]
            )
            if row.kind == "file":
                # A file called file.jpe should not outrank the File Explorer for "open file explorer".
                row.score *= 0.9
    rows.sort(key=lambda r: (-r.score, len(r.label)))
    return [r for r in rows[:MAX_ITEMS] if r.score > 0]


_PLAY = re.compile(r"\b(play|put\s+on|listen\s+to)\b", re.IGNORECASE)
_SPOTIFY = re.compile(r"\bspotify\b", re.IGNORECASE)
# Tight web-search verbs. Lookahead keeps "google drive" from matching.
_SEARCH = re.compile(
    r"\bsearch\s+(?:for|up)\b|\blook\s+up\b"
    r"|\bgoogle\b(?!\s+(?:drive|docs|doc|calendar|maps|photos|meet|keep|sheets|slides))",
    re.IGNORECASE,
)
# Looser search verbs; only used when a searchable site is also named.
_SITE_VERB = re.compile(
    r"\bsearch\b|\blook\s+up\b|\bfind\s+me\b|\bgoogle\b"
    r"|\bshow\s+me\s+(?:\w+\s+){0,3}?(?:about|for|on)\b",
    re.IGNORECASE,
)
# Which site a search should land on, if the sentence names one.
_SITE_NAMES = re.compile(
    r"\b(" + "|".join(re.escape(name) for name in SEARCHABLE) + r")\b", re.IGNORECASE
)
# What is being searched for, once the site has been named.
_SEARCH_TAIL = re.compile(
    r"\b(?:search(?:\s+(?:for|on|in))?|look\s+up|find(?:\s+me)?"
    r"|show\s+me(?:\s+\w+){0,3}?\s+(?:about|for|on))\s+(?P<query>.+)$",
    re.IGNORECASE,
)
_VOLUME = re.compile(
    r"\bvolume\b|\b(?:louder|quieter|mute|unmute)\b"
    r"|\bturn\s+(?:\w+\s+){0,3}?(?:up|down)\b",
    re.IGNORECASE,
)

_REMIND = re.compile(
    r"\bremind\b|\breminder\b|\bwake\s+me\b|\bnudge\s+me\b"
    r"|\bset\s+a\s+timer\b|\bdon'?t\s+let\s+me\s+forget\b",
    re.IGNORECASE,
)
_POMO = re.compile(r"\bpomodoro\b|\bfocus\s+(?:timer|session|round)\b", re.IGNORECASE)
_STOP = re.compile(r"\b(?:stop|cancel|end|kill|pause)\b", re.IGNORECASE)

_OPEN_TARGET = re.compile(
    r"\b(?:open(?:\s+up)?|launch|start|run|fire\s+up|bring\s+up|go\s+to|"
    r"take\s+me\s+to|show\s+me)\b\s+(?P<target>.+)$",
    re.IGNORECASE,
)
# Trailing punctuation too, or "please?" never matches.
_TRAILING_MANNERS = re.compile(
    r"(?:\s+(?:for\s+me|please|right\s+now|now))+[\s,.!?]*$", re.IGNORECASE
)
_YOUTUBE_SUFFIX = re.compile(r"\s+(?:on|in)\s+youtube\s*$", re.IGNORECASE)
_MEDIA_REFERENCE = {
    "it", "that", "this", "that one", "this one", "the one", "same one",
    "that song", "this song", "the song", "that track", "this track",
    "that video", "this video",
}
_NAMED_MEDIA = re.compile(
    r"\b(?:song|track|video)\s+(?:(?:called|named|titled)\s+)?"
    r"(?P<title>[^?.,;]+?)"
    r"(?=\s*(?:[?.,;]|(?:and\s+)?(?:can|could|would|will)\s+you\b))",
    re.IGNORECASE,
)


def _words(text: str) -> str:
    """Lowercase words with stable single spaces for command-name matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def media_argument(query: str, argument: str) -> str | None:
    """Resolve "play that" to media explicitly named earlier in the request."""
    cleaned = argument.strip(" \t\r\n,.-?!\"'")
    if _words(cleaned) not in _MEDIA_REFERENCE:
        return cleaned or None
    named = _NAMED_MEDIA.search(query)
    if not named:
        return None
    title = named.group("title").strip(" \t\r\n,.-?!\"'")
    return title if title and _words(title) not in _MEDIA_REFERENCE else None

# The rows whose label is a sentence rather than a name.
VERBS = (
    "youtube", "spotify", "google", "site_search", "volume", "remind",
    "pomodoro", "pomodoro_stop",
)

# Rows the sidecar cannot carry out on its own
ON_SCREEN = ("pomodoro", "pomodoro_stop")


def _verb_score(query: str, kind: str) -> float:
    """How much this sentence sounds like the verb rather than a noun."""
    if kind == "volume":
        return 0.95 if _VOLUME.search(query) else 0.0
    if kind == "spotify":
        return 0.99 if (_PLAY.search(query) and _SPOTIFY.search(query)) else 0.0
    if kind == "youtube":
        # Beaten by the spotify row when they named Spotify
        return 0.9 if (_PLAY.search(query) and not _SPOTIFY.search(query)) else 0.0
    if kind == "site_search":
        # Beats plain Google only when they named a site a search can land on.
        return 0.93 if (_SITE_VERB.search(query) and _SITE_NAMES.search(query)) else 0.0
    if kind == "google":
        return 0.8 if _SEARCH.search(query) else 0.0
    if kind == "remind":
        return 0.97 if _REMIND.search(query) else 0.0
    if kind == "pomodoro":
        return 0.96 if (_POMO.search(query) and not _STOP.search(query)) else 0.0
    if kind == "pomodoro_stop":
        return 0.98 if (_POMO.search(query) and _STOP.search(query)) else 0.0
    return 0.0


def site_search(query: str) -> tuple[str, str] | None:
    """("YouTube", "rust programming") out of a sentence that named both."""
    site = _SITE_NAMES.search(query)
    tail = _SEARCH_TAIL.search(query) if _SITE_VERB.search(query) else None
    if not site or not tail:
        return None
    name = next(n for n in SEARCHABLE if n.lower() == site.group(1).lower())
    wanted = _TRAILING_MANNERS.sub("", tail.group("query")).strip(" ,.-?!")
    # Drop the site name if it sat inside the search tail.
    wanted = re.sub(r"^(?:on\s+|in\s+)?" + re.escape(name) + r"\b[\s,]*", "", wanted,
                    flags=re.IGNORECASE)
    wanted = re.sub(r"^(?:for|about|on|in|to)\b\s*", "", wanted.strip(" ,.-?!:"),
                    flags=re.IGNORECASE).strip(" ,.-?!:")
    # Or trailing "... on wikipedia".
    wanted = re.sub(r"\s*\b(?:on|at|in|using|over)\s+" + re.escape(name) + r"\s*$", "",
                    wanted, flags=re.IGNORECASE).strip(" ,.-?!:")
    return (name, wanted) if wanted else None


def direct(query: str, things: list[Thing]) -> tuple[Thing, str] | None:
    """Resolve an unmistakable action without asking a model for a marker."""
    # Site + search verb wins over play.
    named = site_search(query)
    if named and not _PLAY.search(query):
        row = next((t for t in things if t.kind == "site_search"), None)
        if row is not None:
            return row, f"{named[0]}: {named[1]}"

    # "open youtube and play something" is a play request
    plays = list(_PLAY.finditer(query))
    if plays:
        found = plays[-1]
        argument = query[found.end() :].strip(" ,.-?!")
        argument = _YOUTUBE_SUFFIX.sub("", argument)
        argument = _TRAILING_MANNERS.sub("", argument).strip(" ,.-?!")
        if argument:
            kind = "spotify" if _SPOTIFY.search(query) else "youtube"
            argument = media_argument(query, argument)
            if argument is None:
                # The title may live in earlier conversation turns.
                return None
            if kind == "youtube" and _words(argument) in {
                "something", "anything", "some music", "a song", "music"
            }:
                argument = "music"
            row = next((thing for thing in things if thing.kind == kind), None)
            if row is not None:
                return row, argument

    command = _OPEN_TARGET.search(query)
    if not command:
        return None
    named = _TRAILING_MANNERS.sub("", command.group("target")).strip(" ,.-?!")
    normalized = _words(named)
    normalized = re.sub(r"^(?:my|the)\s+", "", normalized)
    # "the files on my desktop" is the desktop.
    normalized = re.sub(r"^(?:the\s+)?(?:files|folders|contents|stuff)\s+(?:on|in)\s+(?:my|the)?\s*",
                        "", normalized)
    if not normalized or " and " in normalized:
        return None

    matches: list[tuple[int, int, Thing]] = []
    for thing in things:
        if thing.kind not in ("app", "place", "site", "file", "setting"):
            continue
        label = _words(thing.label)
        aliases = {label} | {_words(a) for a in thing.aliases}
        if thing.kind in ("place", "setting"):
            aliases.add(label.removesuffix(" folder"))
            aliases.add(label + " folder")
        if normalized in aliases:
            # Prefer the literal row name over an alias
            matches.append((2 if normalized == label else 1, -len(label), thing))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return matches[0][2], ""


def describe(things: list[Thing]) -> str:
    """The numbered list, as the model sees it."""
    rows = []
    for i, t in enumerate(things, 1):
        note = f" - say what to do, {t.wants}" if t.wants else ""
        rows.append(f"{i} {t.label} ({_WORD.get(t.kind, t.kind)}){note}")
    return (
        "\n\nON THIS COMPUTER, things you can do right now. One per line:"
        " number, what it is, and what kind of thing.\n" + "\n".join(rows)
    )


_WORD = {
    "app": "an installed app",
    "place": "a folder",
    "site": "a website",
    "file": "one of their files",
    "youtube": "plays it straight away",
    "spotify": "opens the search, cannot press play yet",
    "google": "a web search",
    "site_search": "opens that site's own search results",
    "setting": "a page in Windows Settings",
    "volume": "changes one app's volume",
    "remind": "sets a reminder on Mellow, which fires out loud",
    "pomodoro": "starts a focus round on Mellow",
    "pomodoro_stop": "stops the focus round",
}


def minutes(said: str) -> int | None:
    """A count of minutes out of "25", "twenty five" or "for half an hour"."""
    from mellowd import remind

    if not said:
        return None
    if remind._HALF.search("in " + said):
        return 30
    # Whitespace squashed so a spoken "twenty five" is one token to match against
    probe = re.sub(r"\s+", "", remind.join_numbers(said))
    found = re.search(remind._COUNT, probe, re.IGNORECASE)
    return remind._count(found.group(0)) if found else None


# doing


def youtube_top(query: str) -> str | None:
    """The first video for this search, as a watch URL, or None."""
    try:
        import urllib.parse

        import httpx

        r = httpx.get(
            "https://www.youtube.com/results?search_query="
            + urllib.parse.quote(query),
            headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en"},
            timeout=8.0,
            follow_redirects=True,
        )
        found = re.search(r'"videoId":"([A-Za-z0-9_-]{11})"', r.text)
        if not found:
            log.warning("youtube: no video id in the results for %r", query)
            return None
        log.info("youtube: %r -> %s", query, found.group(1))
        return "https://www.youtube.com/watch?v=" + found.group(1)
    except Exception:
        log.exception("youtube search failed")
        return None


def _front() -> tuple[int, str]:
    import ctypes as C

    user = C.windll.user32
    hwnd = user.GetForegroundWindow()
    n = user.GetWindowTextLengthW(hwnd)
    buf = C.create_unicode_buffer(n + 1)
    user.GetWindowTextW(hwnd, buf, n + 1)
    return hwnd, buf.value


def _raise(label: str) -> None:
    """Bring the first visible window whose title names `label` forward."""
    import ctypes as C
    import ctypes.wintypes as W

    user, wanted, found = C.windll.user32, label.lower(), []

    def each(hwnd, _):
        if user.IsWindowVisible(hwnd):
            n = user.GetWindowTextLengthW(hwnd)
            buf = C.create_unicode_buffer(n + 1)
            user.GetWindowTextW(hwnd, buf, n + 1)
            if wanted and wanted in buf.value.lower():
                found.append(hwnd)
                return False
        return True

    # capture.py declares EnumWindows' callback type; ctypes takes only that one.
    declared = user.EnumWindows.argtypes
    proc = declared[0] if declared else C.WINFUNCTYPE(C.c_bool, W.HWND, W.LPARAM)
    user.EnumWindows(proc(each), 0)
    if found:
        user.SetForegroundWindow(found[0])


def landed(before: tuple[int, str], label: str, cap: float = 3.0) -> bool:
    """Wait for what was just opened to reach the front, instead of a fixed sleep.

    Done when the window in front, or its title (a new tab), changes, plus a
    short settle. Brings it forward once if it's slow. False after `cap`.
    """
    start, nudged = time.monotonic(), False
    while time.monotonic() - start < cap:
        if _front() != before:
            time.sleep(0.18)
            log.info("act: %s in front after %.2fs", label, time.monotonic() - start)
            return True
        if not nudged and time.monotonic() - start > 0.6:
            nudged = True
            try:
                _raise(label)
            except Exception:
                # A nudge is a nicety; it must never end the turn.
                log.exception("act: could not bring %s forward", label)
        time.sleep(0.09)
    log.info("act: %s did not come to the front within %.1fs", label, cap)
    return False


def _launch(*argv: str) -> None:
    """Start something, detached, with no shell anywhere in the path."""
    subprocess.Popen(
        list(argv),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        close_fds=True,
    )


# Kinds that start a window; the same one again within RELAUNCH seconds is a repeat.
LAUNCHES = {"app", "place", "site", "file", "setting", "site_search", "youtube", "spotify", "google"}
RELAUNCH = 4.0
_last_launch: tuple[tuple, float] = ((), 0.0)


def run(thing: Thing, argument: str = "") -> str:
    """Do it."""
    global _last_launch
    kind, target = thing.kind, thing.target
    if kind in LAUNCHES:
        # Guard: a retry loop must not open the same window again and again.
        key = (kind, target, argument.strip().lower())
        if _last_launch[0] == key and time.monotonic() - _last_launch[1] < RELAUNCH:
            log.info("act: %s was just opened; not opening it again", thing.label)
            return f"{thing.label} is already opening"
        _last_launch = (key, time.monotonic())
    perf.mark("action_sent")
    if kind == "app":
        _launch("explorer.exe", "shell:AppsFolder\\" + target)
        return f"opened {thing.label}"
    if kind == "place":
        _launch("explorer.exe", target)
        return f"opened {thing.label}"
    if kind in ("site", "file", "setting"):
        os.startfile(target)
        return f"opened {thing.label}"
    if kind == "site_search":
        import urllib.parse

        name, _, wanted = argument.partition(":")
        site = next((s for s in SEARCHABLE if s.lower() == name.strip().lower()), None)
        wanted = wanted.strip() or name.strip()
        if site is None:
            # Named a site with no search of its own; a web search still helps.
            os.startfile("https://www.google.com/search?q=" + urllib.parse.quote_plus(wanted))
            return f"searched for {wanted}"
        os.startfile(SITES[site][1].format(urllib.parse.quote_plus(wanted)))
        return f"searched {site} for {wanted}"
    if kind == "youtube":
        import urllib.parse

        query = argument.strip() or "music"
        url = youtube_top(query)
        os.startfile(
            url
            or "https://www.youtube.com/results?search_query="
            + urllib.parse.quote_plus(query)
        )
        return f"playing {query}" if url else f"searched youtube for {query}"
    if kind == "spotify":
        # No autoplay parameter exists
        os.startfile("spotify:search:" + argument)
        return f"searched spotify for {argument}"
    if kind == "google":
        import urllib.parse

        os.startfile(
            "https://www.google.com/search?q=" + urllib.parse.quote(argument)
        )
        return f"searched for {argument}"
    if kind == "volume":
        from mellowd import volume

        app, level = _volume_args(argument)
        if app is None:
            return "could not tell which app or how loud"
        return volume.set_for(app, level)
    if kind == "remind":
        from mellowd import remind

        done = remind.add(argument)
        if done is None:
            # The one thing that cannot be guessed.
            return "could not tell when that should be"
        item, when = done
        return f"reminder {when}: {item['text']}"
    if kind == "pomodoro":
        return f"starting a {minutes(argument) or 25} minute focus round"
    if kind == "pomodoro_stop":
        return "stopping the focus timer"
    return f"nothing to do for {kind}"


def _volume_args(argument: str) -> tuple[str | None, float]:
    """("spotify", 0.5) out of "spotify 50" or "spotify to 50 percent"."""
    found = re.search(r"(\d{1,3})", argument)
    if not found:
        return None, 0.0
    level = max(0, min(100, int(found.group(1)))) / 100.0
    app = argument[: found.start()].strip(" to%").strip()
    return (app or None), level
