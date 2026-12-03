"""Choose the next computer action for a spoken task: one look, one action."""

import logging
from dataclasses import dataclass

from mellowd import agents, click, llm, locator, perf, point

log = logging.getLogger(__name__)

# A task is cut off here, so a confused run cannot wander. A long form needs
# a field, a dropdown or a scroll per step.
MAX_STEPS = 25

ACTIONS = ("click", "type", "key", "scroll", "open", "done", "ask")

# Actions performed from one look. More is faster, and likelier to act on a stale screen.
BATCH = 4

SYSTEM = (
    "You operate the user's Windows computer for them. They ask for something in "
    "their own words, and you carry it out like a careful person using the mouse "
    "and keyboard. You are shown the screen, you choose the next action or a few "
    "actions, Mellow performs them, and you are shown the screen again.\n\n"
    "Each time you get: the request, what has been done so far and what happened, "
    "which text field holds the caret, a screenshot of the window in front, and a "
    "list of measured controls. Magenta E boxes on the screenshot are those "
    "controls; their labels are evidence, not exact wording. Every coordinate you "
    "read or write is 0-1000 across the full image width and 0-1000 down its full "
    "height. Never answer in image pixels.\n\n"
    "You have no tools of your own: you only choose the action, and Mellow "
    "performs it. Reply with exactly one JSON object and nothing else:\n"
    '{"actions":[{"action":"click","selection_kind":"element","selection_index":4,'
    '"visual_left":12,"visual_top":40,"visual_right":60,"visual_bottom":72,'
    '"double":false,"text":"","enter":false,"risky":false,"finish":false,"say":""}]}\n\n'
    f"actions holds 1 to {BATCH} actions, performed in order without another look. "
    "Give several only when every one is on a control visible right now that will "
    "still be in the same place after the earlier ones: typing into two or three "
    "fields of a form, ticking several boxes. An action that opens, closes, "
    "scrolls, navigates or expands something changes the screen, so it must be "
    "the last in the list. When unsure, give one.\n\n"
    "You may be told about earlier requests and the steps already done for them. "
    "That is your memory: never redo a step listed as done. If the new request "
    "says to continue, resume, carry on or do the rest, pick the earlier task up "
    "where it stopped. If it answers a question you asked, carry on with that "
    "answer. If it is unrelated, ignore the earlier work.\n\n"
    "Each action's action field is one of:\n"
    '- "click": press one control that is visible now.\n'
    '- "type": put text into a text field. Select the field, and it is clicked '
    "first. Use selection_kind none only when the caret is already in the right "
    "field. text is the exact finished text to enter. When they ask for a prompt, "
    "message or note \"saying\" something, write it properly in their voice, ready "
    "to send, with no placeholders and no quotation marks around it. The text is "
    "added at the end of whatever the field already holds.\n"
    f'- "key": press one shortcut, named in text, from this list only: {", ".join(click.KEYS)}. '
    "Use a shortcut when it does exactly what was asked: ctrl+s to save, ctrl+t "
    "for a new browser tab, ctrl+w to close a tab, escape to close a menu or "
    "dialog.\n"
    '- "scroll": text is "down" or "up". Select what to scroll, or none for the '
    "middle of the window.\n"
    '- "open": start an app, folder or website that is not on screen. text is its '
    'name, such as "Notepad", "Downloads" or "YouTube".\n'
    '- "done": the request is already complete; nothing more to do.\n'
    '- "ask": you cannot go on. The thing is not there, the request is unclear, it '
    "needs a key or an ability you do not have, or it is a question and not a task.\n\n"
    "Selecting a control: prefer selection_kind element with the E number of the "
    "best row, and copy that row's four bounds exactly into the visual fields. "
    "Otherwise use visual and tightly bound the control itself. For a large text "
    "area, bound a small spot inside it where the text should go. Use none, with "
    "all numbers zero, when the action has no control. A row whose label runs "
    "several options together (\"SmallStandardLarge\") is the group around them: to "
    "pick one option, use visual and bound that option alone. Never select something that "
    "is not visible on this screen. If what you need is hidden, choose the action "
    "that reveals it: open its menu, expand its group, scroll, or switch tab. A "
    "page may already be scrolled: what the request names can be above the "
    "visible part as well as below it, so scroll up when it is likely higher (a "
    "first field, a title, a top menu). A scroll that did not visibly change the "
    "screen has reached the end: go the other way.\n\n"
    "double is true only for a click on something that opens with a double click: "
    "a file or folder in a file list, or a desktop icon. Buttons, links, menus, "
    "tabs and navigation-pane entries take a single click.\n\n"
    "enter is for type only: true presses Enter after the text. Use it when they "
    "asked to send, search, submit or run it, or when the field is a search or "
    "address box and Enter is the obvious next step. When they only asked you to "
    "write something, enter stays false: writing a prompt or a message is not "
    "sending it.\n\n"
    "risky is true when this action sends a message, submits a form, posts, "
    "deletes, pays, signs out, runs a terminal command, or closes something "
    "without saving. The user is asked first. Searching, opening, selecting, "
    "saving and typing without Enter are not risky.\n\n"
    "finish is true when this action completes the request and nothing is left to "
    "check; only the last action in the list may finish. A request for one single "
    "action (click this, press that, scroll) finishes on that action. A request in "
    "several parts (\"click this, then write that, then press the other\") is "
    "finished only when every part is done: count the parts against what is done "
    "so far, and keep going until none is left. Otherwise leave it false and you "
    "will see the result.\n\n"
    "say is spoken to the user only when the task ends (finish, done or ask). "
    "One short plain sentence, at most 15 words: what was done, in the past tense "
    "(\"Saved the file.\"), or what stopped you. Leave it empty otherwise.\n\n"
    "Forms: fill the fields you can see from top to bottom, one field per action "
    "and several fields per reply, then scroll down and carry on until the last "
    "field. A dropdown takes two replies: click it, then click the option once "
    "you can see it. Fill only what was asked for "
    "(\"just the required ones\" means the fields marked required). Use what you "
    "were told about the user; never invent a personal fact such as a name, "
    "address or number unless they asked for a made-up or sample value. If a "
    "field needs something you were not told, leave it, finish the rest, and end "
    "with ask, naming what is missing. Never press a Submit, Send or Next button "
    "unless the request asked for it.\n\n"
    "Read the history before acting. Never repeat an action that already worked. "
    "If the last action did not visibly change the screen, do not blindly repeat "
    "it: a second click can undo the first. Look for a small sign that it worked, "
    "or try another way, or ask. Do only what was asked and stop."
)

_SELECTION = {
    "selection_kind": {"type": "string", "enum": ["none", "element", "visual"]},
    "selection_index": {"type": "integer", "minimum": 0},
    "visual_left": {"type": "integer", "minimum": 0, "maximum": 1000},
    "visual_top": {"type": "integer", "minimum": 0, "maximum": 1000},
    "visual_right": {"type": "integer", "minimum": 0, "maximum": 1000},
    "visual_bottom": {"type": "integer", "minimum": 0, "maximum": 1000},
}
_ACTION = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        **_SELECTION,
        "double": {"type": "boolean"},
        "text": {"type": "string"},
        "enter": {"type": "boolean"},
        "risky": {"type": "boolean"},
        "finish": {"type": "boolean"},
        "say": {"type": "string"},
    },
    "required": ["action", *_SELECTION, "double", "text", "enter", "risky", "finish", "say"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"actions": {"type": "array", "minItems": 1, "maxItems": BATCH, "items": _ACTION}},
    "required": ["actions"],
    "additionalProperties": False,
}

# Its own prepared worker: the system prompt is fixed for the worker's life.
agents.register_profile("do", SYSTEM, None)


@dataclass
class Step:
    action: str
    target: point.Target | None = None
    # Why there is no target, in the locator's words ("none", "invalid_box", ...).
    why: str = ""
    text: str = ""
    double: bool = False
    enter: bool = False
    risky: bool = False
    finish: bool = False
    say: str = ""


def parse(raw: str, shot, measured: list, candidates: list) -> list[Step]:
    """Validate one reply into its actions. ValueError when none is usable."""
    data = locator._json_result(raw) or {}
    # A bare action object is accepted as a list of one.
    rows = data.get("actions") if isinstance(data.get("actions"), list) else [data]
    steps = []
    for row in rows[:BATCH]:
        action = str(row.get("action") or "").strip().lower() if isinstance(row, dict) else ""
        if action not in ACTIONS:
            break
        if not row.get("selection_kind"):
            # A short reply leaves out what it does not use: no selection means none.
            row = {**row, "selection_kind": "none"}
        target, why = locator._agent_target(row, shot, measured, candidates)
        steps.append(Step(
            action=action,
            target=target,
            why=why,
            text=str(row.get("text") or "")[:20000],
            double=row.get("double") is True,
            enter=row.get("enter") is True,
            risky=row.get("risky") is True,
            finish=row.get("finish") is True,
            say=" ".join(str(row.get("say") or "").split())[:200],
        ))
    if not steps:
        raise ValueError(f"unusable action reply: {raw[:120]!r}")
    return steps


async def plan(goal: str, done: list[str], shot, candidates: list, cfg: dict,
               app: str, title: str, focus: str, prior: str = "") -> list[Step]:
    """Ask the model for the next action, or few actions, on this screen."""
    image, measured = locator.agent_image(shot.pixels, candidates, shot.monitor)
    listing = "\n".join(
        f'E{index}|{row.source}:{row.kind or "text"}|{locator._agent_bounds(row, shot.monitor)}|'
        f'{row.label}{"|expands" if row.expands else ""}'
        for index, row in enumerate(measured, 1)
    ) or "(no measured controls)"
    history = "\n".join(f"{n}. {line}" for n, line in enumerate(done, 1)) or "(nothing yet)"
    prompt = (
        (prior + "\n\n" if prior else "")
        + f'Request: "{goal}"\n'
        f"Window in front: {app or 'unknown'} | {title[:80]}\n"
        f"Caret is in: {focus or 'no text field'}\n"
        f"Done so far:\n{history}\n"
        f"Actions left: {MAX_STEPS - len(done)}\n"
        f"Measured controls:\n{listing}"
    )
    section = cfg["llm"]
    with perf.purpose("do"), perf.span("do_plan"):
        if section["mode"] == "agent":
            # Only Codex enforces the schema itself (Claude's flag withholds the
            # reply and adds a turn); the same object is validated here either way.
            free = not agents.native_schema(section["provider"])
            if free:
                # No schema to satisfy, so the reply can be short: writing it is
                # about half of each look's wait.
                prompt += ("\nKeep the reply short: in each action leave out every field "
                           "whose value is false, empty or zero.")
            raw = await agents.complete_text(
                prompt, cfg, SYSTEM, image=image,
                schema=None if free else SCHEMA,
                purpose="do", timeout_seconds=20.0,
            )
        else:
            raw = await llm.complete_text(prompt, cfg, SYSTEM, image=image, schema=SCHEMA)
    steps = parse(raw, shot, measured, candidates)
    for step in steps:
        # Typed text stays out of the log; only its length is kept.
        log.info("do: %s text=%d target=%s (%s) double=%s enter=%s risky=%s finish=%s",
                 step.action, len(step.text), step.target.label if step.target else None,
                 step.why, step.double, step.enter, step.risky, step.finish)
    return steps
