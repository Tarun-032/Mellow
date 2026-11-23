import { emit } from "@tauri-apps/api/event";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  LIMITS,
  PHASE_LABEL,
  SETTING_LABEL,
  mmss,
  type Setting,
  type usePomodoro,
} from "./usePomodoro";

// Same HTTP host as Settings for reminder CRUD.
const API = "http://127.0.0.1:8765";

export type Reminder = {
  id: string;
  time: string;
  text: string;
  daily: boolean;
  last_fired: string;
};

type Draft = { id?: string; time: string; text: string; daily: boolean };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) throw new Error(`mellowd said ${res.status}`);
  return (await res.json()) as T;
}

const hhmm = (date: Date) =>
  `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;

/** Panel frame using the speech-bubble 9-slice. */
function Panel({
  title,
  actions,
  children,
}: {
  title: string;
  actions: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="panel">
      <div className="panel__bar">
        <span className="panel__title">{title}</span>
        <span className="panel__actions">{actions}</span>
      </div>
      {children}
    </div>
  );
}

/** Stepper for one settable number (buttons, not an input). */
function Stepper({
  name,
  value,
  onStep,
}: {
  name: Setting;
  value: number;
  onStep: (key: Setting, step: number) => void;
}) {
  const [low, high, step] = LIMITS[name];
  return (
    <div className="panel__row panel__setting">
      <span className="panel__opt">{SETTING_LABEL[name]}</span>
      <button
        className="panel__btn panel__btn--step"
        onClick={() => onStep(name, -step)}
        disabled={value <= low}
        aria-label={`less ${name}`}
      >
        &minus;
      </button>
      <span className="panel__num">{value}</span>
      <button
        className="panel__btn panel__btn--step"
        onClick={() => onStep(name, step)}
        disabled={value >= high}
        aria-label={`more ${name}`}
      >
        +
      </button>
    </div>
  );
}

export function PomodoroPanel({
  timer,
  onClose,
}: {
  timer: ReturnType<typeof usePomodoro>;
  onClose: () => void;
}) {
  const idle = !timer.running && !timer.paused;
  // Spell the phase so a bare clock doesn't look running.
  const status = idle
    ? "Ready"
    : timer.paused
      ? "Paused"
      : PHASE_LABEL[timer.phase];
  const tone =
    idle || timer.paused
      ? "idle"
      : timer.phase === "focus"
        ? "focus"
        : "break";
  return (
    <Panel
      title="Pomodoro"
      actions={
        <button className="panel__btn" onClick={onClose}>
          Close
        </button>
      }
    >
      <div className={`panel__clock panel__clock--${tone}`}>
        <span className="panel__phase">{status}</span>
        <span className="panel__count">{mmss(timer.remaining)}</span>
      </div>
      {idle ? (
        // Steppers replace the idle subtitle.
        <div className="panel__settings">
          {(Object.keys(LIMITS) as Setting[]).map((name) => (
            <Stepper
              key={name}
              name={name}
              value={timer.settings[name]}
              onStep={timer.adjust}
            />
          ))}
        </div>
      ) : (
        <p className="panel__round">
          round {timer.round} of {timer.rounds}
        </p>
      )}
      <div className="panel__row panel__row--buttons">
        {idle ? (
          <button className="panel__btn panel__btn--wide" onClick={() => timer.start()}>
            Start
          </button>
        ) : (
          <>
            <button
              className="panel__btn panel__btn--wide"
              onClick={timer.paused ? timer.resume : timer.pause}
            >
              {timer.paused ? "Resume" : "Pause"}
            </button>
            <button className="panel__btn panel__btn--wide" onClick={timer.stop}>
              Stop
            </button>
          </>
        )}
      </div>
    </Panel>
  );
}

/** Type to Mellow: a typed request instead of a spoken one. */
export function PromptPanel({
  onSend,
  onClose,
  onType,
  send,
  state,
  dictation,
}: {
  onSend: (text: string) => void;
  onClose: () => void;
  // Keeps Mellow from dozing off mid-sentence.
  onType: () => void;
  send: (msg: object) => void;
  // Sidecar state, to notice a mic that failed to start.
  state: string;
  dictation: { text: string; at: number } | null;
}) {
  const [text, setText] = useState("");
  // off -> on (recording) -> busy (transcribing) -> off.
  const [mic, setMic] = useState<"off" | "on" | "busy">("off");
  const [missed, setMissed] = useState(false);
  const micRef = useRef(mic);
  micRef.current = mic;
  const heard = useRef(false);
  const input = useRef<HTMLTextAreaElement>(null);

  // Borrow keyboard focus while open; Rust hands it back to the previous app.
  // A recording left running when the box closes is stopped; its words are dropped.
  useEffect(() => {
    emit("pet-focus", { focus: true }).catch(() => {});
    return () => {
      if (micRef.current === "on") send({ type: "dictate_end" });
      emit("pet-focus", { focus: false }).catch(() => {});
    };
  }, [send]);

  // Spoken words land in the box for editing; nothing is sent.
  useEffect(() => {
    if (!dictation || micRef.current === "off") return;
    const words = dictation.text.trim();
    setMissed(!words);
    if (words) setText((old) => (old.trim() ? `${old.trimEnd()} ${words}` : words).slice(0, 2000));
    setMic("off");
    input.current?.focus();
  }, [dictation]);

  // The mic never started or transcription failed: back to off.
  useEffect(() => {
    if (mic === "on" && state === "listening") heard.current = true;
    if (state === "idle" && (mic === "busy" || (mic === "on" && heard.current))) setMic("off");
  }, [state, mic]);

  const toggleMic = () => {
    if (mic === "off") {
      heard.current = false;
      setMissed(false);
      setMic("on");
      send({ type: "dictate_start" });
    } else if (mic === "on") {
      setMic("busy");
      send({ type: "dictate_end" });
    }
  };

  const submit = () => {
    const request = text.trim();
    if (request && mic === "off") onSend(request);
  };

  // Enter sends, Shift+Enter is a new line, Esc or a click on Mellow closes.
  return (
    <div className="prompt">
      <textarea
        ref={input}
        className="prompt__input"
        autoFocus
        rows={1}
        maxLength={2000}
        placeholder={
          mic === "on" ? "Listening..." : mic === "busy" ? "Writing it down..." : missed ? "Didn't catch that, try again" : "Ask Mellow anything..."
        }
        aria-label="Message for Mellow"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          onType();
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
          if (e.key === "Escape") onClose();
        }}
      />
      <button
        className={`prompt__mic prompt__mic--${mic}`}
        onClick={toggleMic}
        disabled={mic === "busy"}
        aria-label={mic === "on" ? "Stop and type what I said" : "Speak instead of typing"}
        aria-pressed={mic === "on"}
      >
        {/* Microphone. */}
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path d="M8 2a2 2 0 0 0-2 2v4a2 2 0 0 0 4 0V4a2 2 0 0 0-2-2ZM4 8a4 4 0 0 0 8 0M8 12v2" />
        </svg>
      </button>
      <button className="prompt__send" onClick={submit} disabled={!text.trim() || mic !== "off"} aria-label="Send">
        {/* Enter arrow (↵). */}
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path d="M12 3v6H4M7 6 4 9l3 3" />
        </svg>
      </button>
    </div>
  );
}

export function ReminderPanel({ onClose }: { onClose: () => void }) {
  // null = first fetch in flight (vs empty list).
  const [items, setItems] = useState<Reminder[] | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [error, setError] = useState("");
  const typing = draft !== null;

  useEffect(() => {
    request<{ reminders: Reminder[] }>("/reminders")
      .then((data) => setItems(data.reminders))
      .catch(() => {
        setItems([]);
        setError("can't reach mellowd");
      });
  }, []);

  // Borrow keyboard focus only while a field needs it.
  useEffect(() => {
    emit("pet-focus", { focus: typing }).catch(() => {});
  }, [typing]);
  // Always return focus when the panel closes.
  useEffect(
    () => () => {
      emit("pet-focus", { focus: false }).catch(() => {});
    },
    [],
  );

  const persist = useCallback(async (next: Draft[]) => {
    try {
      const data = await request<{ reminders: Reminder[] }>("/reminders", {
        method: "PUT",
        body: JSON.stringify({ reminders: next }),
      });
      // Show the sidecar's normalised list as ground truth.
      setItems(data.reminders);
      setError("");
      return true;
    } catch {
      setError("couldn't save that");
      return false;
    }
  }, []);

  const save = async () => {
    if (!draft || !draft.text.trim()) return;
    const rest = (items ?? []).filter((item) => item.id !== draft.id);
    const ok = await persist(
      [...rest, draft].sort((a, b) => a.time.localeCompare(b.time)),
    );
    // Close after save — storage is the confirmation.
    if (ok) onClose();
  };

  const remove = (id: string) =>
    persist((items ?? []).filter((item) => item.id !== id));

  return (
    <Panel
      title="Reminder"
      actions={
        <>
          {!typing && (
            <button
              className="panel__btn"
              onClick={() =>
                setDraft({ time: hhmm(new Date()), text: "", daily: false })
              }
            >
              Add
            </button>
          )}
          <button className="panel__btn" onClick={onClose}>
            Close
          </button>
        </>
      }
    >
      {items === null ? (
        <p className="panel__hint">one moment...</p>
      ) : items.length === 0 && !typing ? (
        <p className="panel__hint">
          Add a reminder and Mellow will tell you on time.
        </p>
      ) : (
        <ul className="panel__list">
          {items.map((item) => (
            <li className="panel__row" key={item.id}>
              <span className="panel__time">{item.time}</span>
              <span className="panel__what">{item.text}</span>
              <span className="panel__when">{item.daily ? "Daily" : "Once"}</span>
              <button
                className="panel__btn"
                onClick={() =>
                  setDraft({
                    id: item.id,
                    time: item.time,
                    text: item.text,
                    daily: item.daily,
                  })
                }
              >
                Edit
              </button>
              <button
                className="panel__btn"
                onClick={() => remove(item.id)}
                aria-label={`delete ${item.text}`}
              >
                &times;
              </button>
            </li>
          ))}
        </ul>
      )}

      {draft && (
        <div className="panel__form">
          <div className="panel__row">
            <input
              className="panel__input panel__input--time"
              type="time"
              value={draft.time}
              onChange={(e) => setDraft({ ...draft, time: e.target.value })}
            />
            <button
              className={`panel__btn${draft.daily ? " panel__btn--ghost" : ""}`}
              onClick={() => setDraft({ ...draft, daily: false })}
            >
              Once
            </button>
            <button
              className={`panel__btn${draft.daily ? "" : " panel__btn--ghost"}`}
              onClick={() => setDraft({ ...draft, daily: true })}
            >
              Daily
            </button>
          </div>
          <div className="panel__row">
            <input
              className="panel__input"
              autoFocus
              maxLength={200}
              placeholder="What should Mellow remind you?"
              value={draft.text}
              onChange={(e) => setDraft({ ...draft, text: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter") save();
                if (e.key === "Escape") setDraft(null);
              }}
            />
          </div>
          <div className="panel__row panel__row--buttons">
            <button
              className="panel__btn panel__btn--wide"
              onClick={() => setDraft(null)}
            >
              Cancel
            </button>
            <button
              className="panel__btn panel__btn--wide"
              onClick={save}
              disabled={!draft.text.trim()}
            >
              Save
            </button>
          </div>
        </div>
      )}
      {error && <p className="panel__hint panel__hint--error">{error}</p>}
    </Panel>
  );
}
