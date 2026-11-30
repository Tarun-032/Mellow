import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { emit, listen } from "@tauri-apps/api/event";
import Meetings, { Confirm } from "../meetings/Meetings";
import { MEETING_OPEN } from "../meetings/useMeeting";
import {
  Action,
  AgentFields,
  Capability,
  CloudFields,
  Mode,
  ModeToggle,
  Notice,
  NoticeData,
  Preset,
  request,
  Transport,
  ENGINE_HINTS,
  type AgentInfo,
  type TtsEngine,
  type TtsEngineInfo,
  type TtsSettings,
} from "../ui/fields";
import { CoatEditor } from "./CoatEditor";
import { type Coat } from "../ui/coat";
import Updates from "./Updates";
import Personalization, { type Profile } from "./Personalization";
import { useUpdates } from "./useUpdates";
import "./settings.css";

type SettingsData = {
  llm: Transport & {
    max_tokens: number;
    reasoning_effort: string;
    agent_speed: "fast" | "balanced" | "deep";
    temperature: number;
    /** auto guesses from the model name; on/off override the guess. */
    vision: string;
    api_provider?: string;
    api_base_url?: string;
    api_model?: string;
    agent_provider?: string;
    agent_model?: string;
  };
  stt: Transport & {
    /** Device name, or null for the Windows default (not an index). */
    local_model: string;
    input_device: string | null;
  };
  tts: TtsSettings & {
    speech_speed: number;
    speak: boolean;
  };
  system_prompt: string;
  /** About you: sent with every answer, memory on or off. Older configs may lack it. */
  profile?: Profile;
  /** Session event log master switch. */
  remember_conversations: boolean;
  /** AI enabled; false = pet-only mode. */
  ai_enabled: boolean;
  writing_enabled: boolean;
  drawing_enabled: boolean;
  click_enabled: boolean;
  research_enabled?: boolean;
  /** Mellow's five-colour coat. */
  coat: Coat;
};

type Device = {
  name: string;
  channels: number;
  default_samplerate: number;
  default: boolean;
};

type ConfigResponse = {
  settings: SettingsData;
  presets: Record<Capability, Record<string, Preset>>;
  stt_models: Record<string, string>;
  tts_voices: Record<string, string>;
  tts_engines: Record<TtsEngine, TtsEngineInfo>;
  reasoning_efforts: string[];
  vision_modes: string[];
  default_prompt: string;
};

type SaveResponse = {
  settings: SettingsData;
  engine_changed: boolean;
};

type EngineSaveAction = "save" | "connect";

function engineBaseUrl(value: string): string {
  let normalized = value.trim().replace(/\/+$/, "");
  for (const endpoint of [
    "/chat/completions",
    "/audio/speech",
    "/audio/transcriptions",
  ]) {
    if (normalized.endsWith(endpoint)) {
      normalized = normalized.slice(0, -endpoint.length);
      break;
    }
  }
  return normalized;
}

/** Fields that define the conversation engine (see _engine_signature). */
function engineKey(settings: SettingsData): string {
  if (!settings.ai_enabled) return JSON.stringify(["pet"]);
  const { mode, provider, base_url, model, agent_speed } = settings.llm;
  if (mode === "agent") {
    return JSON.stringify(["ai", mode, provider.trim(), model.trim(), agent_speed]);
  }
  return JSON.stringify([
    "ai",
    mode,
    provider.trim(),
    engineBaseUrl(base_url),
    model.trim(),
  ]);
}

type Voice = { id: string; name: string };

type SettingsPage =
  | "customize"
  | "engine"
  | "stt"
  | "tts"
  | "abilities"
  | "sessions"
  | "personalization"
  | "meetings"
  | "updates"
  | "advanced";

/** Pages that save as you go, so they get no Save changes bar. */
const SAVES_ITSELF = new Set<SettingsPage>(["meetings", "updates", "abilities", "sessions"]);

const SETTINGS_PAGES: Array<{
  id: SettingsPage;
  label: string;
  description: string;
}> = [
  {
    id: "customize",
    label: "Customize Mellow",
    description: "Appearance",
  },
  {
    id: "engine",
    label: "Engine",
    description: "Choose how Mellow thinks",
  },
  {
    id: "stt",
    label: "Speech to text",
    description: "Microphone and transcription",
  },
  {
    id: "tts",
    label: "Text to speech",
    description: "Voice and playback",
  },
  {
    id: "abilities",
    label: "Abilities",
    description: "Screen guidance, clicking, web research and writing",
  },
  {
    id: "sessions",
    label: "Sessions",
    description: "Saved conversations",
  },
  { id: "personalization", label: "Personalization", description: "About you, personality and memory" },
  { id: "meetings", label: "Meetings", description: "Transcripts and meeting notes" },
  {
    id: "updates",
    label: "Updates",
    description: "Version and new releases",
  },
  {
    id: "advanced",
    label: "Advanced",
    description: "Model and vision controls",
  },
];

/** One line of the history index — no session file has been opened yet. */
type SessionEntry = {
  id: string;
  /** "conversation" today; "agent" once background agents run (roadmap 16). */
  kind: string;
  /** The session that spawned this one, for an agent run. Empty otherwise. */
  parent: string;
  started_at: string;
  ended_at: string;
  title: string;
  /** Exchange count (not raw event count). */
  turns: number;
  events: number;
};

/** One session event (typed or generic). */
type SessionEvent = {
  seq: number;
  ts: string;
  type: string;
  text?: string;
  model?: string;
  provider?: string;
  aborted?: boolean;
  status?: string;
  label?: string;
  double?: boolean;
  title?: string;
  keys?: string;
  name?: string;
  what?: string;
  reason?: string;
};

/** What Mellow did, in a few words; null hides bookkeeping (routes, "did" echoes). */
function actionNote(event: SessionEvent): string | null {
  switch (event.type) {
    case "screen_captured":
      return `Looked at ${event.title?.split(" - ").pop() || "the screen"}`;
    case "clicked":
      return `${event.double ? "Double-clicked" : "Clicked"} ${event.label || "something"}`;
    case "click_refused":
      return `Didn't click ${event.label || "it"}`;
    case "pressed":
      return `Pressed ${event.keys}`;
    case "acted":
      return event.what === "app" ? `Opened ${event.name}` : null;
    case "writing_result":
      return event.status === "inserted" ? `Typed "${event.text}"` : "Didn't type it";
    case "tool_result":
      return `Researched ${event.title || event.what}`;
    case "turn_failed":
      return event.reason || "That turn failed";
    default:
      return null;
  }
}

/** Chat lines as they are; each run of actions folded into one quiet line. */
function transcriptLines(events: SessionEvent[]) {
  const lines: ({ chat: SessionEvent } | { seq: number; notes: string[] })[] = [];
  for (const event of events) {
    if (event.type === "user_said" || event.type === "assistant_said") {
      lines.push({ chat: event });
      continue;
    }
    const note = actionNote(event);
    if (!note) continue;
    const last = lines[lines.length - 1];
    if (last && "notes" in last) {
      if (last.notes[last.notes.length - 1] !== note) last.notes.push(note);
    } else lines.push({ seq: event.seq, notes: [note] });
  }
  return lines;
}

/** Session time range for the history list. */
function span(started: string, ended: string): string {
  const from = new Date(started);
  const to = new Date(ended);
  if (Number.isNaN(from.valueOf())) return "Unknown time";
  const clock = (d: Date) =>
    d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  const date = (d: Date) =>
    d.toDateString() === new Date().toDateString()
      ? "Today"
      : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  if (Number.isNaN(to.valueOf())) return `${date(from)}, ${clock(from)}`;
  // Include both dates when the range crosses midnight.
  return from.toDateString() === to.toDateString()
    ? `${date(from)}, ${clock(from)} – ${clock(to)}`
    : `${date(from)} ${clock(from)} – ${date(to)} ${clock(to)}`;
}

/** Which button is running. Only one action at a time makes sense. */
type Notice = NoticeData;

/** What to type in the model box, per hosted voice provider. */
const TTS_MODEL_HINTS: Record<string, string> = {
  elevenlabs: "e.g. eleven_flash_v2_5 or eleven_multilingual_v2",
  openrouter: "e.g. fish-audio/s2.1-pro-free:free",
  openai: "e.g. gpt-4o-mini-tts",
  groq: "e.g. canopylabs/orpheus-v1-english",
};

const EFFORT_LABELS: Record<string, string> = {
  "": "Provider default",
  none: "None · no thinking",
  default: "Default · Qwen thinking on",
  low: "Low",
  medium: "Medium",
  high: "High",
};

const VISION_LABELS: Record<string, string> = {
  auto: "Auto · guess from the model name",
  on: "Can see screenshots",
  off: "Cannot see screenshots",
};

export default function Settings() {
  const updates = useUpdates();
  const [activePage, setActivePage] = useState<SettingsPage>(() => localStorage.getItem(MEETING_OPEN) ? "meetings" : "engine");
  // `visit` remounts Meetings so the sidebar always lands on the list; `deep` says
  // whether that fresh mount should jump straight to the meeting Mellow asked for.
  const [meetingsEntry, setMeetingsEntry] = useState(() => ({ visit: 0, deep: !!localStorage.getItem(MEETING_OPEN) }));
  useEffect(() => {
    localStorage.removeItem(MEETING_OPEN);
    const stop = listen("open-meetings", () => {
      setActivePage("meetings");
      setMeetingsEntry(entry => ({ visit: entry.visit + 1, deep: true }));
      localStorage.removeItem(MEETING_OPEN);
    });
    return () => { stop.then(off => off()).catch(() => {}); };
  }, []);
  const [navQuery, setNavQuery] = useState("");
  const [form, setForm] = useState<SettingsData | null>(null);
  const [savedEngineKey, setSavedEngineKey] = useState<string | null>(null);
  const engineDrafts = useRef<Partial<Record<Mode, SettingsData["llm"]>>>({});
  const [pendingEngineAction, setPendingEngineAction] =
    useState<EngineSaveAction | null>(null);
  const [presets, setPresets] = useState<Record<Capability, Record<string, Preset>> | null>(null);
  const [sttModels, setSttModels] = useState<Record<string, string>>({});
  const [ttsEngines, setTtsEngines] = useState<Partial<Record<TtsEngine, TtsEngineInfo>>>({});
  // The on-device voice being downloaded from this page, if any.
  const [engineDownload, setEngineDownload] =
    useState<{ engine: TtsEngine; pct: number; error: string } | null>(null);
  const [efforts, setEfforts] = useState<string[]>([""]);
  const [visionModes, setVisionModes] = useState<string[]>(["auto"]);
  const [defaultPrompt, setDefaultPrompt] = useState("");
  const [devices, setDevices] = useState<Device[]>([]);
  // Live agent CLI + model catalogue (refresh re-probes).
  const [agents, setAgents] = useState<AgentInfo[]>([]);
  const [agentsLoading, setAgentsLoading] = useState(true);
  const [agentsError, setAgentsError] = useState(false);
  const agentsRequest = useRef(0);
  const loadAgents = (refresh = false) => {
    const id = ++agentsRequest.current;
    setAgentsLoading(true);
    setAgentsError(false);
    request<{ agents: AgentInfo[] }>(`/agents${refresh ? "?refresh=true" : ""}`)
      .then((result) => { if (id === agentsRequest.current) setAgents(result.agents); })
      .catch(() => { if (id === agentsRequest.current) setAgentsError(true); })
      .finally(() => { if (id === agentsRequest.current) setAgentsLoading(false); });
  };
  // Cloud model list for the key currently in the box.
  const [voices, setVoices] = useState<Voice[]>([]);
  const [busy, setBusy] = useState<Action | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  // History: index always; transcript on open.
  const [history, setHistory] = useState<SessionEntry[] | null>(null);
  const [openSession, setOpenSession] = useState<{
    entry: SessionEntry;
    events: SessionEvent[];
  } | null>(null);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);

  const loadHistory = () => {
    setHistoryBusy(true);
    request<{ sessions: SessionEntry[] }>("/history")
      .then((result) => setHistory(result.sessions))
      .catch(() => setHistory([]))
      .finally(() => setHistoryBusy(false));
  };

  const openTranscript = (entry: SessionEntry) => {
    if (openSession?.entry.id === entry.id) {
      setOpenSession(null);
      return;
    }
    setHistoryBusy(true);
    request<{ events: SessionEvent[] }>(`/history/${entry.id}`)
      .then((result) => setOpenSession({ entry, events: result.events }))
      .catch(() => void 0)
      .finally(() => setHistoryBusy(false));
  };

  // Select-and-delete, the way Meetings does it.
  const [historySelecting, setHistorySelecting] = useState(false);
  const [historyPicked, setHistoryPicked] = useState<Set<string>>(new Set());
  const [confirmDeletePicked, setConfirmDeletePicked] = useState(false);
  const leaveHistorySelect = () => {
    setHistorySelecting(false);
    setHistoryPicked(new Set());
    setConfirmDeletePicked(false);
  };
  const deletePickedHistory = async () => {
    setHistoryBusy(true);
    try {
      const result = await request<{ deleted: string[] }>("/history/delete", {
        method: "POST",
        body: JSON.stringify({ ids: [...historyPicked] }),
      });
      if (openSession && result.deleted.includes(openSession.entry.id)) setOpenSession(null);
      setHistory((current) => current?.filter((entry) => !result.deleted.includes(entry.id)) ?? current);
    } catch {
      void 0;
    } finally {
      leaveHistorySelect();
      setHistoryBusy(false);
      loadHistory();
    }
  };

  // Pages without a Save bar save their switches the moment they change. A
  // partial body is merged over the saved settings by the sidecar, so unsaved
  // edits on other pages are neither sent nor lost.
  const [settingError, setSettingError] = useState("");
  const saveSetting = (patch: Partial<SettingsData>) => {
    let before: Partial<SettingsData> = {};
    setSettingError("");
    setForm((current) => {
      if (!current) return current;
      before = Object.fromEntries(Object.keys(patch).map((key) => [key, current[key as keyof SettingsData]]));
      return { ...current, ...patch };
    });
    request("/config", { method: "PUT", body: JSON.stringify(patch) }).catch((error: Error) => {
      setForm((current) => (current ? { ...current, ...before } : current));
      setSettingError(`Could not save that change: ${error.message}`);
    });
  };

  const clearHistory = async () => {
    setConfirmClear(false);
    setHistoryBusy(true);
    try {
      await request("/history/clear", { method: "POST" });
      setOpenSession(null);
      setHistory([]);
    } catch {
      void 0;
    } finally {
      setHistoryBusy(false);
    }
  };

  useEffect(() => {
    Promise.all([
      request<ConfigResponse>("/config"),
      request<{ devices: Device[] }>("/audio/devices"),
    ])
      .then(([config, audio]) => {
        engineDrafts.current[config.settings.llm.mode] = { ...config.settings.llm };
        setForm(config.settings);
        setSavedEngineKey(engineKey(config.settings));
        setPresets(config.presets);
        setSttModels(config.stt_models);
        setTtsEngines(config.tts_engines);
        setEfforts(config.reasoning_efforts);
        setVisionModes(config.vision_modes);
        setDefaultPrompt(config.default_prompt);
        setDevices(audio.devices);
      })
      .catch((error) =>
        setNotice({
          where: "save",
          kind: "error",
          text: `Mellow sidecar is unavailable: ${error.message}`,
        }),
      );
    loadHistory();
    loadAgents();
  }, []);

  // Refetch history when the window regains focus.
  useEffect(() => {
    window.addEventListener("focus", loadHistory);
    return () => window.removeEventListener("focus", loadHistory);
  }, []);

  /** Download an on-device voice without switching to it. */
  const downloadEngine = async (engine: TtsEngine) => {
    if (!form) return;
    setEngineDownload({ engine, pct: 0, error: "" });
    try {
      await request("/models/download", {
        method: "POST",
        body: JSON.stringify({
          which: "tts",
          settings: { ...form, tts: { ...form.tts, mode: "local", local_engine: engine } },
        }),
      });
    } catch (error) {
      setEngineDownload({ engine, pct: 0, error: error instanceof Error ? error.message : String(error) });
    }
  };

  // Poll while a voice downloads; the sidecar's engine list is the truth when it stops.
  const downloading = engineDownload && !engineDownload.error ? engineDownload.engine : null;
  useEffect(() => {
    if (!downloading) return;
    const tick = setInterval(async () => {
      try {
        const { tts } = await request<{ tts: { state: string; done: number; total: number; error: string } }>(
          "/models/progress",
        );
        if (tts.state === "running" || tts.state === "idle") {
          const pct = tts.total > 0 ? Math.min(99, Math.round((tts.done / tts.total) * 100)) : 0;
          setEngineDownload((cur) => (cur ? { ...cur, pct } : cur));
          return;
        }
        const config = await request<ConfigResponse>("/config");
        setTtsEngines(config.tts_engines);
        if (config.tts_engines[downloading].downloaded) setEngineDownload(null);
        else if (tts.state === "failed") {
          setEngineDownload({ engine: downloading, pct: 0, error: tts.error || "The download failed partway." });
        } else void downloadEngine(downloading); // another voice's download finished first
      } catch {
        /* keep the last known */
      }
    }, 500);
    return () => clearInterval(tick);
  }, [downloading]);

  /** Patch one capability's fields. Every field in the form goes through here. */
  const patch = (name: Capability, fields: Partial<SettingsData[Capability]>) => {
    setForm((current) =>
      current ? { ...current, [name]: { ...current[name], ...fields } } : current,
    );
    setNotice(null);
  };

  /** Provider switch: set base URL and clear saved-key placeholder. */
  const chooseProvider = (name: Capability, provider: string) => {
    const preset = presets?.[name][provider];
    if (name === "tts") setVoices([]);
    patch(name, {
      provider,
      base_url: preset?.base_url ?? "",
      api_key: "",
      has_api_key: false,
      ...(preset?.model ? { model: preset.model } : {}),
    });
  };

  const run = async (action: Action, formOverride?: SettingsData) => {
    const current = formOverride ?? form;
    if (!current) return;
    setBusy(action);
    setNotice(null);
    const ok = (text: string) => setNotice({ where: action, kind: "ok", text });
    try {
      if (action === "save") {
        const result = await request<SaveResponse>("/config", {
          method: "PUT",
          body: JSON.stringify(current),
        });
        setForm(result.settings);
        engineDrafts.current[result.settings.llm.mode] = { ...result.settings.llm };
        setSavedEngineKey(engineKey(result.settings));
        // The pet window follows the saved coat, never the in-progress form.
        emit("coat", result.settings.coat).catch(() => undefined);
        emit("ai-enabled", result.settings.ai_enabled).catch(() => undefined);
        if (result.engine_changed) {
          setOpenSession(null);
          loadHistory();
          ok(result.settings.ai_enabled
            ? "Engine changed. Your next message starts a new session."
            : "Switched to Just the pet. AI is off.");
        } else {
          ok("Settings saved.");
        }
      } else if (action === "llm") {
        const result = await request<{ reply: string }>("/config/test", {
          method: "POST",
          body: JSON.stringify(current),
        });
        ok(`Connected successfully: ${result.reply}`);
      } else if (action === "connect") {
        // Probe first; only open sign-in console if needed.
        const result = await request<{
          ok: boolean;
          signed_in: boolean;
          model_ok: boolean;
          vision_ok: boolean;
          detail: string;
        }>(
          "/agents/login",
          {
            method: "POST",
            body: JSON.stringify({
              agent: current.llm.provider,
              model: current.llm.model,
              agent_speed: current.llm.agent_speed,
            }),
          },
        );
        if (result.signed_in && result.ok && result.model_ok && result.vision_ok) {
          // Already signed in: save agent and refresh models.
          const saved = await request<SaveResponse>("/config", {
            method: "PUT",
            body: JSON.stringify(current),
          });
          setForm(saved.settings);
          setSavedEngineKey(engineKey(saved.settings));
          if (saved.engine_changed) {
            setOpenSession(null);
            loadHistory();
          }
          // The probe just succeeded, so the cached list is current; refresh=true would restart every agent.
          loadAgents();
          ok(
            `${
              saved.engine_changed
                ? "Signed in and started a fresh session."
                : "Signed in and saved."
            } ${result.detail}`,
          );
        } else if (result.signed_in) {
          throw new Error(result.detail || "The selected model failed vision verification.");
        } else {
          ok(
            `${
              result.detail ? `${result.detail} — ` : ""
            }a sign-in window opened. Sign in there, close it, then press Connect again.`,
          );
        }
      } else if (action === "stt") {
        const result = await request<{
          transcript: string;
          peak: number;
          rms: number;
          model: string;
          backend: string;
          device: string;
        }>("/stt/test", { method: "POST", body: JSON.stringify(form) });
        // Include device name with the level meter.
        ok(
          result.transcript
            ? `Heard “${result.transcript}” on ${result.device} · peak ${result.peak.toFixed(3)}`
            : `No speech reached ${result.device} · peak ${result.peak.toFixed(3)}, RMS ${result.rms.toFixed(3)}`,
        );
      } else if (action === "voices") {
        const result = await request<{ voices: Voice[] }>("/tts/voices", {
          method: "POST",
          body: JSON.stringify(form),
        });
        setVoices(result.voices);
        // Default the dropdown to the first device.
        if (!current.tts.voice && result.voices.length) {
          patch("tts", { voice: result.voices[0].id });
        }
        ok(
          result.voices.length
            ? `Found ${result.voices.length} voices on your account.`
            : "That key works, but the account has no voices yet.",
        );
      } else {
        const result = await request<{ backend: string; voice: string; seconds: number }>(
          "/tts/test",
          { method: "POST", body: JSON.stringify(form) },
        );
        ok(`Spoke ${result.seconds}s with ${result.backend}`);
      }
    } catch (error) {
      setNotice({
        where: action,
        kind: "error",
        text: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setBusy(null);
    }
  };

  const requestEngineAction = (action: EngineSaveAction) => {
    if (form && savedEngineKey !== null && engineKey(form) !== savedEngineKey) {
      setPendingEngineAction(action);
      return;
    }
    void run(action);
  };

  const confirmEngineChange = () => {
    const action = pendingEngineAction;
    setPendingEngineAction(null);
    if (action) void run(action);
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    requestEngineAction("save");
  };

  if (!form || !presets) {
    return (
      <main className="settings-shell">
        <p className={`notice ${notice?.kind === "error" ? "notice--error" : ""}`}>
          {notice?.text ?? "Loading Mellow’s settings…"}
        </p>
      </main>
    );
  }

  /** Keep mode and provider aligned (LLM local preset only). */
  const chooseMode = (name: Capability, mode: Mode | "pet") => {
    // Pet-only is the master AI switch, not a transport.
    if (name === "llm" && mode === "pet") {
      setForm((current) =>
        current ? { ...current, ai_enabled: false } : current,
      );
      setNotice(null);
      return;
    }
    if (name === "llm") {
      setForm((current) => {
        if (!current || mode === "pet") return current;
        engineDrafts.current[current.llm.mode] = { ...current.llm };
        const remembered = engineDrafts.current[mode];
        if (remembered) {
          return { ...current, ai_enabled: true, llm: { ...remembered, mode } };
        }
        if (mode === "agent") {
          const first = agents.find((item) => item.installed) ?? agents[0];
          const provider =
            current.llm.agent_provider && agents.some((item) => item.id === current.llm.agent_provider)
              ? current.llm.agent_provider
              : first?.id ?? "claude";
          return {
            ...current,
            ai_enabled: true,
            llm: {
              ...current.llm,
              mode,
              provider,
              model: current.llm.agent_model ?? "",
            },
          };
        }
        const options = Object.entries(presets.llm).filter(
          ([, item]) => Boolean(item.local) === (mode === "local"),
        );
        const rememberedProvider = mode === "cloud" ? current.llm.api_provider : "";
        const byUrl = options.find(
          ([, item]) =>
            item.base_url && engineBaseUrl(item.base_url) === engineBaseUrl(current.llm.base_url),
        );
        const provider =
          options.some(([key]) => key === rememberedProvider)
            ? rememberedProvider!
            : byUrl?.[0] ?? (mode === "cloud" && current.llm.base_url ? "custom" : options[0]?.[0]);
        const preset = provider ? presets.llm[provider] : undefined;
        return {
          ...current,
          ai_enabled: true,
          llm: {
            ...current.llm,
            mode,
            provider: provider ?? current.llm.provider,
            base_url:
              mode === "cloud" && current.llm.api_base_url
                ? current.llm.api_base_url
                : provider === "custom"
                  ? current.llm.base_url
                  : preset?.base_url ?? current.llm.base_url,
            model:
              mode === "cloud" && current.llm.api_model
                ? current.llm.api_model
                : current.llm.model,
          },
        };
      });
      setNotice(null);
      return;
    }
    const wantLocal = mode === "local";
    if (Boolean(presets[name][form[name].provider]?.local) !== wantLocal) {
      const match = Object.entries(presets[name]).find(
        ([, item]) => Boolean(item.local) === wantLocal,
      );
      if (match) chooseProvider(name, match[0]);
    }
    // Remaining cases are real transport modes.
    patch(name, { mode: mode as Mode });
  };

  const testButton = (action: Action, idle: string, running: string) => (
    <button
      className="button button--secondary"
      type="button"
      disabled={busy !== null}
      onClick={() => void run(action)}
    >
      {busy === action ? running : idle}
    </button>
  );

  const sectionNotice = (where: Action): ReactNode =>
    notice && notice.where === where ? (
      <Notice kind={notice.kind}>{notice.text}</Notice>
    ) : null;

  const currentPage =
    SETTINGS_PAGES.find((page) => page.id === activePage) ?? SETTINGS_PAGES[1];
  const visiblePages = SETTINGS_PAGES.filter((page) =>
    `${page.label} ${page.description}`.toLowerCase().includes(navQuery.trim().toLowerCase()),
  );

  return (
    <main className="settings-shell">
      <aside className="settings-sidebar" aria-label="Settings navigation">
        <div className="settings-brand">
          <span className="settings-brand__pet" aria-hidden="true" />
          <span>
            <strong>Mellow</strong>
            <small>Settings</small>
          </span>
        </div>

        <label className="settings-search">
          <span className="sr-only">Search settings</span>
          <input
            type="search"
            value={navQuery}
            onChange={(event) => setNavQuery(event.target.value)}
            placeholder="Search settings"
          />
        </label>

        <nav className="settings-nav">
          <p className="settings-nav__label">Settings</p>
          {visiblePages.map((page) => (
            <button
              key={page.id}
              type="button"
              className="settings-nav__item"
              aria-current={activePage === page.id ? "page" : undefined}
              onClick={() => {
                setActivePage(page.id);
                if (page.id === "meetings") setMeetingsEntry(entry => ({ visit: entry.visit + 1, deep: false }));
              }}
            >
              <span className="settings-nav__title">
                {page.label}
                {page.id === "updates" && updates.availableVersion && (
                  <b className="settings-nav__badge">New</b>
                )}
              </span>
              <small>{page.description}</small>
            </button>
          ))}
          {visiblePages.length === 0 && (
            <p className="settings-nav__empty">No matching settings</p>
          )}
        </nav>

      </aside>

      <form className="settings-workspace" onSubmit={e => { if (SAVES_ITSELF.has(activePage)) e.preventDefault(); else void submit(e); }}>
        <header className="settings-topbar">
          <div>
            <h1>{currentPage.label}</h1>
            <p>{currentPage.description}</p>
          </div>
        </header>

        <div className="settings-content">
          {activePage === "customize" && (
            <section className="settings-page" aria-labelledby="customize-heading">
              <div className="page-heading">
                <h2 id="customize-heading">Make Mellow yours</h2>
                <p>Give Mellow a coat of your own. Start from a preset, tweak it until it feels right.</p>
              </div>
              <CoatEditor
                coat={form.coat}
                onChange={(coat) => {
                  setForm((current) => (current ? { ...current, coat } : current));
                  setNotice(null);
                }}
              />
            </section>
          )}

          {activePage === "engine" && (
            <section className="settings-page" aria-labelledby="engine-heading">
              <div className="page-heading">
                <h2 id="engine-heading">Choose how Mellow thinks</h2>
                <p>Pick one engine. Only the setup for that choice appears below.</p>
              </div>
              <div className="settings-group settings-group--modes">
                <ModeToggle
                  name="llm"
                  value={!form.ai_enabled ? "pet" : form.llm.mode}
                  entries={[
                    ["local", "On device", "Ollama on this machine"],
                    ["cloud", "Cloud", "Fastest answers · use an API key"],
                    ["agent", "Agent", "Use Claude Code, Codex, Cursor, OpenCode or Antigravity"],
                    ["pet", "Just the pet", "No model or microphone"],
                  ]}
                  onChange={(mode) => chooseMode("llm", mode as Mode | "pet")}
                />
              </div>
              <div className="settings-group">
                {!form.ai_enabled ? (
                  <div className="empty-state">
                    <h3>No engine selected</h3>
                    <p>Mellow stays as a desktop pet. No model runs and the microphone stays off.</p>
                  </div>
                ) : form.llm.mode === "cloud" ? (
                  <CloudFields
                    name="llm"
                    section={form.llm}
                    presets={presets.llm}
                    modelHint="Exact model ID from the provider"
                    onPatch={(fields) => patch("llm", fields)}
                    onProvider={(provider) => chooseProvider("llm", provider)}
                  />
                ) : form.llm.mode === "agent" ? (
                  agentsLoading && !agents.length ? (
                    <div className="agent-discovery" role="status">
                      <span className="update-spinner" aria-hidden="true" />
                      <span>Checking available agents and models…</span>
                    </div>
                  ) : agentsError && !agents.length ? (
                    <div className="agent-discovery">
                      <p className="field-note" role="status">Couldn’t check available agents. Try again.</p>
                      <button className="button button--secondary" type="button" onClick={() => loadAgents(true)}>Retry</button>
                    </div>
                  ) : <AgentFields
                    provider={form.llm.provider}
                    model={form.llm.model}
                    speed={form.llm.agent_speed}
                    agents={agents}
                    busy={busy}
                    onPatch={(fields) => patch("llm", fields)}
                    onConnect={() => requestEngineAction("connect")}
                    notice={sectionNotice("connect")}
                  />
                ) : (
                  <label>
                    Model name
                    <input
                      required
                      value={form.llm.model}
                      onChange={(event) => patch("llm", { model: event.target.value })}
                      placeholder="A model you have pulled in Ollama"
                      spellCheck={false}
                    />
                    <span className="field-note">Best for quick commands and simple questions. For screen help and drawing, use Cloud or Agent.</span>
                  </label>
                )}
                {form.ai_enabled && testButton("llm", "Test connection", "Testing...")}
                {form.ai_enabled && sectionNotice("llm")}
              </div>
            </section>
          )}

          {activePage === "stt" && (
            <section className="settings-page" aria-labelledby="stt-heading-new">
              <div className="page-heading">
                <h2 id="stt-heading-new">Speech to text</h2>
                <p>Choose where speech is transcribed and which microphone Mellow hears.</p>
              </div>
              <div className="settings-group settings-group--modes">
                <ModeToggle
                  name="stt"
                  value={form.stt.mode}
                  entries={[
                    ["local", "On device", "Private and available offline"],
                    ["cloud", "Cloud", "Use a hosted transcription model"],
                  ]}
                  onChange={(mode) => chooseMode("stt", mode as Mode)}
                />
              </div>
              <div className="settings-group">
                {form.stt.mode === "cloud" ? (
                  <>
                    <CloudFields
                      name="stt"
                      section={form.stt}
                      presets={presets.stt}
                      modelHint="e.g. whisper-large-v3-turbo"
                      onPatch={(fields) => patch("stt", fields)}
                      onProvider={(provider) => chooseProvider("stt", provider)}
                    />
                    <p className="field-note">
                      Cloud transcription sends each recording to the selected provider.
                    </p>
                  </>
                ) : (
                  <label>
                    Model
                    <select
                      value={form.stt.local_model}
                      onChange={(event) => patch("stt", { local_model: event.target.value })}
                    >
                      {Object.entries(sttModels).map(([value, label]) => (
                        <option key={value} value={value}>{label} - {value}</option>
                      ))}
                    </select>
                  </label>
                )}
                <label>
                  Microphone
                  <select
                    value={form.stt.input_device ?? ""}
                    onChange={(event) =>
                      patch("stt", { input_device: event.target.value || null })
                    }
                  >
                    <option value="">Automatic</option>
                    {devices.map((device) => (
                      <option key={device.name} value={device.name}>
                        {device.name}{device.default ? " - default" : ""}
                      </option>
                    ))}
                  </select>
                </label>
                {testButton("stt", "Test microphone", "Listening for 5 seconds...")}
                {sectionNotice("stt")}
              </div>
            </section>
          )}

          {activePage === "tts" && (
            <section className="settings-page" aria-labelledby="tts-heading-new">
              <div className="page-heading">
                <h2 id="tts-heading-new">Text to speech</h2>
                <p>Select Mellow's voice, where it runs, and how quickly it speaks.</p>
              </div>
              <div className="settings-group settings-group--modes">
                <ModeToggle
                  name="tts"
                  value={form.tts.mode}
                  entries={[
                    ["local", "On device", "Offline and instant"],
                    ["cloud", "Cloud", "Use a hosted voice"],
                  ]}
                  onChange={(mode) => chooseMode("tts", mode as Mode)}
                />
              </div>
              <div className="settings-group">
                {form.tts.mode === "cloud" ? (
                  <>
                    <CloudFields
                      name="tts"
                      section={form.tts}
                      presets={presets.tts}
                      modelHint={TTS_MODEL_HINTS[form.tts.provider] ?? "Exact model ID from the provider"}
                      onPatch={(fields) => patch("tts", fields)}
                      onProvider={(provider) => chooseProvider("tts", provider)}
                    />
                    {form.tts.provider === "elevenlabs" ? (
                      <>
                        <label>
                          Voice
                          {voices.length ? (
                            <select
                              value={form.tts.voice}
                              onChange={(event) => patch("tts", { voice: event.target.value })}
                            >
                              {form.tts.voice && !voices.some((item) => item.id === form.tts.voice) && (
                                <option value={form.tts.voice}>{form.tts.voice} - saved</option>
                              )}
                              {voices.map((item) => (
                                <option key={item.id} value={item.id}>{item.name}</option>
                              ))}
                            </select>
                          ) : (
                            <input
                              required
                              value={form.tts.voice}
                              onChange={(event) => patch("tts", { voice: event.target.value })}
                              placeholder="Voice ID, or load voices"
                              spellCheck={false}
                            />
                          )}
                        </label>
                        {testButton("voices", "Load voices", "Loading...")}
                        {sectionNotice("voices")}
                      </>
                    ) : (
                      <label>
                        Voice <span className="optional">optional</span>
                        <input
                          value={form.tts.voice}
                          onChange={(event) => patch("tts", { voice: event.target.value })}
                          placeholder="Leave blank if the model has one voice"
                          spellCheck={false}
                        />
                      </label>
                    )}
                    <p className="field-note">
                      Hosted voices are fetched one sentence at a time and may start later.
                    </p>
                  </>
                ) : (
                  <>
                    <EnginePicker
                      engines={ttsEngines}
                      value={form.tts.local_engine}
                      download={engineDownload}
                      onPick={(id) => patch("tts", { local_engine: id })}
                      onDownload={(id) => void downloadEngine(id)}
                    />
                    {engineDownload?.error && <Notice kind="error">{engineDownload.error}</Notice>}
                    {ttsEngines[form.tts.local_engine] && (
                      <label>
                        Voice
                        <select
                          value={form.tts[ttsEngines[form.tts.local_engine]!.voice_key]}
                          onChange={(event) =>
                            patch("tts", { [ttsEngines[form.tts.local_engine]!.voice_key]: event.target.value })
                          }
                        >
                          {Object.entries(ttsEngines[form.tts.local_engine]!.voices).map(([value, label]) => (
                            <option key={value} value={value}>{label}</option>
                          ))}
                        </select>
                      </label>
                    )}
                  </>
                )}
                <label>
                  Speed <span className="field-value">{form.tts.speech_speed.toFixed(2)}x</span>
                  <input
                    type="range"
                    min={0.5}
                    max={2}
                    step={0.05}
                    value={form.tts.speech_speed}
                    onChange={(event) =>
                      patch("tts", { speech_speed: Number(event.target.value) })
                    }
                  />
                </label>
                <label className="checkbox">
                  <input
                    type="checkbox"
                    checked={form.tts.speak}
                    onChange={(event) => patch("tts", { speak: event.target.checked })}
                  />
                  Speak answers out loud
                </label>
                {testButton("tts", "Test voice", "Speaking...")}
                {sectionNotice("tts")}
              </div>
            </section>
          )}

          {activePage === "personalization" && (
            <Personalization
              prompt={form.system_prompt}
              onPrompt={(value) => setForm((current) => (current ? { ...current, system_prompt: value } : current))}
              defaultPrompt={defaultPrompt}
              profile={form.profile ?? { nickname: "", occupation: "", about: "" }}
              onProfile={(value) => setForm((current) => (current ? { ...current, profile: value } : current))}
            />
          )}
          {activePage === "meetings" && <Meetings key={meetingsEntry.visit} openLast={meetingsEntry.deep} />}
          {activePage === "sessions" && (
            <section className="settings-page settings-page--sessions" aria-labelledby="sessions-heading">
              <div className="page-heading page-heading--with-action">
                <div>
                  <h2 id="sessions-heading">Saved sessions</h2>
                  <p>Open any conversation to read the full chat.</p>
                </div>
                <label className="checkbox checkbox--compact">
                  <input
                    type="checkbox"
                    checked={form.remember_conversations}
                    onChange={(event) => saveSetting({ remember_conversations: event.target.checked })}
                  />
                  Remember sessions
                </label>
              </div>
              {settingError && <p className="notice notice--error" role="alert">{settingError}</p>}
              {!form.remember_conversations ? (
                <div className="empty-state">
                  <h3>Session history is off</h3>
                  <p>Turn on Remember sessions to keep conversations on this computer.</p>
                </div>
              ) : (
                <div className="sessions-panel">
                  <div className="history-bar">
                    <span>
                      {historySelecting ? `${historyPicked.size} selected` : `${history?.length ?? 0} saved`}
                    </span>
                    {historySelecting ? (
                      <div>
                        <button
                          className="button button--quiet"
                          type="button"
                          disabled={historyBusy || !history?.length}
                          onClick={() =>
                            setHistoryPicked((picked) =>
                              picked.size === (history?.length ?? 0)
                                ? new Set()
                                : new Set(history?.map((entry) => entry.id)),
                            )
                          }
                        >
                          {historyPicked.size === (history?.length ?? 0) ? "Select none" : "Select all"}
                        </button>
                        <button
                          className="button button--quiet button--danger"
                          type="button"
                          disabled={historyBusy || !historyPicked.size}
                          onClick={() => setConfirmDeletePicked(true)}
                        >
                          Delete
                        </button>
                        <button className="button button--quiet" type="button" disabled={historyBusy} onClick={leaveHistorySelect}>
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <div>
                        <button
                          className="button button--quiet"
                          type="button"
                          disabled={historyBusy || !history?.length}
                          onClick={() => {
                            setOpenSession(null);
                            setHistorySelecting(true);
                          }}
                        >
                          Select
                        </button>
                        <button className="button button--quiet" type="button" disabled={historyBusy} onClick={loadHistory}>
                          Refresh
                        </button>
                        <button
                          className="button button--quiet button--danger"
                          type="button"
                          disabled={historyBusy || !history?.length}
                          onClick={() => setConfirmClear(true)}
                        >
                          Clear all
                        </button>
                      </div>
                    )}
                  </div>
                  {confirmDeletePicked && (
                    <Confirm
                      busy={historyBusy}
                      heading={`Delete ${historyPicked.size} conversation${historyPicked.size === 1 ? "" : "s"}?`}
                      body={`${historyPicked.size === 1 ? "It goes" : "They go"} for good, screenshots included. This cannot be undone. Mellow's saved memories stay; manage them in Personalization.`}
                      confirmLabel="Delete permanently"
                      onCancel={() => setConfirmDeletePicked(false)}
                      onConfirm={() => void deletePickedHistory()}
                    />
                  )}
                  {confirmClear && (
                    <Confirm
                      busy={historyBusy}
                      heading="Delete every saved conversation?"
                      body={`${history?.length === 1 ? "This conversation goes" : `All ${history?.length ?? 0} conversations go`} for good. This cannot be undone. Mellow's saved memories stay; manage them in Personalization.`}
                      confirmLabel="Delete permanently"
                      onCancel={() => setConfirmClear(false)}
                      onConfirm={() => void clearHistory()}
                    />
                  )}
                  {history === null ? (
                    <div className="empty-state"><p>Loading sessions...</p></div>
                  ) : history.length === 0 ? (
                    <div className="empty-state">
                      <h3>No saved sessions yet</h3>
                      <p>Your conversations will appear here after you talk to Mellow.</p>
                    </div>
                  ) : (
                    <ul className="history-list">
                      {history.map((entry) => (
                        <li key={entry.id}>
                          {historySelecting ? (
                            // A <label> so the whole row toggles its checkbox, as in Meetings.
                            <label className="history-item history-item--select">
                              <input
                                type="checkbox"
                                checked={historyPicked.has(entry.id)}
                                onChange={(event) =>
                                  setHistoryPicked((picked) => {
                                    const next = new Set(picked);
                                    if (event.target.checked) next.add(entry.id);
                                    else next.delete(entry.id);
                                    return next;
                                  })
                                }
                              />
                              <span className="history-copy">
                                <strong>{entry.title || "Untitled conversation"}</strong>
                                <small>{span(entry.started_at, entry.ended_at)}</small>
                              </span>
                              <span className="history-count">
                                {entry.turns} exchange{entry.turns === 1 ? "" : "s"}
                              </span>
                            </label>
                          ) : (
                          <button
                            className="history-item"
                            type="button"
                            aria-expanded={openSession?.entry.id === entry.id}
                            onClick={() => openTranscript(entry)}
                          >
                            <span className="history-copy">
                              <strong>{entry.title || "Untitled conversation"}</strong>
                              <small>{span(entry.started_at, entry.ended_at)}</small>
                            </span>
                            <span className="history-count">
                              {entry.turns} exchange{entry.turns === 1 ? "" : "s"}
                            </span>
                          </button>
                          )}
                          {!historySelecting && openSession?.entry.id === entry.id && (
                            <div className="transcript">
                              {transcriptLines(openSession.events).map((line) =>
                                "chat" in line ? (
                                  <p key={line.chat.seq} className={`line line--${line.chat.type}`}>
                                    <span className="line-who">
                                      {line.chat.type === "user_said" ? "You" : "Mellow"}
                                      {line.chat.aborted ? " (cut off)" : ""}
                                    </span>
                                    {line.chat.text}
                                  </p>
                                ) : (
                                  <p key={line.seq} className="line line--note">
                                    {line.notes.join(" · ")}
                                  </p>
                                )
                              )}
                            </div>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </section>
          )}

          {activePage === "abilities" && (
            <section className="settings-page" aria-labelledby="abilities-heading">
              <div className="page-heading">
                <h2 id="abilities-heading">What Mellow can do</h2>
                <p>Turn each one on or off. Changes save right away.</p>
              </div>
              {!form.ai_enabled && (
                <div className="empty-state">
                  <h3>These need an engine</h3>
                  <p>Choose how Mellow thinks first, then come back and turn them on.</p>
                </div>
              )}
              {settingError && <p className="notice notice--error" role="alert">{settingError}</p>}

              <div className="settings-group">
                <h3 className="feature-title">Screen guidance</h3>
                <label className="switch">
                  <span className="switch__text">
                    <b>Screen drawings · Experimental</b>
                    <small>Mellow can draw when you ask about a diagram or chart on screen. Simple questions still use pointing.</small>
                  </span>
                  <input type="checkbox" role="switch" disabled={!form.ai_enabled}
                    checked={form.drawing_enabled ?? false}
                    onChange={(event) => saveSetting({ drawing_enabled: event.target.checked })} />
                  <i className="switch__track" aria-hidden="true" />
                </label>
                <details className="feature-more">
                  <summary>How it works</summary>
                  <div className="feature-more__body">
                    <p>The bone traces temporary marks as Mellow explains, with short captions beside it.</p>
                    <h4>Try asking</h4>
                    <p>&ldquo;Circle the save button.&rdquo;</p>
                    <p>&ldquo;Explain this chart.&rdquo;</p>
                    <p>&ldquo;Draw along the triangle&rsquo;s edges and explain them.&rdquo;</p>
                    <p className="field-note">Keep the app still while Mellow explains. Click, scroll, type or switch apps to clear the marks. They do not block your mouse or keyboard.</p>
                    <h4>Your engine and screen</h4>
                    <p>Your selected engine must support images. Each drawing request sends a screen image and makes one planning call, with at most one closer-look call if needed. Ordinary answers use no drawing calls.</p>
                    <p className="field-note">If Mellow cannot place a drawing reliably, it stops. Model placement accuracy varies; this feature does not click or operate apps.</p>
                  </div>
                </details>
              </div>

              <div className="settings-group">
                <h3 className="feature-title">Using your computer</h3>
                <label className="switch">
                  <span className="switch__text">
                    <b>Use my computer for me · Experimental</b>
                    <small>Say &ldquo;click File and then Save as&rdquo; or &ldquo;close this tab&rdquo; and Mellow clicks, types and scrolls for you, one step at a time. It asks first before sending, deleting or paying.</small>
                  </span>
                  <input type="checkbox" role="switch" disabled={!form.ai_enabled}
                    checked={form.click_enabled ?? false}
                    onChange={(event) => saveSetting({ click_enabled: event.target.checked })} />
                  <i className="switch__track" aria-hidden="true" />
                </label>
                <details className="feature-more">
                  <summary>How it works</summary>
                  <div className="feature-more__body">
                    <p>Mellow looks at the window in front, does one thing, then looks again, for up to 25 steps. For a click the bone flies to the control and your mouse pointer jumps there and straight back. Each look sends a screen image to your selected engine.</p>
                    <h4>Try asking</h4>
                    <p>&ldquo;Click File and then Save as.&rdquo;</p>
                    <p>&ldquo;Click the message box and write that I will be ten minutes late.&rdquo;</p>
                    <p>&ldquo;Open a new tab and search for train times.&rdquo;</p>
                    <p className="field-note">Needs a capable model that can read images. Claude Code and Codex work well; with an API key, small &ldquo;lite&rdquo; or &ldquo;mini&rdquo; models tend to skip steps or wander.</p>
                    <p className="field-note">Mellow presses only Enter, Escape and a few shortcuts (save, new tab, close tab, select all, copy, paste, undo). It will not act on apps that run as administrator. Talk over Mellow to stop it at any step.</p>
                  </div>
                </details>
              </div>

              <div className="settings-group">
                <h3 className="feature-title">Web research</h3>
                <label className="switch">
                  <span className="switch__text">
                    <b>Search the web</b>
                    <small>Quick facts like weather, prices and scores are answered out loud. Ask Mellow to research or look into something, or about the news, and a coloured bone parks in the top-right corner until the report is ready.</small>
                  </span>
                  <input type="checkbox" role="switch" disabled={!form.ai_enabled}
                    checked={form.research_enabled ?? true}
                    onChange={(event) => saveSetting({ research_enabled: event.target.checked })} />
                  <i className="switch__track" aria-hidden="true" />
                </label>
                <details className="feature-more">
                  <summary>How it works</summary>
                  <div className="feature-more__body">
                    <p>Mellow searches the web for free and your engine writes the answer. No extra key needed.</p>
                    <h4>Try asking</h4>
                    <p>&ldquo;Research the best budget mechanical keyboards.&rdquo;</p>
                    <p>&ldquo;What&rsquo;s the latest news on the Mars mission?&rdquo;</p>
                    <p>&ldquo;Who won the game last night?&rdquo;</p>
                    <p className="field-note">Keep talking while a report is on its way. Click the bone to read it and its sources, and ask a follow-up: Mellow remembers what it found.</p>
                    <h4>What it sends</h4>
                    <p>Your question goes to free public search engines such as DuckDuckGo. The results go to the engine you chose, which writes the answer. Nothing on your screen is sent.</p>
                    <p className="field-note">Free search can be busy now and then. If it is, Mellow says so and the bone offers Try again.</p>
                  </div>
                </details>
              </div>

              <div className="settings-group">
                <h3 className="feature-title">Screen-aware writing</h3>
                <label className="switch">
                  <span className="switch__text">
                    <b>Speak into any text field</b>
                    <small>
                      Put your cursor in a text box, hold the shortcut, and Mellow writes
                      in the field.
                    </small>
                  </span>
                  <input
                    type="checkbox"
                    role="switch"
                    disabled={!form.ai_enabled}
                    checked={form.writing_enabled ?? false}
                    onChange={(event) => saveSetting({ writing_enabled: event.target.checked })}
                  />
                  <i className="switch__track" aria-hidden="true" />
                </label>
                <details className="feature-more">
                  <summary>How it works</summary>
                  <div className="feature-more__body">
                    <ol className="steps">
                      <li>
                        <b>Click into the field you want to write in</b>
                        <span>A chat box, a document, an email, even a terminal prompt.</span>
                      </li>
                      <li>
                        <b>Hold Ctrl + Shift + Space and say what you want</b>
                        <span>
                          Dictate it word for word, or ask for a draft like &ldquo;reply saying
                          I&rsquo;ll be twenty minutes late&rdquo;.
                        </span>
                      </li>
                      <li>
                        <b>Let go, and it appears</b>
                        <span>
                          Mellow types it into that same field. Ask again to revise the draft while
                          you have not touched it.
                        </span>
                      </li>
                    </ol>
                    <h4>What it will never do</h4>
                    <ul className="limits">
                      <li>
                        <b>Press Enter.</b> Nothing sends and nothing runs until you do it yourself.
                      </li>
                      <li>
                        <b>Move your cursor or click anything.</b> It only writes into the field you
                        already picked.
                      </li>
                      <li>
                        <b>Guess.</b> If it cannot confirm the text landed, you get a draft to copy
                        instead of a silent mess.
                      </li>
                    </ul>
                    <p className="field-note">
                      Drafting from what is on screen sends that field&rsquo;s context to the provider
                      you chose under Engine. Terminal and editor prompts get a single line.
                    </p>
                  </div>
                </details>
              </div>
            </section>
          )}

          {activePage === "advanced" && (
            <section className="settings-page" aria-labelledby="advanced-heading">
              <div className="page-heading">
                <h2 id="advanced-heading">Advanced model controls</h2>
                <p>These defaults work well for most people. Change them only when needed.</p>
              </div>
              {!form.ai_enabled ? (
                <div className="empty-state">
                  <h3>Advanced controls are unavailable</h3>
                  <p>Choose an engine first, then return here to tune its behavior.</p>
                </div>
              ) : (
                <>
                  {form.llm.mode !== "agent" && (
                    <div className="settings-group settings-grid">
                      <label>
                        Reasoning effort
                        <select value={form.llm.reasoning_effort} onChange={(event) => patch("llm", { reasoning_effort: event.target.value })}>
                          {efforts.map((value) => (
                            <option key={value} value={value}>{EFFORT_LABELS[value] ?? value}</option>
                          ))}
                        </select>
                        <span className="field-note">Lower values answer sooner.</span>
                      </label>
                      <label>
                        Reply limit
                        <input
                          type="number"
                          min={1}
                          max={8192}
                          value={form.llm.max_tokens}
                          onChange={(event) => patch("llm", { max_tokens: Number(event.target.value) })}
                        />
                        <span className="field-note">Maximum tokens in one response.</span>
                      </label>
                      <label>
                        Temperature
                        <input
                          type="number"
                          min={0}
                          max={2}
                          step={0.1}
                          value={form.llm.temperature}
                          onChange={(event) => patch("llm", { temperature: Number(event.target.value) })}
                        />
                        <span className="field-note">Higher values make answers less predictable.</span>
                      </label>
                    </div>
                  )}
                  <div className="settings-group">
                    <label>
                      Vision
                      <select value={form.llm.vision} onChange={(event) => patch("llm", { vision: event.target.value })}>
                        {visionModes.map((value) => (
                          <option key={value} value={value}>{VISION_LABELS[value] ?? value}</option>
                        ))}
                      </select>
                    </label>
                    <p className="field-note">
                      Controls whether Mellow can inspect screenshots when you ask about the screen.
                    </p>
                  </div>
                </>
              )}
            </section>
          )}
          {activePage === "updates" && <Updates updates={updates} />}
        </div>

        {/* Meetings saves as you go; an inert Save changes bar only takes reading space. */}
        {!SAVES_ITSELF.has(activePage) && (
          <footer className="settings-savebar">
            <div>
              {sectionNotice("save")}
            </div>
            <button className="button button--primary" type="submit" disabled={busy !== null}>
              {busy === "save" ? "Saving..." : "Save changes"}
            </button>
          </footer>
        )}
      </form>
      {pendingEngineAction && (
        <div
          className="engine-change-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setPendingEngineAction(null);
          }}
        >
          <section
            className="engine-change-dialog"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="engine-change-title"
            aria-describedby="engine-change-description"
          >
            <p className="engine-change-dialog__eyebrow">{form.ai_enabled ? "New conversation" : "Just the pet"}</p>
            <h2 id="engine-change-title">{form.ai_enabled ? "Change Mellow's engine?" : "Switch to Just the pet?"}</h2>
            <p id="engine-change-description">
              {form.ai_enabled
                ? "This will end the current session. It will stay saved, and your next message will begin a new session with the selected engine."
                : "This will end the current session and turn off AI features, the microphone and the bone pointer. Your saved conversations will stay available, and Mellow will remain on your desktop."}
            </p>
            <div className="engine-change-dialog__actions">
              <button
                className="button button--secondary"
                type="button"
                onClick={() => setPendingEngineAction(null)}
                autoFocus
              >
                Cancel
              </button>
              <button
                className="button button--primary"
                type="button"
                onClick={confirmEngineChange}
              >
                {form.ai_enabled ? "Change engine & start new session" : "Switch to Just the pet"}
              </button>
            </div>
          </section>
        </div>
      )}
    </main>
  );

}

/** On-device voice model: a bar that opens a list; a missing model downloads from its own icon. */
function EnginePicker(props: {
  engines: Partial<Record<TtsEngine, TtsEngineInfo>>;
  value: TtsEngine;
  download: { engine: TtsEngine; pct: number; error: string } | null;
  onPick: (engine: TtsEngine) => void;
  onDownload: (engine: TtsEngine) => void;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const bar = useRef<HTMLButtonElement>(null);
  const busy = props.download !== null && !props.download.error;
  const current = props.engines[props.value];

  useEffect(() => {
    if (!open) return;
    const away = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      bar.current?.focus();
    };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  return (
    <div className="engine-picker" ref={root}>
      <span className="engine-picker__label" id="engine-picker-label">Voice model</span>
      <button
        ref={bar}
        className="engine-picker__bar"
        type="button"
        aria-expanded={open}
        aria-controls="engine-picker-list"
        aria-labelledby="engine-picker-label engine-picker-current"
        onClick={() => setOpen((v) => !v)}
      >
        <span className="engine-picker__name" id="engine-picker-current">{current?.label ?? props.value}</span>
        <span className="engine-picker__hint">{ENGINE_HINTS[props.value]}</span>
        <svg className="engine-picker__chevron" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M4 6l4 4 4-4" />
        </svg>
      </button>
      <ul className="engine-picker__list" id="engine-picker-list" data-open={open} inert={!open}>
        {(Object.entries(props.engines) as [TtsEngine, TtsEngineInfo][]).map(([id, info]) => {
          const mine = props.download?.engine === id ? props.download : null;
          const state = info.downloaded ? "ready" : mine && !mine.error ? "loading" : "missing";
          return (
            <li className="engine-picker__row" key={id} data-current={id === props.value}>
              <button
                className="engine-picker__pick"
                type="button"
                disabled={!info.downloaded}
                aria-current={id === props.value}
                onClick={() => {
                  props.onPick(id);
                  setOpen(false);
                  bar.current?.focus();
                }}
              >
                <span className="engine-picker__name">{info.label}</span>
                <span className="engine-picker__hint">{ENGINE_HINTS[id]}</span>
              </button>
              <span className="engine-picker__state" key={state} data-state={state}>
                {state === "ready" ? (
                  <svg viewBox="0 0 16 16" role="img" aria-label={`${info.label} is downloaded`}>
                    <path d="M3.5 8.5l3 3 6-7" />
                  </svg>
                ) : state === "loading" ? (
                  <svg
                    className="engine-picker__spinner"
                    viewBox="0 0 16 16"
                    role="img"
                    aria-label={`Downloading ${info.label}, ${mine!.pct}%`}
                  >
                    <title>{`${mine!.pct}%`}</title>
                    <circle cx="8" cy="8" r="6" />
                  </svg>
                ) : (
                  <button
                    className="engine-picker__download"
                    type="button"
                    disabled={busy}
                    aria-label={`Download ${info.label}, ${info.size_mb}MB`}
                    title={`Download, ${info.size_mb}MB`}
                    onClick={() => props.onDownload(id)}
                  >
                    <svg viewBox="0 0 16 16" aria-hidden="true">
                      <path d="M8 2.5v8M4.5 7.5L8 11l3.5-3.5M3 13.5h10" />
                    </svg>
                  </button>
                )}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
