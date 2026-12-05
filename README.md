<p align="center">
  <img src="src-tauri/icons/mellow-icon-source.png" width="180" alt="Mellow, a small pixel-art dog" />
</p>

<h1 align="center">Mellow</h1>

<p align="center">
  <strong>A small pixel-art dog who lives on your Windows desktop.</strong><br />
  Talk naturally, ask for help, stay focused, or keep him around just for company.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/platform-Windows-5b3328?style=flat-square" alt="Windows" />
  <img src="https://img.shields.io/badge/version-1.6.0-cb7a42?style=flat-square" alt="Version 1.6.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-f18773?style=flat-square" alt="AGPL 3.0 license" /></a>
</p>

Mellow is an open-source desktop companion with a real personality and a useful set of hands-free tools. He listens and answers out loud, understands what is on your screen, points and draws to show you things, types for you, can click around for you, takes meeting notes, and reacts with expressive pixel-art animations.

You choose how much intelligence Mellow has and where it runs: local models, an online AI provider, a coding-agent subscription you already have, or no AI at all, just the pet.

https://github.com/user-attachments/assets/a10144e7-777c-487c-8da3-c4718859b4df


## Install

1. Open the [Releases](https://github.com/Tarun-032/Mellow/releases) page.
2. Download `Mellow-Setup-1.6.0-x64.exe` from the latest release.
3. Run the installer and follow the first-run setup.
4. For each part (thinking, hearing, speaking), choose a local, online, agent or pet-only option.

**Updating:** Mellow updates himself from **Settings → Updates**. If you install a new version by hand instead, quit Mellow from the tray first. When the installer asks, **Uninstall before installing** is the cleanest choice; leave **Also delete Mellow data** unticked to keep your settings, downloaded models and saved meetings.

Mellow runs on 64-bit Windows 10 and 11. Voice input and meeting capture need microphone access. For the best motion, turn on **Animation effects** under **Windows Settings → Accessibility → Visual effects**. The installer is not code-signed yet, so Windows SmartScreen may ask you to confirm it.

## What Mellow can do

- **Talk naturally.** Hold `Ctrl` + `Shift` + `Space`, speak, and hear Mellow answer out loud. Or type to him instead.
- **Explain your screen.** Ask "what is this?" and he looks at the window in front, only when you ask.
- **Point and draw.** His bone pointer moves to the control you asked about, and he can circle and highlight things while he explains.
- **Use your computer (experimental).** Ask him to click, type or scroll and he does it step by step.
- **Do simple things instantly.** Tabs, windows, volume, media and screenshots happen straight away.
- **Write for you.** Type exactly what you said, turn it into a list, or have him write a message for you.
- **Look things up.** Quick facts and deeper research from the web, with sources.
- **Help around the desktop.** Open apps, folders and websites, play media, or adjust one app's volume.
- **Keep you on track.** Reminders and Pomodoro focus sessions, right from the pet.
- **Take meeting notes.** Transcribe your mic and the meeting audio, tell remote speakers apart, and generate structured notes.
- **Feel alive.** Pet, drag, wake and watch him idle, listen, think, talk, sleep, peek and stretch.
- **Look how you like.** Recolour his coat so he stands out on your wallpaper.
- **Work without AI.** Pet-only mode keeps the companion, reminders and focus tools without downloading models or contacting an AI service.

## Mellow in action

<table>
  <tr>
    <th width="33.33%">Cursor tracking</th>
    <th width="33.33%">Petting</th>
    <th width="33.33%">Hunt mode</th>
  </tr>
  <tr>
    <td><img src="media/features/cursor-tracking.gif" width="100%" alt="Mellow following the cursor with his eyes" /></td>
    <td><img src="media/features/petting.gif" width="100%" alt="Mellow reacting happily while being petted" /></td>
    <td><img src="media/features/hunt.gif" width="100%" alt="Mellow chasing the cursor in hunt mode" /></td>
  </tr>
  <tr>
    <td align="center"><sub>His eyes follow your cursor around the desktop.</sub></td>
    <td align="center"><sub>Give him a pet and watch the hearts appear.</sub></td>
    <td align="center"><sub>Move quickly and Mellow gives chase.</sub></td>
  </tr>
  <tr>
    <th>Shake reaction</th>
    <th>Pomodoro timer</th>
    <th>Reminders</th>
  </tr>
  <tr>
    <td><img src="media/features/angry.gif" width="100%" alt="Mellow reacting angrily after being shaken" /></td>
    <td><img src="media/features/pomodoro.gif" width="100%" alt="Mellow running a Pomodoro focus timer" /></td>
    <td><img src="media/features/reminder.gif" width="100%" alt="Mellow displaying a drink water reminder" /></td>
  </tr>
  <tr>
    <td align="center"><sub>Shake him around and he lets you know.</sub></td>
    <td align="center"><sub>Stay focused with work and break sessions.</sub></td>
    <td align="center"><sub>Set reminders and Mellow gets your attention.</sub></td>
  </tr>
  <tr>
    <th>Peek mode</th>
    <th>Meeting notes</th>
    <th>Stretch &amp; yawn</th>
  </tr>
  <tr>
    <td><img src="media/features/peek.gif" width="100%" alt="Mellow hiding at the edge of the screen and peeking back in" /></td>
    <td><img src="media/features/note-taking.gif" width="100%" alt="Mellow wearing glasses and writing in a notebook while transcribing a meeting" /></td>
    <td><img src="media/features/stretch-yawn.gif" width="100%" alt="Mellow stretching and letting out a sleepy yawn" /></td>
  </tr>
  <tr>
    <td align="center"><sub>Need some space? Mellow tucks himself against the screen edge.</sub></td>
    <td align="center"><sub>Stay in the conversation while Mellow takes notes.</sub></td>
    <td align="center"><sub>A little stretch and a big yawn between tasks.</sub></td>
  </tr>
</table>

## Talk to Mellow

Hold `Ctrl` + `Shift` + `Space`, say what you want, and let go. Mellow answers out loud in the voice you chose. When something takes a moment, he says a short line such as "Let me look." so you know he heard you.

Can't or don't want to speak? Right-click Mellow and turn on **Type to Mellow**. Click him to open a box in his speech bubble, type your request and press Enter. The mic button in the box fills it from your voice so you can edit before sending.

Right-click him for the rest: **Reminders…**, **Pomodoro…** and **Transcribe meeting…**.

## Point and draw on your screen

Sometimes "look in the top-right corner" is not enough. Ask Mellow where something is, and his **bone pointer** moves across your screen to the control, with a short explanation beside it.

- "Where is the settings button?"
- "Show me the export option on this page."
- "Where do I click to change this setting?"

Pointing is a visual guide, not a click: you stay in control of what happens next. The bone stays until he finishes speaking, then goes back to following your cursor.

### Screen drawings (experimental)

Mellow can also draw while he explains: highlight, circle or outline what he is talking about, with a short caption.

- "Explain this chart."
- "Circle the save button."
- "Draw along the triangle's edges and explain them."

Turn on **Screen drawings** in **Settings → Abilities → Screen guidance**. It is off by default. Keep the app still while he explains; clicking, scrolling, typing or switching apps clears the marks, and they never block your mouse or keyboard. When something keeps changing on its own, such as a terminal that is still printing, he highlights the whole area once instead of chasing each line. Say "only point" if you just want the bone.

### Good to know

Pointing and drawing need an AI model that can see images. Screenshots are taken only when your request needs one, never continuously, and an online model receives that screenshot. Keep the window you're asking about visible. Small icons, unusual layouts or a page that changes after capture can affect accuracy. Each drawing makes one planning request, plus at most one closer look.

## Use my computer

Mellow can do things on screen for you, not just show you where they are.

- "Click File and then Save as."
- "Close this tab and open a new one."
- "Fill in this form."

He looks at the window in front, does one thing, then looks again, for up to 25 steps. For each click the bone flies to the control first. Talk over him to stop at any step.

He is careful by design:

- Before **sending, deleting, paying, signing out or running a terminal command**, he asks for a spoken yes, unless your request already said to do that.
- He presses Enter only when you ask (send, search, submit) or when typing into a search or address box.
- He won't click administrator windows, his own window, or a control that is disabled or covered.

Turn on **Use my computer for me** in **Settings → Abilities → Using your computer**. It is off by default and experimental. It needs an online or agent engine that can see images, and each look sends a screenshot to it. If it is off and you ask for something it covers, Mellow tells you where to turn it on.

It can't yet right-click, drag, replace text already in a box, type into password fields, or run on local models. Requests are recognised by their wording, so if one is refused, try rephrasing with "click", "type" or "then".

### Instant commands

Simple orders happen straight away, without waiting for an AI:

- **Tabs:** "open a new tab", "close this tab", "next tab"
- **Windows:** "move it to the left", "minimize this", "make it full screen", "maximize the terminal"
- **Sound and media:** "volume up a bit", "mute", "pause the music", "next song"
- **Other:** "take a screenshot", and chains like "open Notepad and type hello"

Window and tab commands need **Use my computer** on. Sound, media and screenshots always work.

## Write with your voice

Click into any text box, hold `Ctrl` + `Shift` + `Space`, say what you want, and let go. It works in documents, email, chat apps and terminal prompts.

- **Dictate it.** "Type see you at five" puts in exactly what you said, at once and without a word from Mellow, however long it is.
- **Shape it.** "Type milk, eggs and bread as a list" turns your words into bullets; "type the steps: …" makes a numbered list. Your words stay your own.
- **Or describe it.** "Write a reply saying I'll be twenty minutes late" and Mellow writes it with your chosen AI.
- **Fix it.** Ask again before you touch the text ("make it shorter") and he revises what he wrote instead of starting over.

Mellow only types when you ask with words like "type", "write" or "draft"; anything else is answered as a question. Writing **never presses Enter**, so nothing sends until you do. He writes only into the field you chose, and if he can't confirm the text landed he gives you a draft to copy instead. Password and read-only fields are refused.

Turn it on in **Settings → Abilities → Screen-aware writing**. It is off by default.

## Search the web

Mellow decides on his own when a question needs the internet. Quick facts like weather, prices, scores and news are answered out loud. Ask him to **research** or **look into** something and a coloured bone parks in the corner while you keep working; click it when it's ready to see what he found, with sources.

It is on by default; turn it off in **Settings → Abilities → Web research**. With Gemini, OpenAI, Anthropic or OpenRouter, Mellow uses that provider's own search, which your provider may charge for. Otherwise he uses free public search such as DuckDuckGo. Nothing on your screen is sent for a search.

## Meetings, transcripts and notes

Let Mellow handle the transcript while you focus on the conversation.

### Start a meeting

1. Set up **Speech to text** in Settings with a local model or an online provider.
2. Right-click Mellow and choose **Transcribe meeting…**. Add a title if you like, pick your microphone, and pick the output device playing the meeting audio.
3. Use **Check audio levels (2s)** while speaking and playing meeting audio, then click **Start transcription**.
4. Mellow puts on his glasses and starts writing. Use the bar above him to pause or resume; its **×** ends the meeting and saves the transcript. **Stop & save** in the meeting controls does the same.
5. When processing finishes, click **View notes**, or find the meeting any time in **Settings → Meetings**.

**You** is your microphone; **Other participant** is the audio from the selected output. During long stretches of speech the live text can lag a few seconds while Mellow waits for a natural pause; no words are dropped. Echo cancellation reduces speaker sound leaking into your mic, but headphones help. Only record with everyone's permission.

### Tell remote speakers apart (experimental)

Mellow can split the remote voices into **Speaker 1**, **Speaker 2** and so on, instead of one **Other participant**.

Turn on **Label remote speakers (experimental)** under **Speaker recognition** in **Settings → Meetings**. The first time, Mellow downloads two small speaker models (about 35 MB). The switch can only be changed between meetings.

- Only remote audio is split. Your microphone stays **You**.
- Labels appear while recording and are revised when you stop, so one can change at the end.
- Overlapping or uncertain speech stays **Other participant**.
- Everything runs on your computer, and the voice measurements are thrown away when the meeting ends.

After a meeting, click a speaker label to **Name** them, **Combine speakers** that are the same person, or **Separate this speaker** to undo that. Regenerate the notes afterwards so they use the new names. Check the labels before relying on them.

### Generate notes

Open a saved meeting, switch to **Notes** and click **Generate notes**. Mellow uses the AI you chose in Settings. Notes cover the overview, key topics, decisions, action items and open questions. You can leave the page while they generate, or click **Regenerate notes** to try again. Check them against the transcript before relying on them.

### Export or copy

In a saved meeting, click **Export**, choose **Transcript** or **Notes**, then pick **Markdown (.md)**, **Plain text (.txt)**, **JSON (.json)** or **Copy to clipboard**. Meetings can also be renamed or deleted from Settings.

Audio is never saved. Online transcription sends audio to your speech provider, and online or agent notes send the transcript to your chosen AI.

## Make Mellow yours

<p align="center">
  <img src="media/features/customization.png" width="88%" alt="The Customize Mellow settings page, showing coat presets and a colour grid beside a preview of Mellow" />
</p>

Mellow sits on your wallpaper all day, and one coat doesn't suit every desktop. Click a part of him in the preview, then pick a colour.

- **You choose three things:** the fur, the patch and the blush.
- **The rest is handled for you.** Shading follows your patch colour, and the eyes and nose stay dark so his face reads clearly on any coat.
- **Seven presets to start from:** Original, Golden, Chocolate, Husky, Rose, Sky and Lilac.
- **Or any colour you like,** from the swatch grid or your own hex value.
- **Nothing changes until you save,** and *Reset to original* brings back his first coat.

Find it under **Settings → Customize Mellow**.

## Choose your setup

Mellow doesn't force one AI on everyone. Pick each part separately, and change it any time in Settings.

| Part | On your computer | Online or subscription |
| --- | --- | --- |
| **Thinking** | Any model served by [Ollama](https://ollama.com/) | OpenAI, Anthropic, OpenRouter, Groq, NVIDIA NIM, any OpenAI-compatible API, or a coding-agent subscription: Claude Code, Codex, Cursor, OpenCode or Antigravity |
| **Hearing** (speech to text) | NVIDIA Parakeet or Whisper | OpenAI, Groq, or a compatible API |
| **Speaking** (text to speech) | KittenTTS (about 29 MB, 10 voices) or Kokoro (about 340 MB) | OpenAI, Groq Orpheus, ElevenLabs, OpenRouter, or a compatible API |

Local speech models download once during setup. Small local thinking models are fine for quick questions; for screen help, drawings and Use my computer, choose an online model or a coding-agent subscription. Ollama models are installed and managed by Ollama.

## Privacy

- **Screen:** captured only when your request needs it, never continuously. Screen features can be turned off in Settings.
- **Microphone:** while Mellow is awake the mic stays open for a short buffer, but only what you say while holding the key is transcribed. A meeting you start captures your mic and the chosen output; audio stays in memory and is never saved.
- **Local mode:** everything runs on your computer. No API key needed.
- **Online mode:** only what a feature needs is sent to the provider you chose.
- **Agent mode:** requests go through the Claude Code, Codex, Cursor, OpenCode or Antigravity app installed on your computer, using its signed-in account.
- **Pet-only mode:** AI, speech, screen reading and model downloads stay off.

API keys are stored in Mellow's settings on your computer and hidden from the app's own config responses. Uninstalling offers an optional clean removal of Mellow's settings, cache and downloaded voice and speech models.

## Build from source

### Requirements

- Windows 10 or 11, 64-bit
- [Node.js](https://nodejs.org/) 20.19+ or 22.12+
- [Rust](https://www.rust-lang.org/tools/install) with the stable MSVC toolchain
- Python 3.12
- Microsoft C++ Build Tools (needed by Tauri and Rust)

### Development setup

```powershell
git clone https://github.com/Tarun-032/Mellow.git
cd Mellow

py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r mellowd\requirements.txt -r mellowd\requirements-build.txt
.venv\Scripts\python.exe scripts\prepare-meeting-aec.py
.venv\Scripts\python.exe scripts\sprites.py

npm ci
npm run tauri dev
```

### Build the Windows installer

Quit any running Mellow first; the packaged-helper check needs port `8765` free. The sprite step above creates `bone.png`, which is not tracked in Git.

```powershell
npm run release:windows
```

This packages the Python service, checks its audio, AI and security pieces, builds the app, and produces:

```text
src-tauri/target/release/bundle/nsis/Mellow-Setup-1.6.0-x64.exe
```

Model weights are not in the repository or the installer. They download only when a user picks that local feature.

### Architecture

| Layer | Role |
| --- | --- |
| React + TypeScript | Setup, Settings, the pet, panels and animations |
| Rust + Tauri | Windows, tray menu, hotkeys, cursor tracking, lifecycle and installer |
| Python + FastAPI | Speech, models, AI providers, screen understanding, reminders and desktop actions |

The installer bundles the Python runtime and everything it needs, so users don't need Python, Node.js or Rust. Meeting capture also bundles a pinned OpenWhispr/WebRTC echo-cancellation helper and Silero speech detection; `prepare-meeting-aec.py` verifies the helper and collects its licence notices.

## Contributing

Issues and focused pull requests are welcome. Before opening a pull request, please run:

```powershell
npm run build
cargo test --manifest-path src-tauri\Cargo.toml --lib
node scripts\bone.check.ts
node scripts\peek.check.ts
node scripts\pomodoro.check.ts
node scripts\updater.check.ts
```

Please never include API keys, personal screenshots, model weights, installers or local cache data.

## License

Mellow by Tarun Behera is licensed under the [GNU Affero General Public License v3.0](LICENSE), with two additional terms in [NOTICE](NOTICE): modified versions must keep the attribution "Mellow by Tarun Behera" with a link to this repository, and must use their own name, icons and pet art.

Pixelify Sans is distributed under the SIL Open Font License 1.1; its license is in [`src/pet/pixelify-sans.OFL.txt`](src/pet/pixelify-sans.OFL.txt). Downloaded models and third-party services are not covered by Mellow's license and keep their own terms.

<p align="center">
  Built with care for quiet desktops and busy people.
</p>
