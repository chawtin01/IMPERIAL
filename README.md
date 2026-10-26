# IMPERIAL

IMPERIAL is a personal assistant app for iPhone. Its assistant, Opal, runs entirely on the phone: nothing is sent to a server, and it costs nothing to run.

## Install on iPhone

1. Open **https://chawtin01.github.io/IMPERIAL/** in Safari.
2. Tap the Share button, then **Add to Home Screen**.
3. Open IMPERIAL from your home screen. The first launch downloads Opal's brain once (about 2.5 GB, so use Wi-Fi). After that she works offline.

## How it works

- **Brain:** Qwen3 4B, an open model, runs in Safari through WebGPU using [WebLLM](https://github.com/mlc-ai/web-llm). If it can't load, the app falls back to Qwen3 1.7B.
- **Personality:** set in `persona.js`. Opal answers briefly, admits when she's unsure, doesn't flatter and doesn't lecture.
- **Storage:** chats, memories and your instructions stay in the app's storage on your phone.

| File | What it is |
| --- | --- |
| `index.html`, `style.css` | The screens, plus the purple ring design |
| `app.js` | Chat, memory, voice and model loading |
| `persona.js` | Opal's instructions |
| `sw.js`, `manifest.webmanifest` | Make it install and open like an app |
| `native-ios/` | A native SwiftUI version, kept for later. It needs a Mac to build |
