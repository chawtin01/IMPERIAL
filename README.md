# IMPERIAL

IMPERIAL is a personal assistant app for iPhone. Its assistant, Opal, runs entirely on the phone: nothing is sent to a server, and it costs nothing to run.

## Install on iPhone

1. Open **https://chawtin01.github.io/IMPERIAL/** in Safari.
2. Tap the Share button, then **Add to Home Screen**.
3. Open IMPERIAL from your home screen. The first launch downloads Opal's brain once (about 1 GB, so use Wi-Fi). After that she works offline.

## How it works

- **Brain:** Qwen3 1.7B, an open model, runs in Safari through WebGPU using [WebLLM](https://github.com/mlc-ai/web-llm). Safari limits how much memory a web page can use, so if the model crashes while loading, the next launch steps down to Qwen3 0.6B.
- **Personality:** set in `persona.js`. Opal answers briefly, admits when she's unsure, doesn't flatter and doesn't lecture.
- **Storage:** chats, memories and your instructions stay in the app's storage on your phone.

| File | What it is |
| --- | --- |
| `index.html`, `style.css` | The screens, plus the purple ring design |
| `app.js` | Chat, memory, voice and model loading |
| `persona.js` | Opal's instructions |
| `mind.js` | How Opal works round the brain: which strategy a message needs (plan, work it out with a tool, check the answer), which memories to bring (newer facts replace older ones), and which parts of a long file to read (a chapter map plus the best passages) |
| `wake.js`, `wake/` | The "Hey Opal" wake word, which listens on the phone |
| `sw.js`, `manifest.webmanifest` | Make it install and open like an app |
| `native-ios/` | A native SwiftUI version, kept for later. It needs a Mac to build |

## Hey Opal

With Settings › Always listening on, saying "Hey Opal" on any screen opens voice mode. A small wake-word model
listens on the phone, so nothing is sent anywhere until you call her. It follows [openWakeWord](https://github.com/dscripka/openWakeWord)
(Apache 2.0): `wake/melspectrogram.onnx` and `wake/embedding_model.onnx` are its shared speech models, and
`wake/hey_opal.onnx` is Opal's own, trained for free on Kaggle by the "Train Hey Opal" workflow
(`training/wake/train_wake_kernel.py`) from about a thousand synthetic voices. The workflow only saves a new model if it
hears enough new voices and rarely wakes by mistake. Until there's a model, Apple's speech recognition listens for "Opal" instead.

iPhone only lets a web app use the microphone while it's open on screen, so she can't hear you from the lock screen or
another app. The microphone indicator shows while she's listening.
