# IMPERIAL

IMPERIAL is a personal iPhone app for Opal, an AI assistant that runs entirely on the phone. It needs no servers, no accounts and no running costs.

- **Brain:** Qwen3 8B (an open model), run on the iPhone's GPU with Apple's [MLX](https://github.com/ml-explore/mlx-swift-lm). It downloads once (about 4.5 GB), then works offline. If iOS gives the app less memory, it falls back to Qwen3 4B.
- **Features:** streaming chat, saved and searchable chats, a Memory screen you can edit, your own instructions for Opal, hold-to-talk voice, spoken replies and a Face ID lock.
- **Personality:** set in `IMPERIAL/Engine/Persona.swift`. Opal answers briefly, says when she's unsure, doesn't flatter and doesn't lecture.

## Project layout

| Path | What it is |
| --- | --- |
| `project.yml` | XcodeGen spec. Run `xcodegen` to create `IMPERIAL.xcodeproj` |
| `IMPERIAL/Engine/Brain.swift` | The `Brain` protocol. A different brain can be added later without touching the UI |
| `IMPERIAL/Engine/LocalBrain.swift` | The on-device MLX model |
| `IMPERIAL/Engine/Persona.swift` | Opal's instructions and behaviour |
| `IMPERIAL/Engine/Voice.swift` | On-device speech-to-text and text-to-speech |
| `IMPERIAL/Views/` | SwiftUI screens and the purple ring |
| `.github/workflows/build-ipa.yml` | Free cloud build of an unsigned `.ipa` |

## Install for free (no $99 Apple Developer account)

Apps installed with a free Apple ID expire after 7 days. SideStore refreshes them from the phone itself, so this is set-and-forget once it's running.

### Option A: with a Mac

1. Install Xcode from the Mac App Store (free) and run `brew install xcodegen`.
2. In this folder, run `xcodegen`, then open `IMPERIAL.xcodeproj`.
3. Go to Signing & Capabilities and pick your Apple ID as the team. If Xcode rejects the "Increased Memory Limit" capability, remove it. The app will then use the 4B model.
4. Plug in your iPhone, choose it as the destination, and press Run.
5. On the iPhone, go to Settings > General > VPN & Device Management and trust your Apple ID. Then turn on Settings > Privacy & Security > Developer Mode.
6. Optional: install SideStore so the app refreshes itself every 7 days.

### Option B: with a Windows PC (no Mac)

1. Push this folder to a GitHub repo. The **Build IPA** action runs on GitHub's free Mac machines, and you download `IMPERIAL.ipa` from the run's artifacts.
2. Set up SideStore on your iPhone with the PC, following its official guide at https://sidestore.io. You only do this once.
3. Open the `.ipa` in SideStore on the phone and install it.

## First launch

Open IMPERIAL on Wi-Fi. Opal downloads her model, with progress shown under the ring, and is ready a few minutes later.

## Status

This first version was written without being compiled, because it was drafted on a Linux machine with no Xcode. The MLX calls in `LocalBrain.swift` follow the mlx-swift-lm API but may need small fixes against the version Swift Package Manager resolves. The first build will show anything that needs changing.
