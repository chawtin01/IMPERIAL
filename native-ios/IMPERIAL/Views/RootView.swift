import SwiftUI
import LocalAuthentication

struct RootView: View {
    @Environment(BrainController.self) private var brain
    @AppStorage("faceIDLock") private var faceIDLock = true
    @Environment(\.scenePhase) private var scenePhase
    @State private var unlocked = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if faceIDLock && !unlocked {
                LockView(unlock: authenticate)
            } else {
                switch brain.state {
                case .ready:
                    ConversationsView()
                default:
                    SetupView()
                }
            }
        }
        .task { await brain.loadIfNeeded() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { unlocked = false }
        }
    }

    private func authenticate() {
        let context = LAContext()
        context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: "Unlock IMPERIAL") { success, _ in
            Task { @MainActor in unlocked = success }
        }
    }
}

struct LockView: View {
    let unlock: () -> Void

    var body: some View {
        VStack(spacing: 40) {
            OpalRing(size: 140)
            Text("IMPERIAL").font(.title2.weight(.semibold)).tracking(8)
            Button("Unlock", action: unlock).buttonStyle(.borderedProminent)
        }
        .onAppear(perform: unlock)
    }
}

/// Shown while the model downloads on first launch.
struct SetupView: View {
    @Environment(BrainController.self) private var brain

    var body: some View {
        VStack(spacing: 32) {
            OpalRing(size: 140, active: true)
            switch brain.state {
            case .downloading(let fraction):
                VStack(spacing: 12) {
                    Text("Waking Opal up").font(.headline)
                    ProgressView(value: fraction).frame(width: 220)
                    Text("One-time download of \(LocalBrain.modelName), up to 4.5 GB. Use Wi-Fi.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            case .failed(let message):
                VStack(spacing: 12) {
                    Text("Opal couldn't start").font(.headline)
                    Text(message).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    Button("Try again") { Task { await brain.loadIfNeeded() } }
                }
                .padding(.horizontal, 32)
            default:
                ProgressView()
            }
        }
    }
}
