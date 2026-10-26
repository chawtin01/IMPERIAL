import Foundation
import Observation

/// Anything that can think for Opal. Today that's the on-device model;
/// a cloud model can be added later by implementing this protocol.
protocol Brain {
    func load(progress: @escaping @Sendable (Double) -> Void) async throws
    func startConversation(instructions: String, history: [(isUser: Bool, text: String)]) async
    func reply(to prompt: String) -> AsyncThrowingStream<String, Error>
}

/// Owns the active brain and exposes its state to the UI.
@MainActor
@Observable
final class BrainController {
    enum State: Equatable {
        case notLoaded
        case downloading(Double)
        case ready
        case failed(String)
    }

    var state: State = .notLoaded
    var isThinking = false
    private let brain: Brain = LocalBrain()

    func loadIfNeeded() async {
        switch state {
        case .notLoaded, .failed: break
        default: return
        }
        state = .downloading(0)
        do {
            try await brain.load { fraction in
                Task { @MainActor in self.state = .downloading(fraction) }
            }
            state = .ready
        } catch {
            state = .failed(error.localizedDescription)
        }
    }

    func startConversation(instructions: String, history: [(isUser: Bool, text: String)]) async {
        await brain.startConversation(instructions: instructions, history: history)
    }

    func reply(to prompt: String) -> AsyncThrowingStream<String, Error> {
        brain.reply(to: prompt)
    }
}
