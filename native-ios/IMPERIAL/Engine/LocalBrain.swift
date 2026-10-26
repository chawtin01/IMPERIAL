import Foundation
import os
import MLXLLM
import MLXLMCommon

/// Runs an open model on the iPhone's GPU using Apple's MLX.
/// The model downloads once on first launch, then works offline.
final class LocalBrain: Brain, @unchecked Sendable {
    /// Qwen3 8B (4-bit) is about 4.5 GB and suits the iPhone 17 Pro's 12 GB of memory.
    static let largeModelID = "mlx-community/Qwen3-8B-4bit"
    /// Qwen3 4B (4-bit) is about 2.3 GB, for when iOS gives the app less memory
    /// (free Apple ID installs can't use the increased-memory entitlement).
    static let smallModelID = "mlx-community/Qwen3-4B-4bit"

    /// The 8B model needs roughly 6.5 GB of headroom for weights plus conversation.
    static var modelID: String {
        os_proc_available_memory() > 6_500_000_000 ? largeModelID : smallModelID
    }

    static var modelName: String {
        modelID == largeModelID ? "Qwen3 8B" : "Qwen3 4B"
    }

    private var container: ModelContainer?
    private var session: ChatSession?

    func load(progress: @escaping @Sendable (Double) -> Void) async throws {
        if container != nil { return }
        container = try await LLMModelFactory.shared.loadContainer(
            configuration: ModelConfiguration(id: Self.modelID)
        ) { p in
            progress(p.fractionCompleted)
        }
    }

    func startConversation(instructions: String, history: [(isUser: Bool, text: String)]) async {
        guard let container else { return }
        var full = instructions
        if !history.isEmpty {
            // Carry the recent part of a reopened chat so Opal keeps the thread.
            let recent = history.suffix(12)
                .map { "\($0.isUser ? "User" : "Opal"): \($0.text)" }
                .joined(separator: "\n")
            full += "\n\nThe conversation so far:\n\(recent)"
        }
        session = ChatSession(container, instructions: full)
    }

    func reply(to prompt: String) -> AsyncThrowingStream<String, Error> {
        guard let session else {
            return AsyncThrowingStream { $0.finish(throwing: BrainError.notReady) }
        }
        return session.streamResponse(to: prompt)
    }

    enum BrainError: LocalizedError {
        case notReady
        var errorDescription: String? { "Opal isn't ready yet." }
    }
}
