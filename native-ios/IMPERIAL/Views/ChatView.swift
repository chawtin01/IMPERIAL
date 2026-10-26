import SwiftUI
import SwiftData

struct ChatView: View {
    @Bindable var conversation: Conversation
    @Environment(\.modelContext) private var context
    @Environment(BrainController.self) private var brain
    @Query(sort: \MemoryItem.createdAt) private var memories: [MemoryItem]
    @AppStorage("customInstructions") private var customInstructions = ""
    @State private var voice = Voice()
    @State private var draft = ""
    @State private var streaming = ""
    @State private var sessionStarted = false
    @State private var replyTask: Task<Void, Never>?

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        ForEach(conversation.orderedMessages) { message in
                            MessageBubble(text: message.text, isUser: message.isUser)
                                .contextMenu {
                                    Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = message.text }
                                    if message.isUser {
                                        Button("Remember this", systemImage: "brain") {
                                            context.insert(MemoryItem(text: message.text))
                                        }
                                    }
                                }
                        }
                        if brain.isThinking {
                            HStack(alignment: .top, spacing: 10) {
                                OpalRing(size: 18, active: true).padding(.top, 4)
                                if !streaming.isEmpty { MessageBubble(text: streaming, isUser: false) }
                            }
                        }
                        Color.clear.frame(height: 1).id("bottom")
                    }
                    .padding()
                }
                .scrollDismissesKeyboard(.interactively)
                .onChange(of: streaming) { proxy.scrollTo("bottom") }
                .onChange(of: conversation.messages.count) { proxy.scrollTo("bottom") }
            }
            inputBar
        }
        .background(Color.black)
        .navigationTitle(conversation.title)
        .navigationBarTitleDisplayMode(.inline)
        .onDisappear { replyTask?.cancel(); voice.stopSpeaking() }
    }

    private var inputBar: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField(voice.isListening ? "Listening…" : "Message Opal", text: $draft, axis: .vertical)
                .lineLimit(1...6)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 20))
            if draft.isEmpty && !brain.isThinking {
                Image(systemName: voice.isListening ? "waveform.circle.fill" : "mic.circle.fill")
                    .font(.system(size: 34))
                    .foregroundStyle(Color.opal)
                    .gesture(DragGesture(minimumDistance: 0)
                        .onChanged { _ in startVoice() }
                        .onEnded { _ in finishVoice() })
                    .accessibilityLabel("Hold to talk")
            } else {
                Button(action: brain.isThinking ? stop : send) {
                    Image(systemName: brain.isThinking ? "stop.circle.fill" : "arrow.up.circle.fill")
                        .font(.system(size: 34))
                }
            }
        }
        .padding(.horizontal).padding(.vertical, 8)
        .onChange(of: voice.transcript) { _, text in if voice.isListening { draft = text } }
    }

    private func startVoice() {
        guard !voice.isListening else { return }
        Task { if await voice.requestPermission() { voice.startListening() } }
    }

    private func finishVoice() {
        voice.stopListening()
        if !draft.trimmingCharacters(in: .whitespaces).isEmpty { send() }
    }

    private func send() {
        let prompt = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !brain.isThinking else { return }
        draft = ""
        let history = conversation.orderedMessages.map { (isUser: $0.isUser, text: $0.text) }
        context.insert(Message(role: "user", text: prompt, conversation: conversation))
        if conversation.messages.count == 1 { conversation.title = String(prompt.prefix(40)) }
        conversation.updatedAt = .now

        brain.isThinking = true
        streaming = ""
        replyTask = Task {
            if !sessionStarted {
                let instructions = Persona.instructions(memories: memories.map(\.text), customInstructions: customInstructions)
                await brain.startConversation(instructions: instructions, history: history)
                sessionStarted = true
            }
            var raw = ""
            do {
                for try await chunk in brain.reply(to: prompt) {
                    raw += chunk
                    streaming = Self.visibleText(raw)
                }
            } catch is CancellationError {
            } catch {
                streaming += "\n\n(Something went wrong: \(error.localizedDescription))"
            }
            finishReply()
        }
    }

    private func stop() {
        replyTask?.cancel()
    }

    private func finishReply() {
        let text = streaming.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            context.insert(Message(role: "opal", text: text, conversation: conversation))
            voice.speak(text)
        }
        streaming = ""
        brain.isThinking = false
    }

    /// Qwen3 reasons inside <think>…</think> before answering. Hide that from the chat.
    static func visibleText(_ raw: String) -> String {
        guard let open = raw.range(of: "<think>") else { return raw }
        guard let close = raw.range(of: "</think>") else { return String(raw[..<open.lowerBound]) }
        return String(raw[..<open.lowerBound] + raw[close.upperBound...])
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

struct MessageBubble: View {
    let text: String
    let isUser: Bool

    var body: some View {
        HStack {
            if isUser { Spacer(minLength: 48) }
            Text(LocalizedStringKey(text))
                .textSelection(.enabled)
                .padding(.horizontal, isUser ? 14 : 0)
                .padding(.vertical, isUser ? 10 : 0)
                .background(isUser ? Color.opalDeep.opacity(0.55) : .clear,
                            in: RoundedRectangle(cornerRadius: 18))
            if !isUser { Spacer(minLength: 0) }
        }
    }
}
