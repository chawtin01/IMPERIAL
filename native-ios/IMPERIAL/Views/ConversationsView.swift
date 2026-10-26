import SwiftUI
import SwiftData

struct ConversationsView: View {
    @Environment(\.modelContext) private var context
    @Query(sort: \Conversation.updatedAt, order: .reverse) private var conversations: [Conversation]
    @State private var search = ""
    @State private var path: [Conversation] = []
    @State private var showingMemory = false
    @State private var showingSettings = false

    private var filtered: [Conversation] {
        guard !search.isEmpty else { return conversations }
        return conversations.filter { c in
            c.title.localizedCaseInsensitiveContains(search)
                || c.messages.contains { $0.text.localizedCaseInsensitiveContains(search) }
        }
    }

    var body: some View {
        NavigationStack(path: $path) {
            List {
                ForEach(filtered) { conversation in
                    NavigationLink(value: conversation) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(conversation.title).lineLimit(1)
                            Text(conversation.updatedAt, style: .relative)
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete { offsets in
                    offsets.map { filtered[$0] }.forEach(context.delete)
                }
            }
            .scrollContentBackground(.hidden)
            .background(Color.black)
            .overlay {
                if conversations.isEmpty {
                    VStack(spacing: 24) {
                        OpalRing(size: 90)
                        Text("Hi, I'm Opal.").font(.title3)
                    }
                }
            }
            .searchable(text: $search, prompt: "Search chats")
            .navigationTitle("IMPERIAL")
            .navigationDestination(for: Conversation.self) { ChatView(conversation: $0) }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Button("Memory", systemImage: "brain") { showingMemory = true }
                        Button("Settings", systemImage: "gearshape") { showingSettings = true }
                    } label: { Image(systemName: "line.3.horizontal") }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("New chat", systemImage: "square.and.pencil", action: newChat)
                }
            }
            .sheet(isPresented: $showingMemory) { MemoryView() }
            .sheet(isPresented: $showingSettings) { SettingsView() }
        }
        .onAppear { if conversations.isEmpty { newChat() } }
    }

    private func newChat() {
        let conversation = Conversation()
        context.insert(conversation)
        path = [conversation]
    }
}
