import SwiftUI
import SwiftData

@main
struct IMPERIALApp: App {
    @State private var brain = BrainController()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(brain)
                .preferredColorScheme(.dark)
                .tint(.opal)
        }
        .modelContainer(for: [Conversation.self, Message.self, MemoryItem.self])
    }
}

extension Color {
    static let opal = Color(red: 0.616, green: 0.306, blue: 0.867)
    static let opalDeep = Color(red: 0.353, green: 0.118, blue: 0.627)
}
