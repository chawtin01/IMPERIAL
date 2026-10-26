import Foundation
import SwiftData

@Model
final class Conversation {
    var title: String
    var createdAt: Date
    var updatedAt: Date
    @Relationship(deleteRule: .cascade, inverse: \Message.conversation)
    var messages: [Message] = []

    init(title: String = "New chat") {
        self.title = title
        self.createdAt = .now
        self.updatedAt = .now
    }

    var orderedMessages: [Message] {
        messages.sorted { $0.createdAt < $1.createdAt }
    }
}

@Model
final class Message {
    var role: String // "user" or "opal"
    var text: String
    var createdAt: Date
    var conversation: Conversation?

    init(role: String, text: String, conversation: Conversation? = nil) {
        self.role = role
        self.text = text
        self.createdAt = .now
        self.conversation = conversation
    }

    var isUser: Bool { role == "user" }
}

/// Something Opal remembers about you. Every item is visible and editable in the Memory screen.
@Model
final class MemoryItem {
    var text: String
    var createdAt: Date

    init(text: String) {
        self.text = text
        self.createdAt = .now
    }
}
