import SwiftUI
import SwiftData

/// Everything Opal remembers, in plain sight. Nothing is remembered without appearing here.
struct MemoryView: View {
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \MemoryItem.createdAt, order: .reverse) private var items: [MemoryItem]
    @State private var newItem = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        TextField("Add something Opal should know", text: $newItem)
                        Button("Add") {
                            context.insert(MemoryItem(text: newItem))
                            newItem = ""
                        }
                        .disabled(newItem.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                } footer: {
                    Text("Tip: long-press any of your messages and choose Remember this.")
                }
                Section("What Opal knows") {
                    ForEach(items) { item in
                        @Bindable var item = item
                        TextField("Memory", text: $item.text, axis: .vertical)
                    }
                    .onDelete { $0.map { items[$0] }.forEach(context.delete) }
                }
            }
            .navigationTitle("Memory")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
