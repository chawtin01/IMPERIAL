import SwiftUI

struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage("customInstructions") private var customInstructions = ""
    @AppStorage("speakReplies") private var speakReplies = false
    @AppStorage("faceIDLock") private var faceIDLock = true

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("e.g. Call me Conah. Keep answers short. I'm in the UK.", text: $customInstructions, axis: .vertical)
                        .lineLimit(3...10)
                } header: {
                    Text("Instructions for Opal")
                } footer: {
                    Text("Applies to new chats.")
                }
                Section {
                    Toggle("Read replies aloud", isOn: $speakReplies)
                    Toggle("Lock with Face ID", isOn: $faceIDLock)
                }
                Section("Brain") {
                    LabeledContent("Model", value: LocalBrain.modelName)
                    LabeledContent("Runs", value: "On this iPhone, offline")
                }
            }
            .navigationTitle("Settings")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
