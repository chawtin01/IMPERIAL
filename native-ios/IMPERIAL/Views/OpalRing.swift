import SwiftUI

/// The IMPERIAL mark: a glowing purple ring that breathes while Opal thinks.
struct OpalRing: View {
    var size: CGFloat = 120
    var active = false
    @State private var pulse = false

    var body: some View {
        Circle()
            .stroke(Color.opal, lineWidth: size * 0.1)
            .frame(width: size, height: size)
            .shadow(color: .opalDeep, radius: size * (pulse ? 0.35 : 0.18))
            .shadow(color: .opal.opacity(0.6), radius: size * 0.08)
            .scaleEffect(pulse ? 1.06 : 1)
            .animation(active ? .easeInOut(duration: 0.9).repeatForever(autoreverses: true) : .easeOut(duration: 0.3), value: pulse)
            .onChange(of: active, initial: true) { _, isActive in pulse = isActive }
            .accessibilityHidden(true)
    }
}

#Preview {
    ZStack { Color.black.ignoresSafeArea(); OpalRing(active: true) }
}
