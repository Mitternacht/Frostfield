#if os(iOS)
import SwiftUI
import UIKit

@main
final class FrostfieldLabApp: UIResponder, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        configurationForConnecting session: UISceneSession,
        options: UIScene.ConnectionOptions
    ) -> UISceneConfiguration {
        let configuration = UISceneConfiguration(name: nil, sessionRole: session.role)
        configuration.delegateClass = LabSceneDelegate.self
        return configuration
    }
}

final class LabSceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(
        _ scene: UIScene,
        willConnectTo session: UISceneSession,
        options connectionOptions: UIScene.ConnectionOptions
    ) {
        guard let scene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: scene)
        if LabSwiftUIScene.isRequested {
            window.rootViewController = UIHostingController(rootView: LabSwiftUIScene())
        } else {
            window.rootViewController = TriangleViewController()
        }
        self.window = window
        window.makeKeyAndVisible()
    }
}
#elseif os(macOS) || os(visionOS)
import SwiftUI

@main
struct FrostfieldLabApp: App {
    var body: some Scene {
        WindowGroup("FrostfieldLab") {
            LabWindowContent()
        }
        .defaultSize(width: 900, height: 640)

        #if os(visionOS)
        LabImmersiveScene()
        #endif
    }
}

private struct LabWindowContent: View {
    var body: some View {
        #if os(visionOS)
        if LabImmersiveLauncher.isRequested {
            LabImmersiveLauncher()
        } else {
            windowContent
        }
        #else
        windowContent
        #endif
    }

    @ViewBuilder private var windowContent: some View {
        if LabSwiftUIScene.isRequested {
            LabSwiftUIScene()
        } else {
            TriangleHost()
        }
    }
}

#if os(macOS)
private struct TriangleHost: NSViewControllerRepresentable {
    func makeNSViewController(context: Context) -> TriangleViewController {
        TriangleViewController()
    }

    func updateNSViewController(_ controller: TriangleViewController, context: Context) {}
}
#else
private struct TriangleHost: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> TriangleViewController {
        TriangleViewController()
    }

    func updateUIViewController(_ controller: TriangleViewController, context: Context) {}
}
#endif
#endif
