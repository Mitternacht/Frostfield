import Foundation
import Frostfield
import Metal
import QuartzCore
import SwiftUI
import simd
#if os(macOS)
import AppKit
private typealias SceneWindow = NSWindow
private typealias ScenePlatformView = NSView
#else
import UIKit
private typealias SceneWindow = UIWindow
private typealias ScenePlatformView = UIView
#endif

/// Displays a prepared mesh or scene graph in a native Metal view.
/// The view draws on demand and lets native overlays handle input.
@MainActor
public struct FrostfieldSceneView: View {
    @Environment(\.scenePhase) private var scenePhase
    private let content: SceneContent
    private let onError: (@MainActor (any Error) -> Void)?

    /// The renderer must use an 8-bit BGRA drawable format. The optional callback
    /// receives drawing failures asynchronously on the main actor.
    public init(
        renderer: MeshRenderer,
        scene: MeshScene,
        onError: (@MainActor (any Error) -> Void)? = nil
    ) {
        content = .mesh(renderer, scene)
        self.onError = onError
    }

    /// Keep the command queue stable across updates. Prepare the graph's meshes
    /// on its device with the drawable format and forward depth. If supplied,
    /// create the shadow map on the same command queue.
    public init(
        commandQueue: any MTLCommandQueue,
        graph: SceneGraph,
        colorPixelFormat: MTLPixelFormat = .bgra8Unorm_srgb,
        shadowMap: DirectionalShadowMap? = nil,
        onError: (@MainActor (any Error) -> Void)? = nil
    ) {
        content = .graph(commandQueue, colorPixelFormat, graph, shadowMap)
        self.onError = onError
    }

    public var body: some View {
        SceneHost(content: content, active: scenePhase == .active, onError: onError)
            .id(content.identity)
            .allowsHitTesting(false)
    }
}

private enum SceneContent {
    case mesh(MeshRenderer, MeshScene)
    case graph(any MTLCommandQueue, MTLPixelFormat, SceneGraph, DirectionalShadowMap?)

    enum Identity: Hashable {
        case mesh(ObjectIdentifier)
        case graph(ObjectIdentifier, MTLPixelFormat)
    }

    var identity: Identity {
        switch self {
        case .mesh(let renderer, _): .mesh(ObjectIdentifier(renderer))
        case .graph(let queue, let format, _, _): .graph(ObjectIdentifier(queue), format)
        }
    }

    var device: any MTLDevice {
        switch self {
        case .mesh(let renderer, _): renderer.device
        case .graph(let queue, _, _, _): queue.device
        }
    }

    var colorPixelFormat: MTLPixelFormat {
        switch self {
        case .mesh(let renderer, _): renderer.colorPixelFormat
        case .graph(_, let format, _, _): format
        }
    }

    func makeQueue() -> (any MTLCommandQueue)? {
        switch self {
        case .mesh(let renderer, _): renderer.device.makeCommandQueue()
        case .graph(let queue, _, _, _): queue
        }
    }

    func matches(_ other: Self) -> Bool {
        switch (self, other) {
        case (.mesh(let renderer, let scene), .mesh(let otherRenderer, let otherScene)):
            renderer === otherRenderer && scene.matches(otherScene)
        case (.graph(let queue, let format, let graph, let shadow), .graph(let otherQueue, let otherFormat, let otherGraph, let otherShadow)):
            queue === otherQueue && format == otherFormat && shadow === otherShadow && graph.matches(otherGraph)
        default:
            false
        }
    }

    func encode(pass: MTLRenderPassDescriptor, commandBuffer: any MTLCommandBuffer) throws {
        switch self {
        case .mesh(let renderer, let scene):
            try renderer.encode(scene, pass: pass, commandBuffer: commandBuffer)
        case .graph(_, _, let graph, let shadowMap):
            try graph.encode(pass: pass, commandBuffer: commandBuffer, shadowMap: shadowMap)
        }
    }
}

@MainActor
private struct SceneHost {
    let content: SceneContent
    let active: Bool
    let onError: (@MainActor (any Error) -> Void)?

    func makeCoordinator() -> SceneCoordinator {
        SceneCoordinator(content: content)
    }

    func update(_ coordinator: SceneCoordinator) {
        coordinator.update(content: content, active: active, onError: onError)
    }
}

#if os(macOS)
extension SceneHost: NSViewRepresentable {
    func makeNSView(context: Context) -> SceneMetalView {
        context.coordinator.makeView()
    }

    func updateNSView(_ view: SceneMetalView, context: Context) {
        update(context.coordinator)
    }

    static func dismantleNSView(_ view: SceneMetalView, coordinator: SceneCoordinator) {
        coordinator.dismantle(view)
    }
}
#else
extension SceneHost: UIViewRepresentable {
    func makeUIView(context: Context) -> SceneMetalView {
        context.coordinator.makeView()
    }

    func updateUIView(_ view: SceneMetalView, context: Context) {
        update(context.coordinator)
    }

    static func dismantleUIView(_ view: SceneMetalView, coordinator: SceneCoordinator) {
        coordinator.dismantle(view)
    }
}
#endif

@MainActor
private final class SceneMetalView: ScenePlatformView {
    var activityChanged: (() -> Void)?

    var metalLayer: CAMetalLayer? { layer as? CAMetalLayer }

    var isVisibleForRendering: Bool {
        guard let window else { return false }
        #if os(macOS)
        return window.isVisible && !window.isMiniaturized
            && window.occlusionState.contains(.visible) && !isHiddenOrHasHiddenAncestor
        #else
        return !window.isHidden && !isHidden
        #endif
    }

    func synchronizeDrawableSize() -> CGSize? {
        guard let metalLayer, window != nil else { return nil }
        #if os(macOS)
        let scale = convertToBacking(CGSize(width: 1, height: 1)).width
        let backing = convertToBacking(bounds.size)
        #else
        let scale = traitCollection.displayScale
        let backing = CGSize(width: bounds.width * scale, height: bounds.height * scale)
        #endif
        guard scale.isFinite, scale > 0, backing.width.isFinite, backing.height.isFinite,
              backing.width > 0, backing.height > 0 else { return nil }
        let size = CGSize(width: backing.width.rounded(.up), height: backing.height.rounded(.up))
        if metalLayer.contentsScale != scale { metalLayer.contentsScale = scale }
        if metalLayer.drawableSize != size { metalLayer.drawableSize = size }
        return size
    }

    #if os(macOS)
    override func makeBackingLayer() -> CALayer { CAMetalLayer() }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        activityChanged?()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        activityChanged?()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        activityChanged?()
    }

    override func viewDidHide() {
        super.viewDidHide()
        activityChanged?()
    }

    override func viewDidUnhide() {
        super.viewDidUnhide()
        activityChanged?()
    }
    #else
    override class var layerClass: AnyClass { CAMetalLayer.self }

    override func layoutSubviews() {
        super.layoutSubviews()
        activityChanged?()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        activityChanged?()
    }

    override var isHidden: Bool {
        didSet {
            if oldValue != isHidden { activityChanged?() }
        }
    }
    #endif
}

@MainActor
private final class SceneCoordinator: NSObject, @preconcurrency CAMetalDisplayLinkDelegate {
    private let queue: (any MTLCommandQueue)?
    private let hasDrawableFormat: Bool
    private var content: SceneContent
    private var sceneIsActive = false
    private var onError: (@MainActor (any Error) -> Void)?
    private var schedule = RenderSchedule()
    private var displayLink: CAMetalDisplayLink?
    private var drawableSize: CGSize?
    private var depthTexture: (any MTLTexture)?
    private weak var view: SceneMetalView?
    private weak var observedWindow: SceneWindow?
    #if !os(macOS)
    private weak var observedScene: UIWindowScene?
    private var isDeactivating = false
    #endif

    init(content: SceneContent) {
        self.content = content
        queue = content.makeQueue()
        hasDrawableFormat = content.colorPixelFormat == .bgra8Unorm
            || content.colorPixelFormat == .bgra8Unorm_srgb
    }

    func makeView() -> SceneMetalView {
        let view = SceneMetalView(frame: .zero)
        #if os(macOS)
        view.wantsLayer = true
        #endif
        if let layer = view.metalLayer {
            layer.device = content.device
            if hasDrawableFormat { layer.pixelFormat = content.colorPixelFormat }
            layer.framebufferOnly = true
            layer.isOpaque = true
        }
        view.activityChanged = { [weak self] in self?.viewActivityChanged() }
        #if !os(macOS)
        view.registerForTraitChanges([UITraitDisplayScale.self]) { (view: SceneMetalView, _) in
            view.activityChanged?()
        }
        #endif
        self.view = view
        return view
    }

    func update(content: SceneContent, active: Bool, onError: (@MainActor (any Error) -> Void)?) {
        self.onError = onError
        if !self.content.matches(content) {
            self.content = content
            schedule.invalidate()
        }
        sceneIsActive = active
        viewActivityChanged()
    }

    func dismantle(_ view: SceneMetalView) {
        NotificationCenter.default.removeObserver(self)
        schedule.setActive(false)
        stopDisplayLink()
        drawableSize = nil
        depthTexture = nil
        view.activityChanged = nil
        self.view = nil
        observedWindow = nil
        #if !os(macOS)
        observedScene = nil
        isDeactivating = false
        #endif
        onError = nil
    }

    private func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    private func viewActivityChanged() {
        let window = view?.window
        #if os(macOS)
        let sourceChanged = observedWindow !== window
        #else
        let scene = window?.windowScene
        let sourceChanged = observedWindow !== window || observedScene !== scene
        #endif
        if sourceChanged {
            stopDisplayLink()
            NotificationCenter.default.removeObserver(self)
            observedWindow = window
            #if !os(macOS)
            observedScene = scene
            isDeactivating = false
            if let scene {
                for notification in [UIScene.didActivateNotification, UIScene.willDeactivateNotification] {
                    NotificationCenter.default.addObserver(
                        self, selector: #selector(windowDidChange(_:)), name: notification, object: scene
                    )
                }
            }
            #endif
            if let window {
                #if os(macOS)
                let notifications = [
                    NSWindow.didMiniaturizeNotification, NSWindow.didDeminiaturizeNotification,
                    NSWindow.didChangeOcclusionStateNotification, NSWindow.didChangeScreenNotification,
                ]
                #else
                let notifications = [UIWindow.didBecomeVisibleNotification, UIWindow.didBecomeHiddenNotification]
                #endif
                for notification in notifications {
                    NotificationCenter.default.addObserver(
                        self, selector: #selector(windowDidChange(_:)), name: notification, object: window
                    )
                }
            }
        }
        updateActivity()
    }

    @objc private func windowDidChange(_ notification: Notification) {
        #if !os(macOS)
        if notification.name == UIScene.willDeactivateNotification { isDeactivating = true }
        if notification.name == UIScene.didActivateNotification { isDeactivating = false }
        #endif
        updateActivity()
    }

    private func updateActivity() {
        guard let view, view.window != nil else {
            schedule.setActive(false)
            stopDisplayLink()
            drawableSize = nil
            depthTexture = nil
            return
        }

        #if os(macOS)
        let active = sceneIsActive
        #else
        // A view hosted by UIHostingController uses its UIKit window scene lifecycle.
        let active = !isDeactivating && view.window?.windowScene?.activationState == .foregroundActive
        #endif
        schedule.setActive(active && view.isVisibleForRendering)
        let size = view.synchronizeDrawableSize()
        if size != drawableSize {
            drawableSize = size
            schedule.invalidate()
        }
        requestDisplay()
    }

    private func requestDisplay() {
        guard schedule.shouldRequestDisplay, let view,
              view.bounds.width > 0, view.bounds.height > 0 else {
            displayLink?.isPaused = true
            return
        }
        guard hasDrawableFormat else { return rejectFrame(.drawableFormat) }
        guard queue != nil else { return rejectFrame(.queue) }
        guard let layer = view.metalLayer else { return rejectFrame(.layer) }
        guard drawableSize != nil else {
            displayLink?.isPaused = true
            return
        }
        if let displayLink {
            displayLink.isPaused = false
            return
        }

        let link = CAMetalDisplayLink(metalLayer: layer)
        link.isPaused = true
        link.delegate = self
        displayLink = link
        // Core Animation calls the delegate on this run loop, so the callback
        // can synchronously use the main actor without moving the drawable.
        link.add(to: .main, forMode: .common)
        link.isPaused = false
    }

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        guard link === displayLink, schedule.canDraw, let queue, let drawableSize else { return }
        let drawable = update.drawable
        let color = drawable.texture
        guard CGFloat(color.width) == drawableSize.width, CGFloat(color.height) == drawableSize.height,
              schedule.beginFrame() else { return }

        link.isPaused = true
        do {
            guard let buffer = queue.makeCommandBuffer() else { throw HostError.commandBuffer }
            let pass = try makePass(color: color)
            try content.encode(pass: pass, commandBuffer: buffer)
            buffer.addCompletedHandler { [weak self] buffer in
                let error = buffer.status == .completed
                    ? nil : HostError.submission(buffer.error?.localizedDescription)
                Task { @MainActor in self?.finishFrame(error) }
            }
            buffer.present(drawable)
            buffer.commit()
        } catch {
            finishFrame(error)
        }
    }

    private func makePass(color: any MTLTexture) throws -> MTLRenderPassDescriptor {
        if depthTexture?.width != color.width || depthTexture?.height != color.height {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: MeshRenderer.depthPixelFormat, width: color.width, height: color.height, mipmapped: false
            )
            descriptor.storageMode = .private
            descriptor.usage = .renderTarget
            guard let depth = content.device.makeTexture(descriptor: descriptor) else {
                throw HostError.depthTexture
            }
            depth.label = "Frostfield SwiftUI depth"
            depthTexture = depth
        }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depthTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1
        return pass
    }

    private func rejectFrame(_ error: HostError) {
        if schedule.beginFrame() { finishFrame(error) }
    }

    private func finishFrame(_ error: (any Error)?) {
        schedule.finishFrame()
        if let error {
            Task { @MainActor [weak self] in self?.onError?(error) }
        }
        requestDisplay()
    }
}

private enum HostError: LocalizedError {
    case drawableFormat
    case layer
    case queue
    case commandBuffer
    case depthTexture
    case submission(String?)

    var errorDescription: String? {
        switch self {
        case .drawableFormat: "Use a BGRA8 unorm or sRGB pixel format for the SwiftUI drawable."
        case .layer: "The SwiftUI host could not create a Metal layer."
        case .queue: "Metal could not create a command queue."
        case .commandBuffer: "Metal could not create a command buffer."
        case .depthTexture: "Metal could not allocate the SwiftUI depth texture."
        case .submission(let detail): detail ?? "Metal could not complete the frame."
        }
    }
}

private extension MeshScene {
    func matches(_ other: Self) -> Bool {
        transform.matches(other.transform) && cameraTransform.matches(other.cameraTransform)
            && camera.matches(other.camera)
            && materialParameters == other.materialParameters
    }
}

private extension SceneGraph {
    func matches(_ other: Self) -> Bool {
        guard camera.matches(other.camera), cameraTransform.matches(other.cameraTransform),
              roots.count == other.roots.count else { return false }
        var pending = Array(zip(roots, other.roots))
        while let (node, otherNode) = pending.popLast() {
            guard node.id == otherNode.id, node.mesh === otherNode.mesh,
                  node.transform.matches(otherNode.transform), node.materialParameters == otherNode.materialParameters,
                  node.castsShadow == otherNode.castsShadow, node.children.count == otherNode.children.count else {
                return false
            }
            pending.append(contentsOf: zip(node.children, otherNode.children))
        }
        return true
    }
}

private extension PerspectiveCamera {
    func matches(_ other: Self) -> Bool {
        verticalFieldOfView == other.verticalFieldOfView && near == other.near && far == other.far
    }
}

private extension SceneTransform {
    func matches(_ other: Self) -> Bool {
        translation == other.translation && rotation.vector == other.rotation.vector && scale == other.scale
    }
}
