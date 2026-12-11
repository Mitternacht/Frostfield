import Frostfield
import MetalKit
import QuartzCore
#if os(macOS)
import AppKit
typealias LabViewController = NSViewController
private typealias LabSelectionGesture = NSClickGestureRecognizer
#else
import UIKit
typealias LabViewController = UIViewController
private typealias LabSelectionGesture = UITapGestureRecognizer
#endif

final class TriangleViewController: LabViewController, MTKViewDelegate {
    private var renderer: TriangleRenderer?
    private var meshFixture: LabMeshFixture?
    private var graphFixture: LabGraphFixture?
    private var schedule = RenderSchedule()
    private var isPresented = false
    private var drawableRetry: Task<Void, Never>?
    private var submittedFrames = 0
    private var renderMetrics: LabRenderMetrics?
    private let traceSchedule = ProcessInfo.processInfo.arguments.contains("--trace-render-schedule")

    private var hasFixture: Bool {
        renderer != nil || meshFixture != nil || graphFixture != nil
    }

    override func loadView() {
        let arguments = ProcessInfo.processInfo.arguments
        if arguments.contains("--render-metrics") || arguments.contains("--render-metrics-sustained") {
            renderMetrics = LabRenderMetrics(arguments: arguments)
        }
        guard !arguments.contains("--simulate-no-metal"), let device = MTLCreateSystemDefaultDevice() else {
            view = failureView("No Metal device is available.")
            return
        }

        let graphMode = LabGraphFixture.Mode.requested(arguments)
        let showGraph = graphMode != nil
        let showMesh = LabMeshFixture.isRequested(arguments)
        let metalView = MTKView(frame: .zero, device: device)
        metalView.colorPixelFormat = .bgra8Unorm_srgb
        if showGraph || showMesh {
            metalView.depthStencilPixelFormat = MeshRenderer.depthPixelFormat
            metalView.clearDepth = 1
        }
        metalView.clearColor = MTLClearColor(red: 0.012, green: 0.02, blue: 0.035, alpha: 1)
        metalView.autoResizeDrawable = false
        metalView.isPaused = true
        metalView.enableSetNeedsDisplay = true
        let label = showGraph ? "Cube scene hierarchy" : (showMesh ? "Colored cube" : "Multicolored triangle")
        #if os(macOS)
        metalView.setAccessibilityElement(true)
        metalView.setAccessibilityLabel(label)
        #else
        metalView.isAccessibilityElement = true
        metalView.accessibilityLabel = label
        #endif

        do {
            if let graphMode {
                graphFixture = try LabGraphFixture(
                    device: device, pixelFormat: metalView.colorPixelFormat, mode: graphMode
                )
            } else if showMesh {
                meshFixture = try LabMeshFixture(
                    device: device, pixelFormat: metalView.colorPixelFormat, arguments: arguments
                )
            } else if arguments.contains("--simulate-bad-shader") {
                renderer = try TriangleRenderer(
                    device: device, pixelFormat: metalView.colorPixelFormat,
                    vertexFunctionName: "missing_fixture_vertex"
                )
            } else {
                renderer = try TriangleRenderer(device: device, pixelFormat: metalView.colorPixelFormat)
            }
        } catch {
            view = failureView(error.localizedDescription)
            return
        }

        if let graphFixture {
            let gesture = LabSelectionGesture(target: self, action: #selector(selectGraphNode(_:)))
            #if !os(macOS)
            gesture.cancelsTouchesInView = false
            #endif
            metalView.addGestureRecognizer(gesture)
            updateSelectionAccessibility(in: metalView, description: graphFixture.selectionDescription)
        }

        if arguments.contains("--continuous") || graphMode?.animates == true {
            schedule.setMode(.continuous)
        }
        metalView.delegate = self
        view = metalView
        #if !os(macOS)
        registerForTraitChanges([UITraitDisplayScale.self]) { (controller: TriangleViewController, _) in
            controller.updateDrawableSize()
        }
        #endif
    }

    private func beginPresentation() {
        isPresented = true
        observeWindow()
        updateDrawableSize()
        updateActivity()
    }

    private func endPresentation() {
        isPresented = false
        updateActivity()
        NotificationCenter.default.removeObserver(self)
    }

    #if os(macOS)
    override func viewDidAppear() {
        super.viewDidAppear()
        beginPresentation()
    }

    override func viewWillDisappear() {
        endPresentation()
        super.viewWillDisappear()
    }

    override func viewDidLayout() {
        super.viewDidLayout()
        updateDrawableSize()
    }
    #else
    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        beginPresentation()
    }

    override func viewWillDisappear(_ animated: Bool) {
        endPresentation()
        super.viewWillDisappear(animated)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        updateDrawableSize()
    }
    #endif

    private func observeWindow() {
        NotificationCenter.default.removeObserver(self)
        guard let metalView = view as? MTKView, let window = metalView.window else { return }

        #if os(macOS)
        let windowEvents: [Notification.Name] = [
            NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification,
            NSWindow.didMiniaturizeNotification, NSWindow.didDeminiaturizeNotification,
            NSWindow.didChangeOcclusionStateNotification, NSWindow.didChangeBackingPropertiesNotification
        ]
        #else
        let windowEvents: [Notification.Name] = [
            UIWindow.didBecomeVisibleNotification, UIWindow.didBecomeHiddenNotification
        ]
        if let scene = window.windowScene {
            for event in [UIScene.didActivateNotification, UIScene.willDeactivateNotification] {
                NotificationCenter.default.addObserver(
                    self, selector: #selector(windowChanged(_:)), name: event, object: scene
                )
            }
        }
        #endif

        for event in windowEvents {
            NotificationCenter.default.addObserver(
                self, selector: #selector(windowChanged(_:)), name: event, object: window
            )
        }
    }

    @objc private func windowChanged(_ notification: Notification) {
        updateDrawableSize()
        #if os(macOS)
        updateActivity()
        #else
        updateActivity(deactivating: notification.name == UIScene.willDeactivateNotification)
        #endif
    }

    private func updateActivity(deactivating: Bool = false) {
        guard hasFixture, let metalView = view as? MTKView else { return }
        let active: Bool
        #if os(macOS)
        if let window = metalView.window {
            active = isPresented && window.isKeyWindow && window.isVisible && !window.isMiniaturized
                && window.occlusionState.contains(.visible) && !metalView.isHiddenOrHasHiddenAncestor
        } else {
            active = false
        }
        #else
        active = isPresented && !deactivating && !metalView.isHidden
            && metalView.window?.isHidden == false
            && metalView.window?.windowScene?.activationState == .foregroundActive
        #endif
        let wasActive = schedule.isActive
        schedule.setActive(active)
        if !active {
            drawableRetry?.cancel()
            drawableRetry = nil
        }
        let continuous = schedule.shouldRunContinuously
        renderMetrics?.updateActivity(active: active, continuous: continuous)
        metalView.enableSetNeedsDisplay = !continuous
        metalView.isPaused = !continuous
        if active != wasActive {
            trace("active=\(active) continuous=\(continuous)")
        }
        requestDisplay(in: metalView)
    }

    private func updateDrawableSize() {
        guard let metalView = view as? MTKView, metalView.window != nil else { return }
        let backingSize: CGSize
        #if os(macOS)
        backingSize = metalView.convertToBacking(metalView.bounds.size)
        #else
        let scale = metalView.traitCollection.displayScale
        backingSize = CGSize(width: metalView.bounds.width * scale, height: metalView.bounds.height * scale)
        #endif
        let size = CGSize(width: backingSize.width.rounded(.up), height: backingSize.height.rounded(.up))
        guard size.width > 0, size.height > 0, size != metalView.drawableSize else { return }
        metalView.drawableSize = size
        trace("drawable=\(Int(size.width))x\(Int(size.height))")
    }

    private func requestDisplay(in view: MTKView) {
        guard schedule.shouldRequestDisplay, view.bounds.width > 0, view.bounds.height > 0 else { return }
        #if os(macOS)
        view.needsDisplay = true
        #else
        view.setNeedsDisplay()
        #endif
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        schedule.invalidate()
        requestDisplay(in: view)
    }

    func draw(in view: MTKView) {
        guard schedule.canDraw, view.bounds.width > 0, view.bounds.height > 0,
              hasFixture else { return }
        let frameNumber = submittedFrames + 1
        let measureFrame = renderMetrics?.wantsSample(frameNumber) == true
        let cpuStart = measureFrame ? CACurrentMediaTime() : nil
        guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable else {
            renderMetrics?.missedDrawable()
            retryMissingDrawable()
            return
        }
        guard schedule.beginFrame() else { return }

        #if os(macOS)
        if measureFrame, let renderMetrics {
            drawable.addPresentedHandler { [weak renderMetrics] drawable in
                let time = drawable.presentedTime
                Task { @MainActor in renderMetrics?.recordPresentation(frame: frameNumber, time: time) }
            }
        }
        #endif

        do {
            let finish: @Sendable (String?, Double?) -> Void = { [weak self] errorMessage, gpuSeconds in
                Task { @MainActor in
                    self?.renderMetrics?.recordCompletion(
                        frame: frameNumber, succeeded: errorMessage == nil, gpuSeconds: gpuSeconds
                    )
                    self?.frameCompleted(errorMessage: errorMessage)
                }
            }
            let completed: @Sendable (String?) -> Void = { finish($0, nil) }
            if let graphFixture {
                let frame = schedule.shouldRunContinuously ? submittedFrames : 0
                try graphFixture.draw(pass: pass, drawable: drawable, frame: frame, completed: completed)
            } else if let meshFixture {
                let frame = schedule.shouldRunContinuously ? submittedFrames : 0
                try meshFixture.draw(
                    pass: pass, drawable: drawable, frame: frame,
                    collectGPUTiming: measureFrame, completed: finish
                )
            } else if let renderer {
                try renderer.draw(pass: pass, drawable: drawable, completed: completed)
            }
            submittedFrames += 1
            if let renderMetrics {
                renderMetrics.recordSubmission(
                    frame: frameNumber, cpuSeconds: cpuStart.map { CACurrentMediaTime() - $0 },
                    width: drawable.texture.width, height: drawable.texture.height
                )
            }
            if submittedFrames <= 3 || submittedFrames.isMultiple(of: 30) {
                trace("submitted")
            }
        } catch {
            frameCompleted(errorMessage: error.localizedDescription)
        }
    }

    private func retryMissingDrawable() {
        guard drawableRetry == nil, schedule.reserveDrawableRetry() else { return }
        drawableRetry = Task { @MainActor [weak self] in
            do {
                try await Task.sleep(for: .milliseconds(16))
            } catch {
                return
            }
            guard let self else { return }
            self.drawableRetry = nil
            if let metalView = self.view as? MTKView {
                self.requestDisplay(in: metalView)
            }
        }
    }

    private func frameCompleted(errorMessage: String?) {
        schedule.finishFrame()
        guard let metalView = view as? MTKView else { return }
        guard let errorMessage else {
            requestDisplay(in: metalView)
            return
        }

        schedule.setActive(false)
        renderMetrics?.updateActivity(active: false, continuous: false)
        drawableRetry?.cancel()
        drawableRetry = nil
        metalView.isPaused = true
        metalView.delegate = nil
        renderer = nil
        meshFixture = nil
        graphFixture = nil
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.view = self.failureView(errorMessage)
        }
    }

    @objc private func selectGraphNode(_ gesture: LabSelectionGesture) {
        guard gesture.state == .ended, isPresented, let graphFixture,
              let metalView = gesture.view as? MTKView else { return }
        let bounds = metalView.bounds
        let drawable = metalView.drawableSize
        guard bounds.width > 0, bounds.height > 0, drawable.width > 0, drawable.height > 0 else { return }

        let point = gesture.location(in: metalView)
        let x = (point.x - bounds.minX) / bounds.width
        let localY = (point.y - bounds.minY) / bounds.height
        #if os(macOS)
        let y = metalView.isFlipped ? localY : 1 - localY
        #else
        let y = localY
        #endif
        guard (0...1).contains(x), (0...1).contains(y) else { return }

        do {
            let changed = try graphFixture.select(
                at: SIMD2(Float(x), Float(y)), aspectRatio: Float(drawable.width / drawable.height)
            )
            guard changed else { return }
            updateSelectionAccessibility(in: metalView, description: graphFixture.selectionDescription)
            trace("selection=\(graphFixture.selectionDescription)")
            schedule.invalidate()
            requestDisplay(in: metalView)
        } catch {
            frameCompleted(errorMessage: error.localizedDescription)
        }
    }

    private func updateSelectionAccessibility(in view: MTKView, description: String) {
        #if os(macOS)
        view.setAccessibilityValue(description)
        #else
        view.accessibilityValue = description
        #endif
    }

    private func trace(_ event: String) {
        guard traceSchedule else { return }
        let line = "FrostfieldLab \(ObjectIdentifier(self)) \(event) frames=\(submittedFrames)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    #if os(macOS)
    private func failureView(_ message: String) -> NSView {
        let background = NSView()
        let label = NSTextField(wrappingLabelWithString: "Rendering unavailable\n\n\(message)")
        label.translatesAutoresizingMaskIntoConstraints = false
        label.alignment = .center
        background.addSubview(label)

        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: background.leadingAnchor, constant: 24),
            label.trailingAnchor.constraint(equalTo: background.trailingAnchor, constant: -24),
            label.centerYAnchor.constraint(equalTo: background.centerYAnchor)
        ])
        return background
    }
    #else
    private func failureView(_ message: String) -> UIView {
        let background = UIView()
        background.backgroundColor = .systemBackground

        let label = UILabel()
        label.translatesAutoresizingMaskIntoConstraints = false
        label.font = .preferredFont(forTextStyle: .body)
        label.adjustsFontForContentSizeCategory = true
        label.numberOfLines = 0
        label.textAlignment = .center
        label.text = "Rendering unavailable\n\n\(message)"
        background.addSubview(label)

        let margins = background.layoutMarginsGuide
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: margins.leadingAnchor),
            label.trailingAnchor.constraint(equalTo: margins.trailingAnchor),
            label.centerYAnchor.constraint(equalTo: background.safeAreaLayoutGuide.centerYAnchor)
        ])
        return background
    }
    #endif
}
