import Foundation
import Metal

/// A Metal binary archive for renderer pipelines, and the active archive while one is prepared.
public enum ShaderPipelineArchive {
    private static let key = "dev.frostfield.pipeline-archive"

    /// The archive bound on this thread while a renderer is being prepared.
    static var active: (any MTLBinaryArchive)? {
        (Thread.current.threadDictionary[key] as? [any MTLBinaryArchive])?.last
    }

    static func begin(_ archive: (any MTLBinaryArchive)?) {
        guard let archive else { return }
        var stack = Thread.current.threadDictionary[key] as? [any MTLBinaryArchive] ?? []
        stack.append(archive)
        Thread.current.threadDictionary[key] = stack
    }

    static func end(_ archive: (any MTLBinaryArchive)?) {
        guard archive != nil else { return }
        var stack = Thread.current.threadDictionary[key] as? [any MTLBinaryArchive] ?? []
        if !stack.isEmpty { stack.removeLast() }
        if stack.isEmpty {
            Thread.current.threadDictionary.removeObject(forKey: key)
        } else {
            Thread.current.threadDictionary[key] = stack
        }
    }

    public enum Failure: LocalizedError, Equatable {
        case unsupported
        case allocation
        case serialization

        public var errorDescription: String? {
            switch self {
            case .unsupported: "This Metal device has no GPU architecture for a binary archive."
            case .allocation: "Metal could not create a binary archive."
            case .serialization: "Metal could not write or read the binary archive."
            }
        }
    }

    /// Metal can store pipeline functions for this process.
    ///
    /// The iOS Simulator's device reports no GPU architecture. Calling
    /// `MTLDevice.makeBinaryArchive` there raises an internal Metal assertion,
    /// so archive creation is refused before that call.
    public static var isSupported: Bool {
        #if targetEnvironment(simulator)
        false
        #else
        true
        #endif
    }

    /// An empty archive on `device`.
    public static func make(on device: any MTLDevice) throws -> any MTLBinaryArchive {
        guard isSupported else { throw Failure.unsupported }
        guard let archive = try? device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor()) else {
            throw Failure.allocation
        }
        return archive
    }

    /// Writes the archive. The file replaces any existing one at `url`.
    public static func serialize(_ archive: any MTLBinaryArchive, to url: URL) throws {
        do {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }
            try archive.serialize(to: url)
        } catch {
            throw Failure.serialization
        }
    }

    /// Loads an archive written by ``serialize(_:to:)``.
    public static func load(on device: any MTLDevice, from url: URL) throws -> any MTLBinaryArchive {
        guard isSupported else { throw Failure.unsupported }
        let descriptor = MTLBinaryArchiveDescriptor()
        descriptor.url = url
        guard let archive = try? device.makeBinaryArchive(descriptor: descriptor) else {
            throw Failure.serialization
        }
        return archive
    }
}
