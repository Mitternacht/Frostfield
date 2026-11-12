import Foundation
import Metal
import Testing
@testable import Frostfield

@Suite(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
struct ShaderPipelineArchiveTests {
    @Test func prepareRecordsPipelinesThatLoadOnTheNextRenderer() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let geometry = try MeshGeometry.plane()
        if ShaderPipelineArchive.isSupported {
            let emptyURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("frostfield-pipeline-empty-\(UUID().uuidString).metallib")
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("frostfield-pipeline-\(UUID().uuidString).metallib")
            defer {
                try? FileManager.default.removeItem(at: emptyURL)
                try? FileManager.default.removeItem(at: url)
            }
            let empty = try ShaderPipelineArchive.make(on: device)
            // Metal refuses to write an archive that holds no pipeline functions.
            let emptyBytes: Int
            do {
                try ShaderPipelineArchive.serialize(empty, to: emptyURL)
                emptyBytes = try fileSize(emptyURL)
            } catch ShaderPipelineArchive.Failure.serialization {
                emptyBytes = 0
            }

            let archive = try ShaderPipelineArchive.make(on: device)
            let first = try await MeshRenderer.prepare(
                device: device, colorPixelFormat: .rgba16Float, geometry: geometry, binaryArchive: archive
            )
            try ShaderPipelineArchive.serialize(archive, to: url)
            let bytes = try fileSize(url)
            #expect(bytes > emptyBytes)
            let loaded = try ShaderPipelineArchive.load(on: device, from: url)
            let second = try await MeshRenderer.prepare(
                device: device, colorPixelFormat: .rgba16Float, geometry: geometry, binaryArchive: loaded
            )
            #expect(first.colorPixelFormat == .rgba16Float)
            #expect(second.device === device)
            #expect(second.geometry.indices.count == geometry.indices.count)
        } else {
            #expect(throws: ShaderPipelineArchive.Failure.unsupported) {
                try ShaderPipelineArchive.make(on: device)
            }
            let renderer = try await MeshRenderer.prepare(
                device: device, colorPixelFormat: .rgba16Float, geometry: geometry
            )
            #expect(renderer.colorPixelFormat == .rgba16Float)
            #expect(renderer.geometry.indices.count == geometry.indices.count)
        }
    }

    private func fileSize(_ url: URL) throws -> Int {
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        return try #require(attributes[.size] as? Int)
    }
}
