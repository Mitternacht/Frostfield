import simd

/// A CPU value for one field of a struct uniform.
public indirect enum ShaderStructLiteral: Sendable {
    case scalar(Float)
    case vector2(SIMD2<Float>)
    case vector3(SIMD3<Float>)
    case vector4(SIMD4<Float>)
    case integer(Int32)
    case boolean(Bool)
    case matrix3(simd_float3x3)
    case matrix4(simd_float4x4)
    case structure([String: ShaderStructLiteral])
}

enum ShaderStructPack {
    enum Failure: Error, CustomStringConvertible {
        case mismatch(String)

        var description: String {
            switch self {
            case .mismatch(let detail): detail
            }
        }
    }

    static func declaration(
        name: String, structure: ShaderStruct, defaults: [String: ShaderStructLiteral], structs: [ShaderStruct]
    ) throws -> ShaderUniform {
        let layout = try fields(of: structure, structs: structs)
        let columns = try pack(layout: layout, value: .structure(defaults), name: name)
        return ShaderUniform(
            name: name, type: .structure, columns: columns, structure: structure.index, layout: layout
        )
    }

    static func fields(of structure: ShaderStruct, structs: [ShaderStruct]) throws -> [ShaderUniform.Field] {
        try structure.fields.map { field in
            switch field.content {
            case .value(let type):
                guard type != .structure else { throw Failure.mismatch("Field \(field.name) needs a concrete type.") }
                return .value(name: field.name, type: type)
            case .structure(let nested):
                guard structs.indices.contains(nested) else {
                    throw Failure.mismatch("Field \(field.name) names a struct that is not declared.")
                }
                return .group(name: field.name, fields: try fields(of: structs[nested], structs: structs))
            }
        }
    }

    static func pack(layout: [ShaderUniform.Field], value: ShaderStructLiteral, name: String) throws -> [SIMD4<Float>] {
        guard case .structure(let fields) = value else {
            throw Failure.mismatch("Uniform \"\(name)\" needs a struct value.")
        }
        var columns: [SIMD4<Float>] = []
        var seen = Set<String>()
        for field in layout {
            switch field {
            case .value(let fieldName, let type):
                guard let literal = fields[fieldName] else {
                    throw Failure.mismatch("Uniform \"\(name)\" is missing field \(fieldName).")
                }
                seen.insert(fieldName)
                columns.append(contentsOf: try slots(for: literal, type: type, name: "\(name).\(fieldName)"))
            case .group(let fieldName, let nested):
                guard let literal = fields[fieldName] else {
                    throw Failure.mismatch("Uniform \"\(name)\" is missing field \(fieldName).")
                }
                seen.insert(fieldName)
                columns.append(contentsOf: try pack(layout: nested, value: literal, name: "\(name).\(fieldName)"))
            }
        }
        if fields.count != seen.count {
            throw Failure.mismatch("Uniform \"\(name)\" received a field it does not declare.")
        }
        return columns
    }

    static func slotCount(layout: [ShaderUniform.Field]) -> Int {
        layout.reduce(0) { count, field in
            switch field {
            case .value(_, let type): count + type.uniformSlotCount
            case .group(_, let nested): count + slotCount(layout: nested)
            }
        }
    }

    private static func slots(
        for literal: ShaderStructLiteral, type: MaterialGraph.ValueType, name: String
    ) throws -> [SIMD4<Float>] {
        func mismatch() -> Failure { .mismatch("Uniform field \(name) is a \(type.rawValue).") }
        switch (literal, type) {
        case (.scalar(let value), .scalar):
            guard value.isFinite else { throw Failure.mismatch("Uniform field \(name) needs a finite value.") }
            return [SIMD4(value, 0, 0, 0)]
        case (.vector2(let value), .vector2):
            guard value.x.isFinite, value.y.isFinite else { throw Failure.mismatch("Uniform field \(name) needs a finite value.") }
            return [SIMD4(value.x, value.y, 0, 0)]
        case (.vector3(let value), .vector3):
            guard value.x.isFinite, value.y.isFinite, value.z.isFinite else {
                throw Failure.mismatch("Uniform field \(name) needs a finite value.")
            }
            return [SIMD4(value, 0)]
        case (.vector4(let value), .vector4):
            guard [value.x, value.y, value.z, value.w].allSatisfy(\.isFinite) else {
                throw Failure.mismatch("Uniform field \(name) needs a finite value.")
            }
            return [value]
        case (.integer(let value), .int):
            return [SIMD4(Float(bitPattern: UInt32(bitPattern: value)), 0, 0, 0)]
        case (.boolean(let value), .bool):
            return [SIMD4(value ? 1 : 0, 0, 0, 0)]
        case (.matrix3(let value), .matrix3):
            guard value.shaderColumns.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                throw Failure.mismatch("Uniform field \(name) needs a finite value.")
            }
            return value.shaderColumns.map { SIMD4($0, 0) }
        case (.matrix4(let value), .matrix4):
            guard value.shaderColumns.allSatisfy({ [$0.x, $0.y, $0.z, $0.w].allSatisfy(\.isFinite) }) else {
                throw Failure.mismatch("Uniform field \(name) needs a finite value.")
            }
            return value.shaderColumns
        default:
            throw mismatch()
        }
    }
}
