import AVFoundation
import CoreVideo
import Foundation
import simd

struct ConvertedDepthBuffers: Sendable {
    let depthData: Data
    let confidenceData: Data
    let width: Int
    let height: Int
    let confidenceSource: ConfidenceSource
    let depthQuality: String
    let depthAccuracy: String
    let isFiltered: Bool
}

enum DepthBufferConverter {
    static func convert(_ avDepthData: AVDepthData) throws -> ConvertedDepthBuffers {
        let floatDepthData: AVDepthData
        if avDepthData.depthDataType != kCVPixelFormatType_DepthFloat32 {
            floatDepthData = avDepthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        } else {
            floatDepthData = avDepthData
        }

        let pixelBuffer = floatDepthData.depthDataMap
        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_DepthFloat32 else {
            throw CaptureError.depthConversionFailed
        }

        let qualityString: String
        switch floatDepthData.depthDataQuality {
        case .high:
            qualityString = "high"
        case .low:
            qualityString = "low"
        @unknown default:
            qualityString = "low"
        }

        let accuracyString: String
        switch floatDepthData.depthDataAccuracy {
        case .absolute:
            accuracyString = "absolute"
        case .relative:
            accuracyString = "relative"
        @unknown default:
            accuracyString = "relative"
        }

        return try convertPixelBuffer(
            pixelBuffer,
            quality: floatDepthData.depthDataQuality,
            qualityString: qualityString,
            accuracyString: accuracyString,
            isFiltered: floatDepthData.isDepthDataFiltered
        )
    }

    static func convertPixelBuffer(
        _ pixelBuffer: CVPixelBuffer,
        quality: AVDepthData.Quality,
        qualityString: String,
        accuracyString: String,
        isFiltered: Bool
    ) throws -> ConvertedDepthBuffers {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else {
            throw CaptureError.depthConversionFailed
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw CaptureError.depthConversionFailed
        }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let totalPixels = width * height
        var outDepth = Data(count: totalPixels * MemoryLayout<Float32>.size)
        var outConfidence = Data(count: totalPixels)

        let validConfidenceLevel: UInt8 = (quality == .high) ? 2 : 1

        outDepth.withUnsafeMutableBytes { depthRawBuffer in
            outConfidence.withUnsafeMutableBytes { confRawBuffer in
                guard let depthDst = depthRawBuffer.baseAddress?.assumingMemoryBound(to: UInt32.self),
                      let confDst = confRawBuffer.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return
                }

                for row in 0..<height {
                    let rowPtr = baseAddress.advanced(by: row * bytesPerRow)
                        .assumingMemoryBound(to: Float32.self)
                    let rowOffset = row * width

                    for col in 0..<width {
                        let depthValue = rowPtr[col]
                        // Explicitly write IEEE-754 little-endian bit pattern.
                        depthDst[rowOffset + col] = depthValue.bitPattern.littleEndian

                        if depthValue.isFinite && depthValue > 0.0 {
                            confDst[rowOffset + col] = validConfidenceLevel
                        } else {
                            confDst[rowOffset + col] = 0
                        }
                    }
                }
            }
        }

        return ConvertedDepthBuffers(
            depthData: outDepth,
            confidenceData: outConfidence,
            width: width,
            height: height,
            confidenceSource: .depthDataQualityMapped,
            depthQuality: qualityString,
            depthAccuracy: accuracyString,
            isFiltered: isFiltered
        )
    }

    /// Rotates a converted little-endian Float32 depth buffer and UInt8 confidence buffer 90 degrees clockwise.
    static func rotate90Clockwise(_ converted: ConvertedDepthBuffers) -> ConvertedDepthBuffers {
        let srcW = converted.width
        let srcH = converted.height
        guard srcW > 0, srcH > 0 else { return converted }

        let dstW = srcH
        let dstH = srcW
        let totalPixels = dstW * dstH
        var rotatedDepth = Data(count: totalPixels * MemoryLayout<Float32>.size)
        var rotatedConf = Data(count: totalPixels)

        converted.depthData.withUnsafeBytes { srcDepthRaw in
            converted.confidenceData.withUnsafeBytes { srcConfRaw in
                rotatedDepth.withUnsafeMutableBytes { dstDepthRaw in
                    rotatedConf.withUnsafeMutableBytes { dstConfRaw in
                        guard let srcDepth = srcDepthRaw.baseAddress?.assumingMemoryBound(to: UInt32.self),
                              let srcConf = srcConfRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                              let dstDepth = dstDepthRaw.baseAddress?.assumingMemoryBound(to: UInt32.self),
                              let dstConf = dstConfRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                            return
                        }

                        for y in 0..<srcH {
                            let dstX = srcH - 1 - y
                            let srcRow = y * srcW
                            for x in 0..<srcW {
                                let srcIdx = srcRow + x
                                let dstIdx = x * dstW + dstX
                                dstDepth[dstIdx] = srcDepth[srcIdx]
                                dstConf[dstIdx] = srcConf[srcIdx]
                            }
                        }
                    }
                }
            }
        }

        return ConvertedDepthBuffers(
            depthData: rotatedDepth,
            confidenceData: rotatedConf,
            width: dstW,
            height: dstH,
            confidenceSource: converted.confidenceSource,
            depthQuality: converted.depthQuality,
            depthAccuracy: converted.depthAccuracy,
            isFiltered: converted.isFiltered
        )
    }

    /// Transforms a 3x3 camera intrinsic matrix to match a 90-degree clockwise image rotation.
    static func rotateIntrinsics90Clockwise(
        _ matrix: simd_float3x3,
        referenceWidth: Int,
        referenceHeight: Int
    ) -> simd_float3x3 {
        let fx = matrix.columns.0.x
        let fy = matrix.columns.1.y
        let cx = matrix.columns.2.x
        let cy = matrix.columns.2.y
        let rotatedCx = Float(referenceHeight) - cy
        let rotatedCy = cx
        return simd_float3x3(columns: (
            SIMD3<Float>(fy, 0, 0),
            SIMD3<Float>(0, fx, 0),
            SIMD3<Float>(rotatedCx, rotatedCy, 1)
        ))
    }

    // MARK: - Zero-Allocation Coverage Telemetry

    static func measureCoverage(
        _ avDepthData: AVDepthData,
        sampleStride: Int = 1
    ) -> LidarCoverageDiagnostics {
        measureCoverage(pixelBuffer: avDepthData.depthDataMap, sampleStride: sampleStride)
    }

    static func measureCoverage(
        _ buffers: ConvertedDepthBuffers
    ) -> LidarCoverageDiagnostics {
        measureCoverage(
            depthData: buffers.depthData,
            confidenceData: buffers.confidenceData
        )
    }

    static func measureCoverage(
        pixelBuffer: CVPixelBuffer,
        sampleStride: Int = 1
    ) -> LidarCoverageDiagnostics {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else { return .empty }

        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isDisparity: Bool
        let isFloat16: Bool
        switch format {
        case kCVPixelFormatType_DepthFloat32:
            isDisparity = false
            isFloat16 = false
        case kCVPixelFormatType_DepthFloat16:
            isDisparity = false
            isFloat16 = true
        case kCVPixelFormatType_DisparityFloat32:
            isDisparity = true
            isFloat16 = false
        case kCVPixelFormatType_DisparityFloat16:
            isDisparity = true
            isFloat16 = true
        default:
            return .empty
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return .empty
        }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let step = max(1, sampleStride)
        let sampledCols = (width + step - 1) / step
        let sampledRows = (height + step - 1) / step
        let totalCount = sampledRows * sampledCols

        return computeCoverage(totalCount: totalCount) { yield in
            for row in stride(from: 0, to: height, by: step) {
                let rowBase = baseAddress.advanced(by: row * bytesPerRow)
                if isFloat16 {
                    let rowPtr = rowBase.assumingMemoryBound(to: UInt16.self)
                    for col in stride(from: 0, to: width, by: step) {
                        let raw = floatFromFloat16Bits(rowPtr[col])
                        let meters = isDisparity ? (raw > 0 ? 1.0 / raw : .nan) : raw
                        if meters.isFinite && meters > 0.0 {
                            yield(meters)
                        }
                    }
                } else {
                    let rowPtr = rowBase.assumingMemoryBound(to: Float32.self)
                    for col in stride(from: 0, to: width, by: step) {
                        let raw = rowPtr[col]
                        let meters = isDisparity ? (raw > 0 ? 1.0 / raw : .nan) : raw
                        if meters.isFinite && meters > 0.0 {
                            yield(meters)
                        }
                    }
                }
            }
        }
    }

    static func measureCoverage(
        depths: [Float],
        confidence: [UInt8]? = nil,
        minConfidence: UInt8 = 1
    ) -> LidarCoverageDiagnostics {
        let totalCount = depths.count
        guard totalCount > 0 else { return .empty }
        let hasValidConf = confidence.map { $0.count >= totalCount } ?? false

        return computeCoverage(totalCount: totalCount) { yield in
            depths.withUnsafeBufferPointer { depthBuf in
                guard let depthPtr = depthBuf.baseAddress else { return }
                if hasValidConf, let conf = confidence {
                    conf.withUnsafeBufferPointer { confBuf in
                        guard let confPtr = confBuf.baseAddress else { return }
                        for i in 0..<totalCount {
                            if confPtr[i] >= minConfidence {
                                let d = depthPtr[i]
                                if d.isFinite && d > 0.0 {
                                    yield(d)
                                }
                            }
                        }
                    }
                } else {
                    for i in 0..<totalCount {
                        let d = depthPtr[i]
                        if d.isFinite && d > 0.0 {
                            yield(d)
                        }
                    }
                }
            }
        }
    }

    static func measureCoverage(
        depthData: Data,
        confidenceData: Data? = nil,
        minConfidence: UInt8 = 1
    ) -> LidarCoverageDiagnostics {
        let totalCount = depthData.count / MemoryLayout<Float32>.size
        guard totalCount > 0 else { return .empty }
        let hasValidConf = confidenceData.map { $0.count >= totalCount } ?? false

        return computeCoverage(totalCount: totalCount) { yield in
            depthData.withUnsafeBytes { depthRaw in
                guard let depthBase = depthRaw.baseAddress?.assumingMemoryBound(to: UInt32.self) else { return }
                if hasValidConf, let confData = confidenceData {
                    confData.withUnsafeBytes { confRaw in
                        guard let confBase = confRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                        for i in 0..<totalCount {
                            if confBase[i] >= minConfidence {
                                let d = Float32(bitPattern: UInt32(littleEndian: depthBase[i]))
                                if d.isFinite && d > 0.0 {
                                    yield(d)
                                }
                            }
                        }
                    }
                } else {
                    for i in 0..<totalCount {
                        let d = Float32(bitPattern: UInt32(littleEndian: depthBase[i]))
                        if d.isFinite && d > 0.0 {
                            yield(d)
                        }
                    }
                }
            }
        }
    }

    private static func computeCoverage(
        totalCount: Int,
        forEachValidValue: ((Float) -> Void) -> Void
    ) -> LidarCoverageDiagnostics {
        guard totalCount > 0 else { return .empty }

        var validCount = 0
        var minVal = Float.infinity
        var maxVal = -Float.infinity

        forEachValidValue { d in
            validCount += 1
            if d < minVal { minVal = d }
            if d > maxVal { maxVal = d }
        }

        guard validCount > 0, minVal.isFinite, maxVal.isFinite else {
            return LidarCoverageDiagnostics(
                validCount: 0,
                totalCount: totalCount,
                validFraction: 0.0,
                minMeters: nil,
                medianMeters: nil
            )
        }

        let fraction = Double(validCount) / Double(totalCount)
        if validCount == 1 || maxVal <= minVal {
            return LidarCoverageDiagnostics(
                validCount: validCount,
                totalCount: totalCount,
                validFraction: fraction,
                minMeters: minVal,
                medianMeters: minVal
            )
        }

        if validCount <= 128 {
            let median = withUnsafeTemporaryAllocation(of: Float.self, capacity: validCount) { buf -> Float in
                var idx = 0
                forEachValidValue { d in
                    if idx < validCount {
                        buf[idx] = d
                        idx += 1
                    }
                }
                guard idx > 0 else { return minVal }
                buf[0..<idx].sort()
                let mid = idx / 2
                if idx % 2 == 1 {
                    return buf[mid]
                }
                return 0.5 * (buf[mid - 1] + buf[mid])
            }
            return LidarCoverageDiagnostics(
                validCount: validCount,
                totalCount: totalCount,
                validFraction: fraction,
                minMeters: minVal,
                medianMeters: median
            )
        }

        let binCount = 256
        let span = Double(maxVal - minVal)
        let median = withUnsafeTemporaryAllocation(of: UInt32.self, capacity: binCount) { bins -> Float in
            bins.initialize(repeating: 0)
            let invSpan = Double(binCount) / span
            forEachValidValue { d in
                let rawIdx = Int((Double(d - minVal) * invSpan).rounded(.down))
                let binIdx = min(max(rawIdx, 0), binCount - 1)
                bins[binIdx] &+= 1
            }

            let lowRank = (validCount - 1) / 2
            let highRank = validCount / 2
            var cumulative = 0
            let binWidth = Float(span / Double(binCount))
            var lowVal: Float?
            var highVal: Float?
            for b in 0..<binCount {
                cumulative += Int(bins[b])
                let center = min(max(minVal + (Float(b) + 0.5) * binWidth, minVal), maxVal)
                if lowVal == nil && cumulative > lowRank {
                    lowVal = center
                }
                if highVal == nil && cumulative > highRank {
                    highVal = center
                    break
                }
            }
            if let lowVal, let highVal {
                return 0.5 * (lowVal + highVal)
            }
            return lowVal ?? highVal ?? maxVal
        }

        return LidarCoverageDiagnostics(
            validCount: validCount,
            totalCount: totalCount,
            validFraction: fraction,
            minMeters: minVal,
            medianMeters: median
        )
    }

    private static func floatFromFloat16Bits(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = UInt32((bits >> 10) & 0x1F)
        let mant = UInt32(bits & 0x03FF)
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            var m = mant
            var e: Int32 = -14
            while (m & 0x0400) == 0 {
                m <<= 1
                e -= 1
            }
            m &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (m << 13))
        } else if exp == 0x1F {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        } else {
            let fExp = (exp + 112) << 23
            return Float(bitPattern: sign | fExp | (mant << 13))
        }
        #endif
    }
}
