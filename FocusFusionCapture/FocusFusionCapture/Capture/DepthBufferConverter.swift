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
}
