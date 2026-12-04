import AVFoundation
import CoreVideo
import Foundation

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
}
