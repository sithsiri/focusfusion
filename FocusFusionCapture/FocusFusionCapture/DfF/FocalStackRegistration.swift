import Accelerate
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Vision

struct RegistrationSettings: Sendable {
    var workingWidth: Int = 640
    var workingHeight: Int = 480
    var registrationWidth: Int = 640
    var registrationHeight: Int = 480
    var minGradientEnergy: Float = 0.0020
    var maxRotationRadians: Float = 8.0 * .pi / 180.0
    var maxAnisotropy: Float = 0.06
    var minScale: Float = 0.85
    var maxScale: Float = 1.20
    var maxTranslationFraction: Float = 0.15
    var defaultBreathingSlope: Float = -0.082
}

struct FrameWarpMatrix: Sendable, Equatable {
    /// Row-major 2x3 inverse affine transform mapping reference pixel `(x, y)` to source pixel `(sx, sy)`.
    let m00: Float
    let m01: Float
    let m02: Float
    let m10: Float
    let m11: Float
    let m12: Float
    let scale: Float
    let rotationDegrees: Float
    let translationXY: (Float, Float)
    let rawMAE: Float
    let registeredMAE: Float
    let usedFallback: Bool
    let fallbackReason: String?

    static func == (lhs: FrameWarpMatrix, rhs: FrameWarpMatrix) -> Bool {
        lhs.m00 == rhs.m00 &&
        lhs.m01 == rhs.m01 &&
        lhs.m02 == rhs.m02 &&
        lhs.m10 == rhs.m10 &&
        lhs.m11 == rhs.m11 &&
        lhs.m12 == rhs.m12 &&
        lhs.usedFallback == rhs.usedFallback
    }
}

struct RegisteredLumaStack {
    let workingWidth: Int
    let workingHeight: Int
    let referenceLuma: [Float]
    let frameLumas: [[Float]]
    let lensPositions: [Float]
    let frameWarps: [FrameWarpMatrix]
    let breathingSlope: Float
    let breathingIntercept: Float

    var validWarpCount: Int {
        frameWarps.reduce(0) { $0 + ($1.usedFallback ? 0 : 1) }
    }
}

enum FocalStackRegistration {
    /// Downsamples a `kCVPixelFormatType_32BGRA` pixel buffer using Accelerate `vImage`
    /// and extracts BT.709 Float32 luminance in `[0, 1]`.
    static func downsampleBGRAPixelBufferToLuma(
        _ pixelBuffer: CVPixelBuffer,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [Float] {
        let srcWidth = CVPixelBufferGetWidth(pixelBuffer)
        let srcHeight = CVPixelBufferGetHeight(pixelBuffer)
        guard srcWidth > 0, srcHeight > 0, targetWidth > 0, targetHeight > 0 else {
            throw DffPipelineError.invalidInputFrames("Invalid dimensions \(srcWidth)x\(srcHeight) -> \(targetWidth)x\(targetHeight)")
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw DffPipelineError.invalidInputFrames("Missing CVPixelBuffer base address")
        }

        let srcBytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let dstBytesPerRow = targetWidth * 4
        var scaledBGRA = [UInt8](repeating: 0, count: dstBytesPerRow * targetHeight)

        let vImageErr: vImage_Error = scaledBGRA.withUnsafeMutableBytes { dstRaw in
            var srcBuf = vImage_Buffer(
                data: baseAddress,
                height: vImagePixelCount(srcHeight),
                width: vImagePixelCount(srcWidth),
                rowBytes: srcBytesPerRow
            )
            var dstBuf = vImage_Buffer(
                data: dstRaw.baseAddress,
                height: vImagePixelCount(targetHeight),
                width: vImagePixelCount(targetWidth),
                rowBytes: dstBytesPerRow
            )
            if srcWidth == targetWidth && srcHeight == targetHeight {
                return vImageCopyBuffer(&srcBuf, &dstBuf, 4, vImage_Flags(kvImageNoFlags))
            }
            return vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageHighQualityResampling))
        }

        guard vImageErr == kvImageNoError else {
            throw DffPipelineError.invalidInputFrames("vImageScale_ARGB8888 failed with error \(vImageErr)")
        }

        return bgraBytesToBT709Luma(scaledBGRA, pixelCount: targetWidth * targetHeight)
    }

    static func downsampleBGRAPixelBufferToLumaU8(
        _ pixelBuffer: CVPixelBuffer,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [UInt8] {
        let srcWidth = CVPixelBufferGetWidth(pixelBuffer)
        let srcHeight = CVPixelBufferGetHeight(pixelBuffer)
        guard srcWidth > 0, srcHeight > 0, targetWidth > 0, targetHeight > 0 else {
            throw DffPipelineError.invalidInputFrames("Invalid dimensions \(srcWidth)x\(srcHeight) -> \(targetWidth)x\(targetHeight)")
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw DffPipelineError.invalidInputFrames("Missing CVPixelBuffer base address")
        }

        let srcBytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let dstBytesPerRow = targetWidth * 4
        var scaledBGRA = [UInt8](repeating: 0, count: dstBytesPerRow * targetHeight)

        let vImageErr: vImage_Error = scaledBGRA.withUnsafeMutableBytes { dstRaw in
            var srcBuf = vImage_Buffer(
                data: baseAddress,
                height: vImagePixelCount(srcHeight),
                width: vImagePixelCount(srcWidth),
                rowBytes: srcBytesPerRow
            )
            var dstBuf = vImage_Buffer(
                data: dstRaw.baseAddress,
                height: vImagePixelCount(targetHeight),
                width: vImagePixelCount(targetWidth),
                rowBytes: dstBytesPerRow
            )
            if srcWidth == targetWidth && srcHeight == targetHeight {
                return vImageCopyBuffer(&srcBuf, &dstBuf, 4, vImage_Flags(kvImageNoFlags))
            }
            return vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageHighQualityResampling))
        }

        guard vImageErr == kvImageNoError else {
            throw DffPipelineError.invalidInputFrames("vImageScale_ARGB8888 failed with error \(vImageErr)")
        }

        return bgraBytesToBT709LumaU8(scaledBGRA, pixelCount: targetWidth * targetHeight)
    }

    static func downsampleCGImageToLuma(
        _ image: CGImage,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [Float] {
        let bgraBytes = try renderCGImageToBGRA(image, targetWidth: targetWidth, targetHeight: targetHeight)
        return bgraBytesToBT709Luma(bgraBytes, pixelCount: targetWidth * targetHeight)
    }

    static func downsampleCGImageToLumaU8(
        _ image: CGImage,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [UInt8] {
        let bgraBytes = try renderCGImageToBGRA(image, targetWidth: targetWidth, targetHeight: targetHeight)
        return bgraBytesToBT709LumaU8(bgraBytes, pixelCount: targetWidth * targetHeight)
    }

    static func downsampleU8ToPlanarF(
        _ lumaU8: [UInt8],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int
    ) -> [Float] {
        let srcCount = srcWidth * srcHeight
        guard srcWidth > 0, srcHeight > 0, dstWidth > 0, dstHeight > 0, lumaU8.count >= srcCount else {
            return []
        }

        let scaledU8: [UInt8]
        if srcWidth == dstWidth && srcHeight == dstHeight {
            scaledU8 = lumaU8
        } else {
            var tmp = [UInt8](repeating: 0, count: dstWidth * dstHeight)
            var mutableSrc = lumaU8
            let err = mutableSrc.withUnsafeMutableBytes { sRaw in
                tmp.withUnsafeMutableBytes { dRaw in
                    var sBuf = vImage_Buffer(
                        data: sRaw.baseAddress,
                        height: vImagePixelCount(srcHeight),
                        width: vImagePixelCount(srcWidth),
                        rowBytes: srcWidth
                    )
                    var dBuf = vImage_Buffer(
                        data: dRaw.baseAddress,
                        height: vImagePixelCount(dstHeight),
                        width: vImagePixelCount(dstWidth),
                        rowBytes: dstWidth
                    )
                    return vImageScale_Planar8(&sBuf, &dBuf, nil, vImage_Flags(kvImageHighQualityResampling))
                }
            }
            if err == kvImageNoError {
                scaledU8 = tmp
            } else {
                var srcF = [Float](repeating: 0, count: srcCount)
                lumaU8.withUnsafeBufferPointer { ptr in
                    guard let base = ptr.baseAddress else { return }
                    vDSP_vfltu8(base, 1, &srcF, 1, vDSP_Length(srcCount))
                }
                var scale: Float = 1.0 / 255.0
                vDSP_vsmul(srcF, 1, &scale, &srcF, 1, vDSP_Length(srcCount))
                return downsamplePlanarF(srcF, srcWidth: srcWidth, srcHeight: srcHeight, dstWidth: dstWidth, dstHeight: dstHeight)
            }
        }

        let dstCount = dstWidth * dstHeight
        var out = [Float](repeating: 0, count: dstCount)
        scaledU8.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            vDSP_vfltu8(base, 1, &out, 1, vDSP_Length(dstCount))
        }
        var scale: Float = 1.0 / 255.0
        vDSP_vsmul(out, 1, &scale, &out, 1, vDSP_Length(dstCount))
        return out
    }

    private static func renderCGImageToBGRA(
        _ image: CGImage,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [UInt8] {
        let srcWidth = image.width
        let srcHeight = image.height
        guard srcWidth > 0, srcHeight > 0, targetWidth > 0, targetHeight > 0 else {
            throw DffPipelineError.invalidInputFrames("Invalid CGImage dimensions \(srcWidth)x\(srcHeight)")
        }

        let dstBytesPerRow = targetWidth * 4
        var bgraBytes = [UInt8](repeating: 0, count: dstBytesPerRow * targetHeight)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

        var drew = false
        bgraBytes.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(
                data: raw.baseAddress,
                width: targetWidth,
                height: targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: dstBytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else { return }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
            drew = true
        }
        guard drew else {
            throw DffPipelineError.invalidInputFrames("Failed to draw CGImage into BGRA buffer")
        }
        return bgraBytes
    }

    static func loadCGImage(at url: URL) throws -> CGImage {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw DffPipelineError.invalidInputFrames("Failed to decode PNG at \(url.path)")
        }
        return cgImage
    }

    /// Vectorized BT.709 luminance extraction from BGRA8 (`0.2126*R + 0.7152*G + 0.0722*B`).
    static func bgraBytesToBT709Luma(_ bgra: [UInt8], pixelCount: Int) -> [Float] {
        var bPlanar = [Float](repeating: 0, count: pixelCount)
        var gPlanar = [Float](repeating: 0, count: pixelCount)
        var rPlanar = [Float](repeating: 0, count: pixelCount)
        var out = [Float](repeating: 0, count: pixelCount)

        bgra.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            vDSP_vfltu8(base, 4, &bPlanar, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(base.advanced(by: 1), 4, &gPlanar, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(base.advanced(by: 2), 4, &rPlanar, 1, vDSP_Length(pixelCount))
        }

        var wb: Float = 0.0722 / 255.0
        var wg: Float = 0.7152 / 255.0
        var wr: Float = 0.2126 / 255.0
        vDSP_vsmul(bPlanar, 1, &wb, &out, 1, vDSP_Length(pixelCount))
        vDSP_vsma(gPlanar, 1, &wg, out, 1, &out, 1, vDSP_Length(pixelCount))
        vDSP_vsma(rPlanar, 1, &wr, out, 1, &out, 1, vDSP_Length(pixelCount))
        return out
    }

    /// Vectorized BT.709 UInt8 luminance extraction from BGRA8 (`[0, 255]`).
    static func bgraBytesToBT709LumaU8(_ bgra: [UInt8], pixelCount: Int) -> [UInt8] {
        var bPlanar = [Float](repeating: 0, count: pixelCount)
        var gPlanar = [Float](repeating: 0, count: pixelCount)
        var rPlanar = [Float](repeating: 0, count: pixelCount)
        var lumaF = [Float](repeating: 0, count: pixelCount)
        var out = [UInt8](repeating: 0, count: pixelCount)

        bgra.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            vDSP_vfltu8(base, 4, &bPlanar, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(base.advanced(by: 1), 4, &gPlanar, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(base.advanced(by: 2), 4, &rPlanar, 1, vDSP_Length(pixelCount))
        }

        var wb: Float = 0.0722
        var wg: Float = 0.7152
        var wr: Float = 0.2126
        vDSP_vsmul(bPlanar, 1, &wb, &lumaF, 1, vDSP_Length(pixelCount))
        vDSP_vsma(gPlanar, 1, &wg, lumaF, 1, &lumaF, 1, vDSP_Length(pixelCount))
        vDSP_vsma(rPlanar, 1, &wr, lumaF, 1, &lumaF, 1, vDSP_Length(pixelCount))

        var lo: Float = 0
        var hi: Float = 255
        vDSP_vclip(lumaF, 1, &lo, &hi, &lumaF, 1, vDSP_Length(pixelCount))
        vDSP_vfixru8(lumaF, 1, &out, 1, vDSP_Length(pixelCount))
        return out
    }

    /// Computes affine+scale inverse warps (reference -> source) using a focus-breathing
    /// scale prior combined with Vision registration and low-texture fallbacks.
    static func estimateStackWarps(
        referenceLuma: [Float],
        frameLumas: [[Float]],
        lensPositions: [Float],
        width: Int,
        height: Int,
        breathingPrior: (slope: Float, intercept: Float)? = nil,
        settings: RegistrationSettings = RegistrationSettings()
    ) throws -> RegisteredLumaStack {
        guard frameLumas.count == lensPositions.count, !frameLumas.isEmpty else {
            throw DffPipelineError.invalidInputFrames("Mismatched frame count and lensPositions")
        }

        // Sort ascending by lensPosition for monotonic 3D cost volume
        let sortedIndices = lensPositions.indices.sorted { lensPositions[$0] < lensPositions[$1] }
        let sortedLumas = sortedIndices.map { frameLumas[$0] }
        let sortedLens = sortedIndices.map { lensPositions[$0] }

        let regIsPortrait = height > width
        let settingsIsPortrait = settings.registrationHeight > settings.registrationWidth
        let orientedCapW = (regIsPortrait != settingsIsPortrait) ? settings.registrationHeight : settings.registrationWidth
        let orientedCapH = (regIsPortrait != settingsIsPortrait) ? settings.registrationWidth : settings.registrationHeight
        let regW = min(width, orientedCapW)
        let regH = min(height, orientedCapH)
        let useDownsampledReg = (regW < width || regH < height)
        let scaleUpX = Float(width) / Float(regW)
        let scaleUpY = Float(height) / Float(regH)

        let cxReg = Float(regW - 1) * 0.5
        let cyReg = Float(regH - 1) * 0.5
        let cxWork = Float(width - 1) * 0.5
        let cyWork = Float(height - 1) * 0.5

        let slope = breathingPrior?.slope ?? settings.defaultBreathingSlope
        let medianLens = sortedLens[sortedLens.count / 2]
        let intercept = breathingPrior?.intercept ?? (1.0 - slope * medianLens)

        let refReg: [Float] = useDownsampledReg
            ? downsamplePlanarF(referenceLuma, srcWidth: width, srcHeight: height, dstWidth: regW, dstHeight: regH)
            : referenceLuma
        let refGrad = meanGradientMagnitude(refReg, width: regW, height: regH)
        let refCI = makeGrayscaleCIImage(from: refReg, width: regW, height: regH)
        let lkPyramid = SimilarityLKPyramid(reference: refReg, width: regW, height: regH)

        var candidateWarps: [(Float, Float, Float, Float, Float, Float)] = []
        candidateWarps.reserveCapacity(sortedLumas.count)
        var rawMAEs: [Float] = []
        rawMAEs.reserveCapacity(sortedLumas.count)
        var regMAEs: [Float] = []
        regMAEs.reserveCapacity(sortedLumas.count)
        var validFlags: [Bool] = []
        validFlags.reserveCapacity(sortedLumas.count)
        var fallbackReasons: [String?] = []
        fallbackReasons.reserveCapacity(sortedLumas.count)
        var srcRegCache: [[Float]] = []
        srcRegCache.reserveCapacity(sortedLumas.count)

        for idx in sortedLumas.indices {
            let srcWork = sortedLumas[idx]
            let srcReg: [Float] = useDownsampledReg
                ? downsamplePlanarF(srcWork, srcWidth: width, srcHeight: height, dstWidth: regW, dstHeight: regH)
                : srcWork
            srcRegCache.append(srcReg)

            let u = sortedLens[idx]
            let priorScale = min(max(slope * u + intercept, settings.minScale), settings.maxScale)
            let fallbackReg = centerScaleWarp(scale: priorScale, cx: cxReg, cy: cyReg)
            let rawMAE = meanAbsoluteError(refReg, srcReg)
            let fallbackMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: fallbackReg, width: regW, height: regH)
            rawMAEs.append(rawMAE)

            let srcGrad = meanGradientMagnitude(srcReg, width: regW, height: regH)
            if srcGrad < settings.minGradientEnergy || refGrad < settings.minGradientEnergy {
                candidateWarps.append(fallbackReg)
                regMAEs.append(fallbackMAE)
                validFlags.append(false)
                fallbackReasons.append(String(format: "low texture (grad=%.5f)", srcGrad))
                continue
            }

            var bestWarp = fallbackReg
            var bestMAE = fallbackMAE
            var usedFallback = true
            var reason: String? = "registration did not improve over prior"

            // 1. Primary solver: fast Accelerate inverse-compositional 4-DOF similarity Lucas-Kanade pyramid
            if let lkWarp = lkPyramid.align(source: srcReg, initWarp: fallbackReg),
               validateAffine(lkWarp, cx: cxReg, cy: cyReg, width: regW, height: regH, settings: settings) == nil {
                let lkMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: lkWarp, width: regW, height: regH)
                if lkMAE <= min(rawMAE, fallbackMAE) * 1.02 {
                    bestWarp = lkWarp
                    bestMAE = lkMAE
                    usedFallback = false
                    reason = nil
                }
            }

            // 2. Fallback / refinement check with Vision only if LK did not produce a valid improvement
            if usedFallback {
                let preScaledSrc = warpLumaAccelerate(srcReg, warp: fallbackReg, width: regW, height: regH)
                let preCI = makeGrayscaleCIImage(from: preScaledSrc, width: regW, height: regH)

                if let deltaTransform = estimateVisionAffineTransform(reference: refCI, floating: preCI, width: regW, height: regH) {
                    let composed = composeInverseWarps(prior: fallbackReg, visionResidualInverse: deltaTransform)
                    if let validationError = validateAffine(composed, cx: cxReg, cy: cyReg, width: regW, height: regH, settings: settings) {
                        if usedFallback { reason = validationError }
                    } else {
                        let candidateMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: composed, width: regW, height: regH)
                        if candidateMAE < bestMAE && candidateMAE <= rawMAE * 1.02 {
                            bestWarp = composed
                            bestMAE = candidateMAE
                            usedFallback = false
                            reason = nil
                        }
                    }
                }

                if usedFallback, let transDelta = estimateVisionTranslationTransform(reference: refCI, floating: preCI, width: regW, height: regH) {
                    let composed = composeInverseWarps(prior: fallbackReg, visionResidualInverse: transDelta)
                    if validateAffine(composed, cx: cxReg, cy: cyReg, width: regW, height: regH, settings: settings) == nil {
                        let candidateMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: composed, width: regW, height: regH)
                        if candidateMAE < bestMAE && candidateMAE <= rawMAE * 1.02 {
                            bestWarp = composed
                            bestMAE = candidateMAE
                            usedFallback = false
                            reason = nil
                        }
                    }
                }
            }

            candidateWarps.append(bestWarp)
            regMAEs.append(bestMAE)
            validFlags.append(!usedFallback)
            fallbackReasons.append(reason)
        }

        // Re-anchor / fit breathing model across valid frames (matching Python _fit_breathing_model)
        let candidateScales = candidateWarps.map { m in
            sqrt(max(m.0 * m.4 - m.1 * m.3, 1e-12))
        }
        let (fittedSlope, fittedIntercept) = fitBreathingModel(
            lensPositions: sortedLens,
            scales: candidateScales,
            validMask: validFlags,
            defaultSlope: slope,
            fallbackIntercept: intercept
        )

        var warps: [FrameWarpMatrix] = []
        warps.reserveCapacity(sortedLumas.count)
        for idx in sortedLumas.indices {
            var chosenReg = candidateWarps[idx]
            var finalMAE = regMAEs[idx]
            let usedFallback = !validFlags[idx]
            if usedFallback {
                let u = sortedLens[idx]
                let reanchoredScale = min(max(fittedSlope * u + fittedIntercept, settings.minScale), settings.maxScale)
                chosenReg = centerScaleWarp(scale: reanchoredScale, cx: cxReg, cy: cyReg)
                finalMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcRegCache[idx], warp: chosenReg, width: regW, height: regH)
            }

            // Scale translation from registration grid back to working resolution
            let chosenWork = (
                chosenReg.0,
                chosenReg.1 * (scaleUpX / scaleUpY),
                chosenReg.2 * scaleUpX,
                chosenReg.3 * (scaleUpY / scaleUpX),
                chosenReg.4,
                chosenReg.5 * scaleUpY
            )
            warps.append(
                makeFrameWarpMatrix(
                    warp: chosenWork,
                    cx: cxWork,
                    cy: cyWork,
                    rawMAE: rawMAEs[idx],
                    registeredMAE: finalMAE,
                    usedFallback: usedFallback,
                    fallbackReason: fallbackReasons[idx]
                )
            )
        }

        return RegisteredLumaStack(
            workingWidth: width,
            workingHeight: height,
            referenceLuma: referenceLuma,
            frameLumas: sortedLumas,
            lensPositions: sortedLens,
            frameWarps: warps,
            breathingSlope: fittedSlope,
            breathingIntercept: fittedIntercept
        )
    }

    static func fitBreathingModel(
        lensPositions: [Float],
        frameWarps: [FrameWarpMatrix],
        defaultSlope: Float = -0.082
    ) -> (slope: Float, intercept: Float) {
        let count = min(lensPositions.count, frameWarps.count)
        let uSlice = Array(lensPositions.prefix(count))
        let scales = frameWarps.prefix(count).map(\.scale)
        let validMask = frameWarps.prefix(count).map { !$0.usedFallback }
        return fitBreathingModel(
            lensPositions: uSlice,
            scales: scales,
            validMask: validMask,
            defaultSlope: defaultSlope
        )
    }

    static func fitBreathingModel(
        lensPositions: [Float],
        scales: [Float],
        validMask: [Bool],
        defaultSlope: Float,
        fallbackIntercept: Float? = nil
    ) -> (slope: Float, intercept: Float) {
        let validIndices = validMask.indices.filter { validMask[$0] && $0 < lensPositions.count && $0 < scales.count }
        if validIndices.count >= 3 {
            let us = validIndices.map { Double(lensPositions[$0]) }
            let ss = validIndices.map { Double(scales[$0]) }
            if let uMin = us.min(), let uMax = us.max(), (uMax - uMin) > 1e-3 {
                let n = Double(us.count)
                let meanU = us.reduce(0, +) / n
                let meanS = ss.reduce(0, +) / n
                var num = 0.0
                var den = 0.0
                for i in us.indices {
                    let du = us[i] - meanU
                    num += du * (ss[i] - meanS)
                    den += du * du
                }
                if den > 1e-12 {
                    let sFit = num / den
                    let iFit = meanS - sFit * meanU
                    if sFit >= -0.25 && sFit <= 0.10 {
                        return (Float(sFit), Float(iFit))
                    }
                }
            }
        }
        if !validIndices.isEmpty {
            let u0 = medianValue(validIndices.map { lensPositions[$0] })
            let s0 = medianValue(validIndices.map { scales[$0] })
            return (defaultSlope, s0 - defaultSlope * u0)
        }
        let uMid = lensPositions.isEmpty ? 0.5 : medianValue(lensPositions)
        return (defaultSlope, fallbackIntercept ?? (1.0 - defaultSlope * uMid))
    }

    private static func medianValue(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 {
            return sorted[mid]
        }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    // MARK: - Vision Helpers

    /// Converts Vision's bottom-left pixel transform (`p_ref_bl = T * p_float_bl`) into
    /// top-left inverse warp (`p_float_tl = M_inv * p_ref_tl`).
    private static func visionTransformToTopLeftInverse(
        _ alignmentTransform: CGAffineTransform,
        width: Int,
        height: Int
    ) -> (Float, Float, Float, Float, Float, Float)? {
        // Check invertibility
        let det = alignmentTransform.a * alignmentTransform.d - alignmentTransform.b * alignmentTransform.c
        guard abs(det) > 1e-6 else { return nil }

        // Top-left <-> Bottom-left flip matrix F: x' = x, y' = (H - 1) - y
        let hMinus1 = CGFloat(height - 1)
        let flip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: hMinus1)
        // T_tl = F * T_bl * F  (since F^-1 == F)
        let tTL = flip.concatenating(alignmentTransform).concatenating(flip)
        let invTL = tTL.inverted()

        // CGAffineTransform applies row vector [x y 1] * [a b 0; c d 0; tx ty 1]
        // So x' = a*x + c*y + tx, y' = b*x + d*y + ty
        return (
            Float(invTL.a), Float(invTL.c), Float(invTL.tx),
            Float(invTL.b), Float(invTL.d), Float(invTL.ty)
        )
    }

    private static func estimateVisionAffineTransform(
        reference: CIImage,
        floating: CIImage,
        width: Int,
        height: Int
    ) -> (Float, Float, Float, Float, Float, Float)? {
        let request = VNHomographicImageRegistrationRequest(targetedCIImage: floating)
        let handler = VNImageRequestHandler(ciImage: reference, options: [:])
        do {
            try handler.perform([request])
            guard let obs = request.results?.first as? VNImageHomographicAlignmentObservation else {
                return nil
            }
            // obs.warpTransform is column-major simd_float3x3 mapping floating -> reference in bottom-left pixel coords
            let m = obs.warpTransform
            let w = m.columns.2.z
            guard w.isFinite, abs(w) > 1e-4 else { return nil }
            let invW = 1.0 / w
            // Reject strong perspective tilt (last row normalized should be near [0, 0, 1])
            if abs(m.columns.0.z * invW) > 1e-3 || abs(m.columns.1.z * invW) > 1e-3 || abs(w - 1.0) > 2e-2 {
                return nil
            }
            let aff = CGAffineTransform(
                a: CGFloat(m.columns.0.x * invW),
                b: CGFloat(m.columns.0.y * invW),
                c: CGFloat(m.columns.1.x * invW),
                d: CGFloat(m.columns.1.y * invW),
                tx: CGFloat(m.columns.2.x * invW),
                ty: CGFloat(m.columns.2.y * invW)
            )
            return visionTransformToTopLeftInverse(aff, width: width, height: height)
        } catch {
            return nil
        }
    }

    private static func estimateVisionTranslationTransform(
        reference: CIImage,
        floating: CIImage,
        width: Int,
        height: Int
    ) -> (Float, Float, Float, Float, Float, Float)? {
        let request = VNTranslationalImageRegistrationRequest(targetedCIImage: floating)
        let handler = VNImageRequestHandler(ciImage: reference, options: [:])
        do {
            try handler.perform([request])
            guard let obs = request.results?.first as? VNImageTranslationAlignmentObservation else {
                return nil
            }
            return visionTransformToTopLeftInverse(obs.alignmentTransform, width: width, height: height)
        } catch {
            return nil
        }
    }

    // MARK: - Math & Image Helpers

    private static func centerScaleWarp(scale: Float, cx: Float, cy: Float) -> (Float, Float, Float, Float, Float, Float) {
        (scale, 0, (1 - scale) * cx, 0, scale, (1 - scale) * cy)
    }

    private static func composeInverseWarps(
        prior p: (Float, Float, Float, Float, Float, Float),
        visionResidualInverse v: (Float, Float, Float, Float, Float, Float)
    ) -> (Float, Float, Float, Float, Float, Float) {
        // Compute P * V in 2x3 affine homogeneous form
        let m00 = p.0 * v.0 + p.1 * v.3
        let m01 = p.0 * v.1 + p.1 * v.4
        let m02 = p.0 * v.2 + p.1 * v.5 + p.2
        let m10 = p.3 * v.0 + p.4 * v.3
        let m11 = p.3 * v.1 + p.4 * v.4
        let m12 = p.3 * v.2 + p.4 * v.5 + p.5
        return (m00, m01, m02, m10, m11, m12)
    }

    private static func validateAffine(
        _ m: (Float, Float, Float, Float, Float, Float),
        cx: Float,
        cy: Float,
        width: Int,
        height: Int,
        settings: RegistrationSettings
    ) -> String? {
        let vals = [m.0, m.1, m.2, m.3, m.4, m.5]
        guard vals.allSatisfy(\.isFinite) else { return "non-finite warp" }

        let det = m.0 * m.4 - m.1 * m.3
        guard det > 0 else { return "negative determinant" }
        let scale = sqrt(det)
        guard scale >= settings.minScale && scale <= settings.maxScale else {
            return String(format: "scale out of range (%.3f)", scale)
        }

        // Check singular-value anisotropy for 2x2 matrix A = [m00, m01; m10, m11]
        let normA = m.0 * m.0 + m.1 * m.1 + m.3 * m.3 + m.4 * m.4
        let disc = sqrt(max(normA * normA - 4 * det * det, 0))
        let sMax = sqrt(max(0.5 * (normA + disc), 0))
        let sMin = sqrt(max(0.5 * (normA - disc), 1e-12))
        let anisotropy = abs(sMax / sMin - 1.0)
        guard anisotropy <= settings.maxAnisotropy else {
            return String(format: "excessive shear (%.3f)", anisotropy)
        }

        let rot = abs(atan2(m.3, m.0))
        guard rot <= settings.maxRotationRadians else {
            return String(format: "excessive rotation (%.2f rad)", rot)
        }

        let txCtr = m.0 * cx + m.1 * cy + m.2 - cx
        let tyCtr = m.3 * cx + m.4 * cy + m.5 - cy
        let maxT = settings.maxTranslationFraction * Float(max(width, height))
        guard abs(txCtr) <= maxT && abs(tyCtr) <= maxT else {
            return String(format: "excessive translation (%.1f, %.1f)", txCtr, tyCtr)
        }
        return nil
    }

    private static func makeFrameWarpMatrix(
        warp m: (Float, Float, Float, Float, Float, Float),
        cx: Float,
        cy: Float,
        rawMAE: Float,
        registeredMAE: Float,
        usedFallback: Bool,
        fallbackReason: String?
    ) -> FrameWarpMatrix {
        let det = max(m.0 * m.4 - m.1 * m.3, 1e-12)
        let scale = sqrt(det)
        let rotDeg = atan2(m.3, m.0) * 180.0 / .pi
        let tx = m.0 * cx + m.1 * cy + m.2 - cx
        let ty = m.3 * cx + m.4 * cy + m.5 - cy
        return FrameWarpMatrix(
            m00: m.0, m01: m.1, m02: m.2,
            m10: m.3, m11: m.4, m12: m.5,
            scale: scale,
            rotationDegrees: rotDeg,
            translationXY: (tx, ty),
            rawMAE: rawMAE,
            registeredMAE: registeredMAE,
            usedFallback: usedFallback,
            fallbackReason: fallbackReason
        )
    }

    private static func makeGrayscaleCIImage(from luma: [Float], width: Int, height: Int) -> CIImage {
        let data = luma.withUnsafeBufferPointer { Data(buffer: $0) }
        return CIImage(
            bitmapData: data,
            bytesPerRow: width * MemoryLayout<Float>.size,
            size: CGSize(width: width, height: height),
            format: .Rf,
            colorSpace: CGColorSpaceCreateDeviceGray()
        )
    }

    private static func meanGradientMagnitude(_ img: [Float], width: Int, height: Int) -> Float {
        guard width >= 3, height >= 3 else { return 0 }
        let interiorRows = height - 2
        let n = interiorRows * width
        var gx = [Float](repeating: 0, count: n)
        var gy = [Float](repeating: 0, count: n)
        var mag = [Float](repeating: 0, count: n)

        img.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            // Central horizontal difference: img[y, x+1] - img[y, x-1]
            let centerOffset = width
            vDSP_vsub(
                base.advanced(by: centerOffset - 1), 1,
                base.advanced(by: centerOffset + 1), 1,
                &gx, 1,
                vDSP_Length(n - 2)
            )
            // Central vertical difference: img[y+1, x] - img[y-1, x]
            vDSP_vsub(
                base, 1,
                base.advanced(by: 2 * width), 1,
                &gy, 1,
                vDSP_Length(n)
            )
        }
        vDSP_vdist(gx, 1, gy, 1, &mag, 1, vDSP_Length(n))
        var mean: Float = 0
        vDSP_meanv(mag, 1, &mean, vDSP_Length(n))
        return mean * 0.5
    }

    private static func meanAbsoluteError(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var diff = [Float](repeating: 0, count: a.count)
        vDSP_vsub(b, 1, a, 1, &diff, 1, vDSP_Length(a.count))
        var absDiff = [Float](repeating: 0, count: a.count)
        vDSP_vabs(diff, 1, &absDiff, 1, vDSP_Length(a.count))
        var mean: Float = 0
        vDSP_meanv(absDiff, 1, &mean, vDSP_Length(a.count))
        return mean
    }

    static func downsamplePlanarF(
        _ src: [Float],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: dstWidth * dstHeight)
        var mutableSrc = src
        mutableSrc.withUnsafeMutableBytes { sRaw in
            out.withUnsafeMutableBytes { dRaw in
                var sBuf = vImage_Buffer(
                    data: sRaw.baseAddress,
                    height: vImagePixelCount(srcHeight),
                    width: vImagePixelCount(srcWidth),
                    rowBytes: srcWidth * MemoryLayout<Float>.size
                )
                var dBuf = vImage_Buffer(
                    data: dRaw.baseAddress,
                    height: vImagePixelCount(dstHeight),
                    width: vImagePixelCount(dstWidth),
                    rowBytes: dstWidth * MemoryLayout<Float>.size
                )
                _ = vImageScale_PlanarF(&sBuf, &dBuf, nil, vImage_Flags(kvImageNoFlags))
            }
        }
        return out
    }

    static func warpLumaAccelerate(
        _ src: [Float],
        warp m: (Float, Float, Float, Float, Float, Float),
        width: Int,
        height: Int
    ) -> [Float] {
        // vImageAffineWarp_PlanarF uses forward transform (src -> dst) in bottom-left origin coordinates.
        // First invert our top-left inverse warp (dst -> src) to get top-left forward transform:
        let det = m.0 * m.4 - m.1 * m.3
        guard abs(det) > 1e-8 else { return src }
        let invDet = 1.0 / det
        let aTL = m.4 * invDet
        let cTL = -m.1 * invDet
        let txTL = -(aTL * m.2 + cTL * m.5)
        let bTL = -m.3 * invDet
        let dTL = m.0 * invDet
        let tyTL = -(bTL * m.2 + dTL * m.5)

        // Convert top-left forward transform to bottom-left vImage_AffineTransform:
        let hM1 = Float(height - 1)
        var transform = vImage_AffineTransform(
            a: aTL,
            b: -bTL,
            c: -cTL,
            d: dTL,
            tx: txTL + cTL * hM1,
            ty: hM1 * (1.0 - dTL) - tyTL
        )
        var out = [Float](repeating: 0, count: width * height)
        var mutableSrc = src
        let err = mutableSrc.withUnsafeMutableBytes { sRaw in
            out.withUnsafeMutableBytes { dRaw in
                var sBuf = vImage_Buffer(
                    data: sRaw.baseAddress,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: width * MemoryLayout<Float>.size
                )
                var dBuf = vImage_Buffer(
                    data: dRaw.baseAddress,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: width * MemoryLayout<Float>.size
                )
                return vImageAffineWarp_PlanarF(
                    &sBuf,
                    &dBuf,
                    nil,
                    &transform,
                    0.5,
                    vImage_Flags(kvImageEdgeExtend)
                )
            }
        }
        if err != kvImageNoError {
            return warpLumaCPU(src, warp: m, width: width, height: height)
        }
        return out
    }

    static func warpLumaCPU(
        _ src: [Float],
        warp m: (Float, Float, Float, Float, Float, Float),
        width: Int,
        height: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            let fy = Float(y)
            let row = y * width
            for x in 0..<width {
                let fx = Float(x)
                let sx = min(max(m.0 * fx + m.1 * fy + m.2, 0), Float(width - 1))
                let sy = min(max(m.3 * fx + m.4 * fy + m.5, 0), Float(height - 1))
                let x0 = Int(floor(sx))
                let y0 = Int(floor(sy))
                let x1 = min(x0 + 1, width - 1)
                let y1 = min(y0 + 1, height - 1)
                let wx = sx - Float(x0)
                let wy = sy - Float(y0)
                let v00 = src[y0 * width + x0]
                let v10 = src[y0 * width + x1]
                let v01 = src[y1 * width + x0]
                let v11 = src[y1 * width + x1]
                let top = v00 + wx * (v10 - v00)
                let bot = v01 + wx * (v11 - v01)
                out[row + x] = top + wy * (bot - top)
            }
        }
        return out
    }

    private static func evalWarpedMAE(
        referenceLuma: [Float],
        srcLuma: [Float],
        warp: (Float, Float, Float, Float, Float, Float),
        width: Int,
        height: Int
    ) -> Float {
        let warped = warpLumaAccelerate(srcLuma, warp: warp, width: width, height: height)
        return meanAbsoluteError(referenceLuma, warped)
    }

    private static func smooth3x3(_ src: [Float], width: Int, height: Int) -> [Float] {
        guard width >= 3, height >= 3 else { return src }
        let count = width * height
        var horiz = [Float](repeating: 0, count: count)
        var out = [Float](repeating: 0, count: count)
        for y in 0..<height {
            let row = y * width
            horiz[row] = 0.75 * src[row] + 0.25 * src[row + 1]
            for x in 1..<(width - 1) {
                horiz[row + x] = 0.25 * src[row + x - 1] + 0.5 * src[row + x] + 0.25 * src[row + x + 1]
            }
            horiz[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1]
        }
        for y in 0..<height {
            let ym = max(0, y - 1) * width
            let y0 = y * width
            let yp = min(height - 1, y + 1) * width
            for x in 0..<width {
                out[y0 + x] = 0.25 * horiz[ym + x] + 0.5 * horiz[y0 + x] + 0.25 * horiz[yp + x]
            }
        }
        return out
    }
}

/// Fast Accelerate/vDSP inverse-compositional 4-DOF similarity (dx, dy, dScale, dTheta)
/// coarse-to-fine Lucas-Kanade pyramid for cross-focus focal stack registration.
private final class SimilarityLKPyramid {
    private struct Level {
        let width: Int
        let height: Int
        let cx: Float
        let cy: Float
        let ref: [Float]
        let j0: [Float]
        let j1: [Float]
        let j2: [Float]
        let j3: [Float]
        let invH: [Double] // 4x4 row-major inverse Hessian
        let maxIterations: Int
    }

    private let levels: [Level]

    init(reference: [Float], width: Int, height: Int) {
        var built: [Level] = []
        var curW = width
        var curH = height
        var curRef = Self.gaussianBlur1D2D(reference, width: width, height: height)

        let maxLevels = (min(width, height) >= 160) ? 3 : ((min(width, height) >= 60) ? 2 : 1)
        for lvlIdx in 0..<maxLevels {
            if lvlIdx > 0 {
                let nextW = max(16, curW / 2)
                let nextH = max(16, curH / 2)
                curRef = FocalStackRegistration.downsamplePlanarF(curRef, srcWidth: curW, srcHeight: curH, dstWidth: nextW, dstHeight: nextH)
                curW = nextW
                curH = nextH
            }
            let iters = (lvlIdx == maxLevels - 1) ? 14 : ((lvlIdx == 0) ? 6 : 10)
            if let lvl = Self.buildLevel(ref: curRef, width: curW, height: curH, maxIterations: iters) {
                built.append(lvl)
            }
        }
        // Store coarse -> fine order
        self.levels = built.reversed()
    }

    func align(
        source: [Float],
        initWarp: (Float, Float, Float, Float, Float, Float)
    ) -> (Float, Float, Float, Float, Float, Float)? {
        guard !levels.isEmpty, let finest = levels.last else { return nil }
        let srcFine = Self.gaussianBlur1D2D(source, width: finest.width, height: finest.height)

        var srcPyr: [[Float]] = []
        srcPyr.reserveCapacity(levels.count)
        // Build fine -> coarse then reverse to match `levels`
        var curSrc = srcFine
        var curW = finest.width
        var curH = finest.height
        for (i, lvl) in levels.reversed().enumerated() {
            if i > 0 {
                curSrc = FocalStackRegistration.downsamplePlanarF(curSrc, srcWidth: curW, srcHeight: curH, dstWidth: lvl.width, dstHeight: lvl.height)
                curW = lvl.width
                curH = lvl.height
            }
            srcPyr.append(curSrc)
        }
        let coarseToFineSrc = Array(srcPyr.reversed())

        // Scale initWarp down from finest level to coarsest level
        let coarsest = levels[0]
        var warp = Self.scaleWarp(
            initWarp,
            fromWidth: finest.width,
            fromHeight: finest.height,
            toWidth: coarsest.width,
            toHeight: coarsest.height
        )

        var e = [Float]()
        for (lvlIdx, lvl) in levels.enumerated() {
            let n = lvl.width * lvl.height
            if e.count != n {
                e = [Float](repeating: 0, count: n)
            }
            let srcImg = coarseToFineSrc[lvlIdx]

            for _ in 0..<lvl.maxIterations {
                let warped = FocalStackRegistration.warpLumaAccelerate(srcImg, warp: warp, width: lvl.width, height: lvl.height)
                // e = warped - ref (zero-mean adjusted for mild illumination drift)
                vDSP_vsub(lvl.ref, 1, warped, 1, &e, 1, vDSP_Length(n))
                var meanE: Float = 0
                vDSP_meanv(e, 1, &meanE, vDSP_Length(n))
                var negMean = -meanE
                vDSP_vsadd(e, 1, &negMean, &e, 1, vDSP_Length(n))

                var b0: Float = 0
                var b1: Float = 0
                var b2: Float = 0
                var b3: Float = 0
                vDSP_dotpr(lvl.j0, 1, e, 1, &b0, vDSP_Length(n))
                vDSP_dotpr(lvl.j1, 1, e, 1, &b1, vDSP_Length(n))
                vDSP_dotpr(lvl.j2, 1, e, 1, &b2, vDSP_Length(n))
                vDSP_dotpr(lvl.j3, 1, e, 1, &b3, vDSP_Length(n))

                let invH = lvl.invH
                let dtx = Float(invH[0] * Double(b0) + invH[1] * Double(b1) + invH[2] * Double(b2) + invH[3] * Double(b3))
                let dty = Float(invH[4] * Double(b0) + invH[5] * Double(b1) + invH[6] * Double(b2) + invH[7] * Double(b3))
                let ds = Float(invH[8] * Double(b0) + invH[9] * Double(b1) + invH[10] * Double(b2) + invH[11] * Double(b3))
                let dtheta = Float(invH[12] * Double(b0) + invH[13] * Double(b1) + invH[14] * Double(b2) + invH[15] * Double(b3))

                guard dtx.isFinite, dty.isFinite, ds.isFinite, dtheta.isFinite else { break }
                // Guard against unstable steps
                if abs(dtx) > Float(lvl.width) * 0.15 || abs(dty) > Float(lvl.height) * 0.15 || abs(ds) > 0.15 || abs(dtheta) > 0.20 {
                    break
                }

                // Inverse incremental similarity W(dp)^-1 composed as W <- W * W(dp)^-1
                let invScale = 1.0 / max(1.0 + ds, 0.5)
                let c = cos(-dtheta)
                let s = sin(-dtheta)
                let a = invScale * c
                let b = -invScale * s
                let cM = invScale * s
                let dM = invScale * c
                let txInv = lvl.cx - a * (lvl.cx + dtx) - b * (lvl.cy + dty)
                let tyInv = lvl.cy - cM * (lvl.cx + dtx) - dM * (lvl.cy + dty)

                warp = (
                    warp.0 * a + warp.1 * cM,
                    warp.0 * b + warp.1 * dM,
                    warp.0 * txInv + warp.1 * tyInv + warp.2,
                    warp.3 * a + warp.4 * cM,
                    warp.3 * b + warp.4 * dM,
                    warp.3 * txInv + warp.4 * tyInv + warp.5
                )

                if abs(dtx) < 0.02 && abs(dty) < 0.02 && abs(ds) < 1e-4 && abs(dtheta) < 1e-4 {
                    break
                }
            }

            if lvlIdx + 1 < levels.count {
                let nextLvl = levels[lvlIdx + 1]
                warp = Self.scaleWarp(
                    warp,
                    fromWidth: lvl.width,
                    fromHeight: lvl.height,
                    toWidth: nextLvl.width,
                    toHeight: nextLvl.height
                )
            }
        }
        return warp
    }

    private static func scaleWarp(
        _ m: (Float, Float, Float, Float, Float, Float),
        fromWidth: Int,
        fromHeight: Int,
        toWidth: Int,
        toHeight: Int
    ) -> (Float, Float, Float, Float, Float, Float) {
        let sx = Float(toWidth) / Float(max(fromWidth, 1))
        let sy = Float(toHeight) / Float(max(fromHeight, 1))
        return (
            m.0,
            m.1 * (sx / sy),
            m.2 * sx,
            m.3 * (sy / sx),
            m.4,
            m.5 * sy
        )
    }

    private static func gaussianBlur1D2D(_ src: [Float], width: Int, height: Int) -> [Float] {
        guard width >= 3, height >= 3 else { return src }
        let count = width * height
        var horiz = [Float](repeating: 0, count: count)
        var out = [Float](repeating: 0, count: count)
        for y in 0..<height {
            let row = y * width
            horiz[row] = 0.75 * src[row] + 0.25 * src[row + 1]
            for x in 1..<(width - 1) {
                horiz[row + x] = 0.25 * src[row + x - 1] + 0.5 * src[row + x] + 0.25 * src[row + x + 1]
            }
            horiz[row + width - 1] = 0.25 * src[row + width - 2] + 0.75 * src[row + width - 1]
        }
        for y in 0..<height {
            let ym = max(0, y - 1) * width
            let y0 = y * width
            let yp = min(height - 1, y + 1) * width
            for x in 0..<width {
                out[y0 + x] = 0.25 * horiz[ym + x] + 0.5 * horiz[y0 + x] + 0.25 * horiz[yp + x]
            }
        }
        return out
    }

    private static func buildLevel(ref: [Float], width: Int, height: Int, maxIterations: Int) -> Level? {
        guard width >= 8, height >= 8 else { return nil }
        let n = width * height
        let cx = Float(width - 1) * 0.5
        let cy = Float(height - 1) * 0.5
        let margin = max(2, min(width, height) / 24)

        var j0 = [Float](repeating: 0, count: n)
        var j1 = [Float](repeating: 0, count: n)
        var j2 = [Float](repeating: 0, count: n)
        var j3 = [Float](repeating: 0, count: n)

        for y in margin..<(height - margin) {
            let dy = Float(y) - cy
            let row = y * width
            let rowM = (y - 1) * width
            let rowP = (y + 1) * width
            for x in margin..<(width - margin) {
                let idx = row + x
                let gx = 0.5 * (ref[idx + 1] - ref[idx - 1])
                let gy = 0.5 * (ref[rowP + x] - ref[rowM + x])
                let dx = Float(x) - cx
                j0[idx] = gx
                j1[idx] = gy
                j2[idx] = gx * dx + gy * dy
                j3[idx] = -gx * dy + gy * dx
            }
        }

        let jacs = [j0, j1, j2, j3]
        var hMat = [Double](repeating: 0, count: 16)
        for r in 0..<4 {
            for c in r..<4 {
                var dot: Float = 0
                vDSP_dotpr(jacs[r], 1, jacs[c], 1, &dot, vDSP_Length(n))
                hMat[r * 4 + c] = Double(dot)
                hMat[c * 4 + r] = Double(dot)
            }
        }
        // Small ridge on diagonal for numerical stability
        hMat[0] += 1e-4
        hMat[5] += 1e-4
        hMat[10] += 1e-2
        hMat[15] += 1e-2

        guard let invH = invert4x4(hMat) else { return nil }
        return Level(
            width: width,
            height: height,
            cx: cx,
            cy: cy,
            ref: ref,
            j0: j0,
            j1: j1,
            j2: j2,
            j3: j3,
            invH: invH,
            maxIterations: maxIterations
        )
    }

    private static func invert4x4(_ aIn: [Double]) -> [Double]? {
        var a = aIn
        var inv = [Double](repeating: 0, count: 16)
        for i in 0..<4 { inv[i * 4 + i] = 1.0 }

        for col in 0..<4 {
            var pivotRow = col
            var maxVal = abs(a[col * 4 + col])
            for row in (col + 1)..<4 {
                let v = abs(a[row * 4 + col])
                if v > maxVal {
                    maxVal = v
                    pivotRow = row
                }
            }
            guard maxVal > 1e-12 else { return nil }
            if pivotRow != col {
                for k in 0..<4 {
                    a.swapAt(col * 4 + k, pivotRow * 4 + k)
                    inv.swapAt(col * 4 + k, pivotRow * 4 + k)
                }
            }
            let piv = a[col * 4 + col]
            for k in 0..<4 {
                a[col * 4 + k] /= piv
                inv[col * 4 + k] /= piv
            }
            for row in 0..<4 where row != col {
                let factor = a[row * 4 + col]
                if abs(factor) > 0 {
                    for k in 0..<4 {
                        a[row * 4 + k] -= factor * a[col * 4 + k]
                        inv[row * 4 + k] -= factor * inv[col * 4 + k]
                    }
                }
            }
        }
        return inv
    }
}
