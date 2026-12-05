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

    static func downsampleCGImageToLuma(
        _ image: CGImage,
        targetWidth: Int,
        targetHeight: Int
    ) throws -> [Float] {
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
        return bgraBytesToBT709Luma(bgraBytes, pixelCount: targetWidth * targetHeight)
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

        let regW = min(width, settings.registrationWidth)
        let regH = min(height, settings.registrationHeight)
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

        var warps: [FrameWarpMatrix] = []
        warps.reserveCapacity(sortedLumas.count)

        for idx in sortedLumas.indices {
            let srcWork = sortedLumas[idx]
            let srcReg: [Float] = useDownsampledReg
                ? downsamplePlanarF(srcWork, srcWidth: width, srcHeight: height, dstWidth: regW, dstHeight: regH)
                : srcWork
            let u = sortedLens[idx]
            let priorScale = min(max(slope * u + intercept, settings.minScale), settings.maxScale)
            let fallbackReg = centerScaleWarp(scale: priorScale, cx: cxReg, cy: cyReg)
            let fallbackWork = centerScaleWarp(scale: priorScale, cx: cxWork, cy: cyWork)
            let rawMAE = meanAbsoluteError(refReg, srcReg)

            let srcGrad = meanGradientMagnitude(srcReg, width: regW, height: regH)
            if srcGrad < settings.minGradientEnergy || refGrad < settings.minGradientEnergy {
                let regMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: fallbackReg, width: regW, height: regH)
                warps.append(
                    makeFrameWarpMatrix(
                        warp: fallbackWork,
                        cx: cxWork,
                        cy: cyWork,
                        rawMAE: rawMAE,
                        registeredMAE: regMAE,
                        usedFallback: true,
                        fallbackReason: String(format: "low texture (grad=%.5f)", srcGrad)
                    )
                )
                continue
            }

            // Pre-scale source by focus-breathing prior so Vision sees minimal magnification difference
            let preScaledSrc = warpLumaAccelerate(srcReg, warp: fallbackReg, width: regW, height: regH)
            let preCI = makeGrayscaleCIImage(from: preScaledSrc, width: regW, height: regH)

            var chosenReg = fallbackReg
            var usedFallback = true
            var reason: String? = "registration unavailable"

            if let deltaTransform = estimateVisionAffineTransform(reference: refCI, floating: preCI, width: regW, height: regH) {
                let composed = composeInverseWarps(prior: fallbackReg, visionResidualInverse: deltaTransform)
                if let validationError = validateAffine(composed, cx: cxReg, cy: cyReg, width: regW, height: regH, settings: settings) {
                    reason = validationError
                } else {
                    let candidateMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: composed, width: regW, height: regH)
                    if candidateMAE <= rawMAE * 1.25 || candidateMAE <= 0.08 {
                        chosenReg = composed
                        usedFallback = false
                        reason = nil
                    } else {
                        reason = String(format: "residual worsened (%.4f > %.4f)", candidateMAE, rawMAE)
                    }
                }
            }

            // If full affine/homography failed, try translation-only Vision refinement on top of breathing prior
            if usedFallback, let transDelta = estimateVisionTranslationTransform(reference: refCI, floating: preCI, width: regW, height: regH) {
                let composed = composeInverseWarps(prior: fallbackReg, visionResidualInverse: transDelta)
                if validateAffine(composed, cx: cxReg, cy: cyReg, width: regW, height: regH, settings: settings) == nil {
                    let candidateMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: composed, width: regW, height: regH)
                    if candidateMAE <= rawMAE * 1.25 || candidateMAE <= 0.08 {
                        chosenReg = composed
                        usedFallback = false
                        reason = nil
                    }
                }
            }

            let finalMAE = evalWarpedMAE(referenceLuma: refReg, srcLuma: srcReg, warp: chosenReg, width: regW, height: regH)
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
                    rawMAE: rawMAE,
                    registeredMAE: finalMAE,
                    usedFallback: usedFallback,
                    fallbackReason: reason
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
            breathingSlope: slope,
            breathingIntercept: intercept
        )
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
            // Reject strong perspective tilt (last row should be near [0, 0, 1])
            if abs(m.columns.0.z) > 1e-3 || abs(m.columns.1.z) > 1e-3 || abs(m.columns.2.z - 1.0) > 1e-2 {
                return nil
            }
            let aff = CGAffineTransform(
                a: CGFloat(m.columns.0.x),
                b: CGFloat(m.columns.0.y),
                c: CGFloat(m.columns.1.x),
                d: CGFloat(m.columns.1.y),
                tx: CGFloat(m.columns.2.x),
                ty: CGFloat(m.columns.2.y)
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
}
