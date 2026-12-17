import CoreGraphics
import Foundation
import UIKit

struct DepthComparisonMetrics: Codable, Sendable, Equatable {
    let sceneId: String
    let validPixelCount: Int
    let absRel: Float
    let rmseMeters: Float
    let maeMeters: Float
    let delta1: Float
    let dffMedianMeters: Float
    let lidarMedianMeters: Float

    enum CodingKeys: String, CodingKey {
        case sceneId = "scene_id"
        case validPixelCount = "valid_pixel_count"
        case absRel = "abs_rel"
        case rmseMeters = "rmse_meters"
        case maeMeters = "mae_meters"
        case delta1
        case dffMedianMeters = "dff_median_meters"
        case lidarMedianMeters = "lidar_median_meters"
    }
}

struct DffConfidenceOverlayData: Sendable, Equatable {
    let width: Int
    let height: Int
    let depths: [Float]
    let confidences: [Float]

    func keptFraction(minConfidence: Float) -> Double {
        guard !depths.isEmpty, depths.count == confidences.count else { return 0.0 }
        var kept = 0
        for i in depths.indices {
            let d = depths[i]
            let c = confidences[i]
            if d.isFinite, d > 0, c.isFinite, c >= minConfidence {
                kept += 1
            }
        }
        return Double(kept) / Double(depths.count)
    }
}

struct DepthPreviewPackage: Sendable, Identifiable {
    var id: String { sceneId }
    let sceneId: String
    let rgbImage: UIImage?
    let dffColorImage: UIImage
    let lidarColorImage: UIImage
    let minMeters: Float
    let maxMeters: Float
    let metrics: DepthComparisonMetrics?
    let lidarCoverage: LidarCoverageDiagnostics?
    let reconstructionLatencyMs: Double?
    let memorySnapshot: MemorySnapshot?
    let dffRunMetadata: DffRunMetadata?
    let dffConfidenceOverlay: DffConfidenceOverlayData?

    init(
        sceneId: String,
        rgbImage: UIImage?,
        dffColorImage: UIImage,
        lidarColorImage: UIImage,
        minMeters: Float,
        maxMeters: Float,
        metrics: DepthComparisonMetrics?,
        lidarCoverage: LidarCoverageDiagnostics? = nil,
        reconstructionLatencyMs: Double?,
        memorySnapshot: MemorySnapshot?,
        dffRunMetadata: DffRunMetadata? = nil,
        dffConfidenceOverlay: DffConfidenceOverlayData? = nil
    ) {
        self.sceneId = sceneId
        self.rgbImage = rgbImage
        self.dffColorImage = dffColorImage
        self.lidarColorImage = lidarColorImage
        self.minMeters = minMeters
        self.maxMeters = maxMeters
        self.metrics = metrics
        self.lidarCoverage = lidarCoverage
        self.reconstructionLatencyMs = reconstructionLatencyMs
        self.memorySnapshot = memorySnapshot
        self.dffRunMetadata = dffRunMetadata
        self.dffConfidenceOverlay = dffConfidenceOverlay
    }

    func withRunMetadata(_ runMeta: DffRunMetadata) -> DepthPreviewPackage {
        DepthPreviewPackage(
            sceneId: sceneId,
            rgbImage: rgbImage,
            dffColorImage: dffColorImage,
            lidarColorImage: lidarColorImage,
            minMeters: minMeters,
            maxMeters: maxMeters,
            metrics: metrics,
            lidarCoverage: lidarCoverage,
            reconstructionLatencyMs: reconstructionLatencyMs,
            memorySnapshot: memorySnapshot,
            dffRunMetadata: runMeta,
            dffConfidenceOverlay: dffConfidenceOverlay
        )
    }
}

enum DepthMetricsAndPreview {
    static let defaultMinDepthM: Float = 0.25
    static let defaultMaxDepthM: Float = 5.0

    /// Evaluates `dffDepth` (aligned to `rgbWidth x rgbHeight`) against paired high-confidence LiDAR pixels.
    static func evaluate(
        sceneId: String,
        dffDepth: [Float],
        rgbIntrinsics: CameraIntrinsicsMetadata,
        lidarDepth: [Float],
        lidarConfidence: [UInt8],
        lidarIntrinsics: CameraIntrinsicsMetadata,
        minLidarConfidence: UInt8 = 2,
        minDepthM: Float = defaultMinDepthM,
        maxDepthM: Float = defaultMaxDepthM
    ) -> DepthComparisonMetrics? {
        let rgbW = rgbIntrinsics.width
        let rgbH = rgbIntrinsics.height
        let lidW = lidarIntrinsics.width
        let lidH = lidarIntrinsics.height
        guard rgbW > 0, rgbH > 0, lidW > 0, lidH > 0,
              dffDepth.count == rgbW * rgbH,
              lidarDepth.count == lidW * lidH,
              lidarConfidence.count == lidW * lidH else {
            return nil
        }

        let proj = projectLidarToRGBGrid(
            lidarDepth: lidarDepth,
            lidarConfidence: lidarConfidence,
            lidarIntrinsics: lidarIntrinsics,
            rgbIntrinsics: rgbIntrinsics,
            targetWidth: rgbW,
            targetHeight: rgbH
        )

        var sumAbsRel: Double = 0
        var sumSqErr: Double = 0
        var sumAbsErr: Double = 0
        var delta1Count = 0
        var validCount = 0
        var dffVals: [Float] = []
        var lidVals: [Float] = []

        for i in 0..<(rgbW * rgbH) {
            let conf = proj.confidence[i]
            let g = proj.depth[i]
            let p = dffDepth[i]
            guard conf >= minLidarConfidence,
                  g.isFinite, g >= minDepthM, g <= maxDepthM,
                  p.isFinite, p > 0, p <= 1000.0 else {
                continue
            }
            let gd = Double(g)
            let pd = Double(p)
            let absErr = abs(pd - gd)
            sumAbsErr += absErr
            sumSqErr += absErr * absErr
            sumAbsRel += absErr / gd
            if max(pd / gd, gd / pd) < 1.25 {
                delta1Count += 1
            }
            validCount += 1
            dffVals.append(p)
            lidVals.append(g)
        }

        guard validCount > 0 else { return nil }
        dffVals.sort()
        lidVals.sort()

        return DepthComparisonMetrics(
            sceneId: sceneId,
            validPixelCount: validCount,
            absRel: Float(sumAbsRel / Double(validCount)),
            rmseMeters: Float(sqrt(sumSqErr / Double(validCount))),
            maeMeters: Float(sumAbsErr / Double(validCount)),
            delta1: Float(delta1Count) / Float(validCount),
            dffMedianMeters: dffVals[dffVals.count / 2],
            lidarMedianMeters: lidVals[lidVals.count / 2]
        )
    }

    static func projectLidarToRGBGrid(
        lidarDepth: [Float],
        lidarConfidence: [UInt8],
        lidarIntrinsics: CameraIntrinsicsMetadata,
        rgbIntrinsics: CameraIntrinsicsMetadata,
        targetWidth: Int,
        targetHeight: Int
    ) -> (depth: [Float], confidence: [UInt8]) {
        let lidW = lidarIntrinsics.width
        let lidH = lidarIntrinsics.height

        let rgbRefW = Float(max(rgbIntrinsics.referenceDimensions.first ?? targetWidth, 1))
        let rgbRefH = Float(max(rgbIntrinsics.referenceDimensions.dropFirst().first ?? targetHeight, 1))
        let sxR = Float(targetWidth) / rgbRefW
        let syR = Float(targetHeight) / rgbRefH

        let lidRefW = Float(max(lidarIntrinsics.referenceDimensions.first ?? lidW, 1))
        let lidRefH = Float(max(lidarIntrinsics.referenceDimensions.dropFirst().first ?? lidH, 1))
        let sxL = Float(lidW) / lidRefW
        let syL = Float(lidH) / lidRefH

        let kr = rgbIntrinsics.matrix3x3RowMajor
        let kl = lidarIntrinsics.matrix3x3RowMajor
        let fxR = kr[0] * sxR
        let cxR = kr[2] * sxR
        let fyR = kr[4] * syR
        let cyR = kr[5] * syR

        let fxL = kl[0] * sxL
        let cxL = kl[2] * sxL
        let fyL = kl[4] * syL
        let cyL = kl[5] * syL

        let count = targetWidth * targetHeight
        var outDepth = [Float](repeating: .nan, count: count)
        var outConf = [UInt8](repeating: 0, count: count)

        for y in 0..<targetHeight {
            let vFloat = fyL * (Float(y) - cyR) / max(fyR, 1e-6) + cyL
            let vIn = vFloat >= -0.5 && vFloat <= Float(lidH) - 0.5
            let vIdx = min(max(Int(vFloat.rounded()), 0), lidH - 1)
            let rowOut = y * targetWidth
            let rowLid = vIdx * lidW

            for x in 0..<targetWidth {
                let uFloat = fxL * (Float(x) - cxR) / max(fxR, 1e-6) + cxL
                if vIn && uFloat >= -0.5 && uFloat <= Float(lidW) - 0.5 {
                    let uIdx = min(max(Int(uFloat.rounded()), 0), lidW - 1)
                    outDepth[rowOut + x] = lidarDepth[rowLid + uIdx]
                    outConf[rowOut + x] = lidarConfidence[rowLid + uIdx]
                }
            }
        }
        return (outDepth, outConf)
    }

    static func buildPreviewPackage(
        bundleURL: URL,
        reconstructionResult: DffReconstructionResult? = nil,
        dffRunMetadata: DffRunMetadata? = nil,
        previewSize: CGSize? = nil
    ) throws -> DepthPreviewPackage {
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let meta = try JSONDecoder().decode(SceneBundleMetadata.self, from: metaData)

        let rgbW = meta.intrinsics.rgb.width
        let rgbH = meta.intrinsics.rgb.height
        let resolvedPreviewSize = previewSize ?? (rgbH > rgbW ? CGSize(width: 240, height: 320) : CGSize(width: 320, height: 240))
        let dffURL = reconstructionResult?.dffDepthURL ?? bundleURL.appendingPathComponent("dff_depth.bin")
        let dffDepth = try DffDepthBinary.read(from: dffURL, width: rgbW, height: rgbH)

        let lidW = meta.lidar.width
        let lidH = meta.lidar.height
        let lidarDepthURL = bundleURL.appendingPathComponent(meta.lidar.depthFile)
        let lidarConfURL = bundleURL.appendingPathComponent(meta.lidar.confidenceFile)
        let hasLidarFiles = lidW > 0 && lidH > 0
            && FileManager.default.fileExists(atPath: lidarDepthURL.path)
            && FileManager.default.fileExists(atPath: lidarConfURL.path)

        let lidarDepth: [Float]
        let lidarConf: [UInt8]
        let metrics: DepthComparisonMetrics?
        let lidarCoverage: LidarCoverageDiagnostics

        if hasLidarFiles {
            lidarDepth = try DffDepthBinary.read(from: lidarDepthURL, width: lidW, height: lidH)
            let lidarConfData = try Data(contentsOf: lidarConfURL)
            lidarConf = [UInt8](lidarConfData)
            metrics = evaluate(
                sceneId: meta.sceneId,
                dffDepth: dffDepth,
                rgbIntrinsics: meta.intrinsics.rgb,
                lidarDepth: lidarDepth,
                lidarConfidence: lidarConf,
                lidarIntrinsics: meta.intrinsics.lidar
            )
            lidarCoverage = DepthBufferConverter.measureCoverage(
                depths: lidarDepth,
                confidence: lidarConf
            )
        } else {
            lidarDepth = []
            lidarConf = []
            metrics = nil
            lidarCoverage = LidarCoverageDiagnostics(
                validCount: 0,
                totalCount: 0,
                validFraction: 0,
                minMeters: nil,
                medianMeters: nil
            )
        }

        let pw = max(Int(resolvedPreviewSize.width), 1)
        let ph = max(Int(resolvedPreviewSize.height), 1)
        let dffPreview = downsampleDepthNearest(dffDepth, srcW: rgbW, srcH: rgbH, dstW: pw, dstH: ph)
        let projLidar = hasLidarFiles
            ? projectLidarToRGBGrid(
                lidarDepth: lidarDepth,
                lidarConfidence: lidarConf,
                lidarIntrinsics: meta.intrinsics.lidar,
                rgbIntrinsics: meta.intrinsics.rgb,
                targetWidth: pw,
                targetHeight: ph
            )
            : nil

        var combinedValid: [Float] = []
        combinedValid.reserveCapacity(pw * ph * 2)
        for v in dffPreview where v.isFinite && v > 0 && v <= 1000.0 {
            combinedValid.append(v)
        }
        if let projLidar {
            for i in projLidar.depth.indices {
                let v = projLidar.depth[i]
                if projLidar.confidence[i] >= 1 && v.isFinite && v > 0 {
                    combinedValid.append(v)
                }
            }
        }
        combinedValid.sort()
        let lo = combinedValid.isEmpty ? 0.25 : combinedValid[Int(Double(combinedValid.count - 1) * 0.02)]
        let hi = combinedValid.isEmpty ? 5.0 : max(combinedValid[Int(Double(combinedValid.count - 1) * 0.98)], lo + 0.1)

        let dffColor = renderTurboImage(depth: dffPreview, confidence: nil, width: pw, height: ph, vmin: lo, vmax: hi)
        let lidarColor = projLidar.map {
            renderTurboImage(depth: $0.depth, confidence: $0.confidence, width: pw, height: ph, vmin: lo, vmax: hi)
        } ?? renderTurboImage(depth: [Float](repeating: 0, count: pw * ph), confidence: [UInt8](repeating: 0, count: pw * ph), width: pw, height: ph, vmin: lo, vmax: hi)

        let refURL = bundleURL.appendingPathComponent(meta.lidar.referenceRgbFile)
        let rgbImage = UIImage(contentsOfFile: refURL.path)
        let defaultDffURL = bundleURL.appendingPathComponent("dff_depth.bin")
        let resolvedRunMetadata: DffRunMetadata?
        if let dffRunMetadata {
            resolvedRunMetadata = dffRunMetadata
        } else if reconstructionResult == nil || reconstructionResult?.dffDepthURL == defaultDffURL {
            resolvedRunMetadata = try? DffRunMetadataStore.load(from: bundleURL)
        } else {
            resolvedRunMetadata = nil
        }

        let workW = reconstructionResult?.workingWidth ?? resolvedRunMetadata?.workingWidth
        let workH = reconstructionResult?.workingHeight ?? resolvedRunMetadata?.workingHeight
        let confURL = dffURL.deletingLastPathComponent().appendingPathComponent("dff_confidence.bin")
        let dffConfidenceOverlay: DffConfidenceOverlayData?
        if dffURL.lastPathComponent == "dff_depth.bin",
           let workW, let workH, workW > 0, workH > 0,
           FileManager.default.fileExists(atPath: confURL.path),
           let fullConf = try? DffDepthBinary.read(from: confURL, width: workW, height: workH) {
            let confPreview = downsampleDepthNearest(fullConf, srcW: workW, srcH: workH, dstW: pw, dstH: ph)
            dffConfidenceOverlay = DffConfidenceOverlayData(
                width: pw,
                height: ph,
                depths: dffPreview,
                confidences: confPreview
            )
        } else {
            dffConfidenceOverlay = nil
        }

        return DepthPreviewPackage(
            sceneId: meta.sceneId,
            rgbImage: rgbImage,
            dffColorImage: dffColor,
            lidarColorImage: lidarColor,
            minMeters: lo,
            maxMeters: hi,
            metrics: metrics,
            lidarCoverage: lidarCoverage,
            reconstructionLatencyMs: reconstructionResult?.latencyMs ?? resolvedRunMetadata?.latencyMs,
            memorySnapshot: reconstructionResult?.memorySnapshot ?? resolvedRunMetadata?.memorySnapshot,
            dffRunMetadata: resolvedRunMetadata,
            dffConfidenceOverlay: dffConfidenceOverlay
        )
    }

    private static func downsampleDepthNearest(
        _ src: [Float],
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: dstW * dstH)
        for y in 0..<dstH {
            let sy = min((y * srcH) / dstH, srcH - 1)
            for x in 0..<dstW {
                let sx = min((x * srcW) / dstW, srcW - 1)
                out[y * dstW + x] = src[sy * srcW + sx]
            }
        }
        return out
    }

    static func renderTurboImage(
        depth: [Float],
        confidence: [UInt8]?,
        width: Int,
        height: Int,
        vmin: Float,
        vmax: Float
    ) -> UIImage {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        let span = max(vmax - vmin, 1e-4)

        for i in 0..<(width * height) {
            let d = depth[i]
            let validConf = confidence == nil || (confidence?[i] ?? 0) >= 1
            let offset = i * 4
            guard validConf, d.isFinite, d > 0 else {
                rgba[offset] = 0
                rgba[offset + 1] = 0
                rgba[offset + 2] = 0
                rgba[offset + 3] = 255
                continue
            }
            let t = min(max((d - vmin) / span, 0), 1)
            let rgb = turboColor(t)
            rgba[offset] = rgb.0
            rgba[offset + 1] = rgb.1
            rgba[offset + 2] = rgb.2
            rgba[offset + 3] = 255
        }

        return makeRGBAImage(rgba: &rgba, width: width, height: height)
    }

    /// Renders a Turbo-colorized depth overlay where invalid or below-threshold confidence pixels
    /// stay completely transparent (`alpha = 0`) so the underlying reference RGB stays unobstructed.
    static func renderConfidenceMaskedTurboOverlay(
        depth: [Float],
        confidence: [Float],
        width: Int,
        height: Int,
        vmin: Float,
        vmax: Float,
        minConfidence: Float
    ) -> UIImage {
        let count = width * height
        guard width > 0, height > 0, depth.count == count, confidence.count == count else {
            return UIImage()
        }
        var rgba = [UInt8](repeating: 0, count: count * 4)
        let span = max(vmax - vmin, 1e-4)

        for i in 0..<count {
            let d = depth[i]
            let c = confidence[i]
            guard d.isFinite, d > 0, c.isFinite, c >= minConfidence else {
                continue
            }
            let offset = i * 4
            let t = min(max((d - vmin) / span, 0), 1)
            let rgb = turboColor(t)
            rgba[offset] = rgb.0
            rgba[offset + 1] = rgb.1
            rgba[offset + 2] = rgb.2
            rgba[offset + 3] = 255
        }

        return makeRGBAImage(rgba: &rgba, width: width, height: height)
    }

    private static func makeRGBAImage(rgba: inout [UInt8], width: Int, height: Int) -> UIImage {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        let cgImage: CGImage? = rgba.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(
                data: raw.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else { return nil }
            return ctx.makeImage()
        }
        if let cgImage {
            return UIImage(cgImage: cgImage)
        }
        return UIImage()
    }

    /// Polynomial approximation of Google's Turbo colormap (`t in [0, 1]`).
    static func turboColor(_ t: Float) -> (UInt8, UInt8, UInt8) {
        let x = min(max(Double(t), 0.0), 1.0)
        let x2 = x * x
        let x3 = x2 * x
        let x4 = x3 * x
        let x5 = x4 * x

        let r = 0.13572138 + 4.61539260 * x - 42.66032258 * x2 + 132.13108234 * x3 - 152.94239396 * x4 + 59.28637943 * x5
        let g = 0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3 + 4.27729857 * x4 + 2.82956604 * x5
        let b = 0.10667330 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3 - 89.90310912 * x4 + 27.34824973 * x5

        return (
            UInt8(min(max(r * 255.0, 0), 255)),
            UInt8(min(max(g * 255.0, 0), 255)),
            UInt8(min(max(b * 255.0, 0), 255))
        )
    }
}
