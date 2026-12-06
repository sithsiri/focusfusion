import Accelerate
import Foundation
import simd

struct CalibrationSamplingConfig: Sendable, Equatable {
    var minLidarConfidence: UInt8 = 2
    var minDepthM: Float = 0.25
    var maxDepthM: Float = 5.0
    var edgeErosionKernel: Int = 5
    var maxLidarGradientM: Float = 0.08
    var minDffConfidence: Float = 0.40
    var fallbackDffConfidence: Float = 0.15
    var minSamplesBeforeRelaxation: Int = 200
    var boundaryUMargin: Float = 1e-3
    var diopterBinWidth: Double = 0.10
    var maxSamplesPerBin: Int = 1000
    var ransacResidualU: Double = 0.025
    var quadraticRidgeLambda: Double = 1e-2
    var randomSeed: UInt64 = 42
}

struct DiopterBandCoverage: Sendable, Equatable {
    let nearCount: Int  // >= 1.0 D (<= 1.0 m; 1.0–1.43 D above ~0.70 m LiDAR floor)
    let midCount: Int   // 0.5 - 1.0 D (1.0 - 2.0 m)
    let farCount: Int   // 0.2 - 0.5 D (2.0 - 5.0 m)

    var totalCount: Int { nearCount + midCount + farCount }

    static let empty = DiopterBandCoverage(nearCount: 0, midCount: 0, farCount: 0)

    static func + (lhs: DiopterBandCoverage, rhs: DiopterBandCoverage) -> DiopterBandCoverage {
        DiopterBandCoverage(
            nearCount: lhs.nearCount + rhs.nearCount,
            midCount: lhs.midCount + rhs.midCount,
            farCount: lhs.farCount + rhs.farCount
        )
    }

    static func compute(from invDiopters: [Double]) -> DiopterBandCoverage {
        var near = 0
        var mid = 0
        var far = 0
        for d in invDiopters {
            guard d.isFinite, d > 0 else { continue }
            if d >= 1.0 {
                near += 1
            } else if d >= 0.5 {
                mid += 1
            } else if d >= 0.2 {
                far += 1
            }
        }
        return DiopterBandCoverage(nearCount: near, midCount: mid, farCount: far)
    }
}

struct CalibrationBundleSummary: Identifiable, Sendable, Equatable {
    var id: String { sceneId }
    let sceneId: String
    let bundleURL: URL
    let validSampleCount: Int
    let bandCoverage: DiopterBandCoverage
    let workingWidth: Int
    let workingHeight: Int
    let breathingSlope: Float
    let breathingIntercept: Float
    let validWarpCount: Int
    let totalFrameCount: Int
}

struct CalibrationFitMetrics: Sendable, Equatable {
    let r2Diopter: Double
    let rmseDiopter: Double
    let rmseMeters: Double
    let absRel: Double
}

struct FocusCalibrationFitResult: Sendable {
    let affineLUT: CalibrationLUT
    let quadraticLUT: CalibrationLUT?
    let recommendedModelType: String
    let diagnostics: CalibrationLUT.FitDiagnostics
    let rawCoverage: DiopterBandCoverage
    let balancedCoverage: DiopterBandCoverage
    let bundleSummaries: [CalibrationBundleSummary]
    let quadraticDomainClamped: Bool

    var recommendedLUT: CalibrationLUT {
        if recommendedModelType == "quadratic_inv_depth", let quad = quadraticLUT {
            return quad
        }
        return affineLUT
    }
}

enum FocusCalibrationError: LocalizedError {
    case noBundlesSelected
    case incompatibleBundles(String)
    case insufficientSamples(Int)
    case degenerateFit(String)

    var errorDescription: String? {
        switch self {
        case .noBundlesSelected:
            return "Select or capture at least one Scene Bundle v1 for calibration."
        case .incompatibleBundles(let detail):
            return "Incompatible calibration bundles: \(detail)"
        case .insufficientSamples(let count):
            return "Insufficient valid paired LiDAR + DfF samples (\(count)); capture textured surfaces across Near, Mid, and Far distances."
        case .degenerateFit(let detail):
            return "Calibration curve fit failed: \(detail)"
        }
    }
}

/// Deterministic SplitMix64 PRNG for reproducible diopter-bin sampling and RANSAC.
private struct DeterministicRNG {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
    }

    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func nextInt(upperBound: Int) -> Int {
        precondition(upperBound > 0)
        return Int(nextUInt64() % UInt64(upperBound))
    }
}

enum FocusCalibrationFitter {
    // MARK: - End-to-End Bundle Fitting

    static func fitCalibration(
        bundleURLs: [URL],
        pipeline: MetalDffPipeline? = nil,
        dffConfig: DffRuntimeConfig = DffRuntimeConfig(),
        samplingConfig: CalibrationSamplingConfig = CalibrationSamplingConfig(),
        progressHandler: ((Int, Int, String) -> Void)? = nil
    ) throws -> FocusCalibrationFitResult {
        guard !bundleURLs.isEmpty else {
            throw FocusCalibrationError.noBundlesSelected
        }

        let resolvedPipeline = try pipeline ?? MetalDffPipeline()
        var pooledU: [Double] = []
        var pooledInvD: [Double] = []
        var breathingSlopes: [Float] = []
        var breathingIntercepts: [Float] = []
        var bundleSummaries: [CalibrationBundleSummary] = []

        var referenceMetadata: SceneBundleMetadata?
        var workW = dffConfig.registration.workingWidth
        var workH = dffConfig.registration.workingHeight

        for (index, bundleURL) in bundleURLs.enumerated() {
            let metaURL = bundleURL.appendingPathComponent("metadata.json")
            let metaData = try Data(contentsOf: metaURL)
            let metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: metaData)
            progressHandler?(index + 1, bundleURLs.count, metadata.sceneId)

            if let ref = referenceMetadata {
                if ref.device.machineId != metadata.device.machineId {
                    throw FocusCalibrationError.incompatibleBundles(
                        "Mixed device machineIds: \(ref.device.machineId) vs \(metadata.device.machineId)"
                    )
                }
            } else {
                referenceMetadata = metadata
            }

            try autoreleasepool {
                let peaks = try resolvedPipeline.extractFocusPeakMaps(
                    at: bundleURL,
                    breathingPrior: nil,
                    config: dffConfig
                )
                workW = peaks.workingWidth
                workH = peaks.workingHeight

                let lidarDepthURL = bundleURL.appendingPathComponent(metadata.lidar.depthFile)
                let lidarConfURL = bundleURL.appendingPathComponent(metadata.lidar.confidenceFile)
                let lidarDepth = try DffDepthBinary.read(
                    from: lidarDepthURL,
                    width: metadata.lidar.width,
                    height: metadata.lidar.height
                )
                let lidarConfData = try Data(contentsOf: lidarConfURL)
                let lidarConf = [UInt8](lidarConfData)

                let sampled = samplePairedCalibrationPixels(
                    lidarDepth: lidarDepth,
                    lidarConfidence: lidarConf,
                    lidarIntrinsics: metadata.intrinsics.lidar,
                    rgbIntrinsics: metadata.intrinsics.rgb,
                    peaks: peaks,
                    config: samplingConfig
                )

                if !sampled.u.isEmpty {
                    pooledU.append(contentsOf: sampled.u)
                    pooledInvD.append(contentsOf: sampled.invD)
                }
                breathingSlopes.append(peaks.breathingSlope)
                breathingIntercepts.append(peaks.breathingIntercept)

                bundleSummaries.append(
                    CalibrationBundleSummary(
                        sceneId: metadata.sceneId,
                        bundleURL: bundleURL,
                        validSampleCount: sampled.u.count,
                        bandCoverage: DiopterBandCoverage.compute(from: sampled.invD),
                        workingWidth: peaks.workingWidth,
                        workingHeight: peaks.workingHeight,
                        breathingSlope: peaks.breathingSlope,
                        breathingIntercept: peaks.breathingIntercept,
                        validWarpCount: peaks.validWarpCount,
                        totalFrameCount: peaks.totalFrameCount
                    )
                )
            }
        }

        guard let refMeta = referenceMetadata else {
            throw FocusCalibrationError.noBundlesSelected
        }
        guard pooledU.count >= 20 else {
            throw FocusCalibrationError.insufficientSamples(pooledU.count)
        }

        let medianSlope = Double(medianFloat(breathingSlopes))
        let medianIntercept = Double(medianFloat(breathingIntercepts))

        return try fitCurves(
            uAll: pooledU,
            invDAll: pooledInvD,
            deviceModel: refMeta.device.model,
            machineId: refMeta.device.machineId,
            cameraPosition: "back_wide",
            focusOperator: dffConfig.focusOperator,
            filterMode: dffConfig.filterMode,
            workingResolution: [workW, workH],
            breathingSlope: medianSlope,
            breathingIntercept: medianIntercept,
            bundleSummaries: bundleSummaries,
            samplingConfig: samplingConfig
        )
    }

    // MARK: - Step 1: LiDAR Sobel Smoothness + Morphological Erosion + Paired Sampling

    /// Applies native LiDAR validity (`conf >= minConf`, finite, `[minDepthM, maxDepthM]`),
    /// 3x3 Sobel gradient smoothness (`hypot(gx, gy) < maxLidarGradientM`), and `5x5` morphological
    /// erosion, returning a native confidence array with unsafe pixels zeroed out.
    static func erodeAndMaskNativeLidarConfidence(
        lidarDepth: [Float],
        lidarConfidence: [UInt8],
        width: Int,
        height: Int,
        config: CalibrationSamplingConfig = CalibrationSamplingConfig()
    ) -> [UInt8] {
        let count = width * height
        guard width > 0, height > 0, lidarDepth.count == count, lidarConfidence.count == count else {
            return []
        }

        var filled = [Float](repeating: 0, count: count)
        var valid = [Bool](repeating: false, count: count)
        for i in 0..<count {
            let d = lidarDepth[i]
            let c = lidarConfidence[i]
            if d.isFinite {
                filled[i] = d
                if c >= config.minLidarConfidence && d >= config.minDepthM && d <= config.maxDepthM {
                    valid[i] = true
                }
            }
        }

        // 3x3 Sobel gradient with reflect101 border handling matching cv2.Sobel(..., ksize=3)
        var validAndSmooth = [Bool](repeating: false, count: count)
        let maxGrad = config.maxLidarGradientM
        for y in 0..<height {
            let ym = reflect101(y - 1, height)
            let yp = reflect101(y + 1, height)
            let rowM = ym * width
            let row0 = y * width
            let rowP = yp * width

            for x in 0..<width {
                let idx = row0 + x
                guard valid[idx] else { continue }

                let xm = reflect101(x - 1, width)
                let xp = reflect101(x + 1, width)

                let tl = filled[rowM + xm]
                let tc = filled[rowM + x]
                let tr = filled[rowM + xp]
                let ml = filled[row0 + xm]
                let mr = filled[row0 + xp]
                let bl = filled[rowP + xm]
                let bc = filled[rowP + x]
                let br = filled[rowP + xp]

                let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
                let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
                if hypot(gx, gy) < maxGrad {
                    validAndSmooth[idx] = true
                }
            }
        }

        var erodedSafe = validAndSmooth
        if config.edgeErosionKernel >= 3 {
            let k = max(3, (config.edgeErosionKernel / 2) * 2 + 1)
            let half = k / 2
            for y in 0..<height {
                let yLo = max(0, y - half)
                let yHi = min(height - 1, y + half)
                for x in 0..<width {
                    let idx = y * width + x
                    guard validAndSmooth[idx] else {
                        erodedSafe[idx] = false
                        continue
                    }
                    let xLo = max(0, x - half)
                    let xHi = min(width - 1, x + half)
                    var allSafe = true
                    outer: for ny in yLo...yHi {
                        let rowBase = ny * width
                        for nx in xLo...xHi {
                            if !validAndSmooth[rowBase + nx] {
                                allSafe = false
                                break outer
                            }
                        }
                    }
                    erodedSafe[idx] = allSafe
                }
            }
        }

        var maskedConf = [UInt8](repeating: 0, count: count)
        for i in 0..<count where erodedSafe[i] {
            maskedConf[i] = lidarConfidence[i]
        }
        return maskedConf
    }

    static func samplePairedCalibrationPixels(
        lidarDepth: [Float],
        lidarConfidence: [UInt8],
        lidarIntrinsics: CameraIntrinsicsMetadata,
        rgbIntrinsics: CameraIntrinsicsMetadata,
        peaks: FocusPeakExtractionResult,
        config: CalibrationSamplingConfig = CalibrationSamplingConfig()
    ) -> (u: [Double], invD: [Double]) {
        let workW = peaks.workingWidth
        let workH = peaks.workingHeight
        let workCount = workW * workH
        guard workW > 0, workH > 0,
              peaks.lensPositionMap.count == workCount,
              peaks.confidenceMap.count == workCount,
              peaks.isBoundaryPeak.count == workCount else {
            return ([], [])
        }

        let erodedConf = erodeAndMaskNativeLidarConfidence(
            lidarDepth: lidarDepth,
            lidarConfidence: lidarConfidence,
            width: lidarIntrinsics.width,
            height: lidarIntrinsics.height,
            config: config
        )
        guard !erodedConf.isEmpty else { return ([], []) }

        let projected = DepthMetricsAndPreview.projectLidarToRGBGrid(
            lidarDepth: lidarDepth,
            lidarConfidence: erodedConf,
            lidarIntrinsics: lidarIntrinsics,
            rgbIntrinsics: rgbIntrinsics,
            targetWidth: workW,
            targetHeight: workH
        )

        var checkBoundaryMargin = false
        var uLoBound: Float = 0
        var uHiBound: Float = 1
        if peaks.sweepLensPositions.count >= 3, config.boundaryUMargin > 0,
           let sweepMin = peaks.sweepLensPositions.min(),
           let sweepMax = peaks.sweepLensPositions.max() {
            let margin = min(config.boundaryUMargin, 0.01 * max(sweepMax - sweepMin, 0))
            if margin > 0 {
                checkBoundaryMargin = true
                uLoBound = sweepMin + margin
                uHiBound = sweepMax - margin
            }
        }

        var baseIndices: [Int] = []
        baseIndices.reserveCapacity(workCount / 4)
        for i in 0..<workCount {
            let lc = projected.confidence[i]
            let d = projected.depth[i]
            let u = peaks.lensPositionMap[i]
            guard lc >= config.minLidarConfidence,
                  d.isFinite, d >= config.minDepthM, d <= config.maxDepthM,
                  u.isFinite,
                  !peaks.isBoundaryPeak[i] else {
                continue
            }
            if checkBoundaryMargin && !(u > uLoBound && u < uHiBound) {
                continue
            }
            baseIndices.append(i)
        }

        var strictIndices: [Int] = []
        strictIndices.reserveCapacity(baseIndices.count)
        for i in baseIndices where peaks.confidenceMap[i] >= config.minDffConfidence {
            strictIndices.append(i)
        }

        let chosenIndices: [Int]
        if strictIndices.count >= config.minSamplesBeforeRelaxation {
            chosenIndices = strictIndices
        } else {
            let relaxedThresh = min(config.minDffConfidence, config.fallbackDffConfidence)
            chosenIndices = baseIndices.filter { peaks.confidenceMap[$0] >= relaxedThresh }
        }

        var uOut: [Double] = []
        var invDOut: [Double] = []
        uOut.reserveCapacity(chosenIndices.count)
        invDOut.reserveCapacity(chosenIndices.count)
        for i in chosenIndices {
            uOut.append(Double(peaks.lensPositionMap[i]))
            invDOut.append(1.0 / Double(projected.depth[i]))
        }
        return (uOut, invDOut)
    }

    // MARK: - Step 2: Diopter Binning & Outlier Filtering

    static func balanceSamplesByDiopter(
        u: [Double],
        invD: [Double],
        binWidth: Double = 0.10,
        maxPerBin: Int = 1000,
        seed: UInt64 = 42
    ) -> (u: [Double], invD: [Double]) {
        let count = min(u.count, invD.count)
        guard count > 0, maxPerBin > 0 else { return ([], []) }

        let width = max(binWidth, 1e-3)
        var bins: [Int: [Int]] = [:]
        for i in 0..<count {
            guard u[i].isFinite, invD[i].isFinite, invD[i] > 0 else { continue }
            let binId = Int(floor(invD[i] / width))
            bins[binId, default: []].append(i)
        }

        var rng = DeterministicRNG(seed: seed)
        var uBalanced: [Double] = []
        var invDBalanced: [Double] = []
        for binId in bins.keys.sorted() {
            guard var indices = bins[binId] else { continue }
            if indices.count > maxPerBin {
                // Partial Fisher-Yates without replacement
                for k in 0..<maxPerBin {
                    let j = k + rng.nextInt(upperBound: indices.count - k)
                    indices.swapAt(k, j)
                }
                indices.removeSubrange(maxPerBin..<indices.count)
            }
            for idx in indices {
                uBalanced.append(u[idx])
                invDBalanced.append(invD[idx])
            }
        }
        return (uBalanced, invDBalanced)
    }

    static func filterCalibrationOutliers(
        u: [Double],
        invD: [Double]
    ) -> (u: [Double], invD: [Double]) {
        let count = min(u.count, invD.count)
        guard count >= 20 else { return (Array(u.prefix(count)), Array(invD.prefix(count))) }

        guard let (alpha, beta) = fitHuberForwardLine(x: invD, y: u) else {
            return (Array(u.prefix(count)), Array(invD.prefix(count)))
        }
        guard abs(alpha) >= 1e-6, alpha < 0 else {
            return (Array(u.prefix(count)), Array(invD.prefix(count)))
        }

        let aInit = 1.0 / alpha
        let bInit = -beta / alpha

        var resU = [Double](repeating: 0, count: count)
        var resD = [Double](repeating: 0, count: count)
        for i in 0..<count {
            resU[i] = abs(u[i] - (alpha * invD[i] + beta))
            resD[i] = abs(invD[i] - (aInit * u[i] + bInit))
        }

        let madU = medianDouble(resU) * 1.4826
        let madD = medianDouble(resD) * 1.4826
        let threshU = max(0.05, 4.0 * madU)
        let threshD = max(0.60, 4.0 * madD)

        var uIn: [Double] = []
        var dIn: [Double] = []
        uIn.reserveCapacity(count)
        dIn.reserveCapacity(count)
        for i in 0..<count where resU[i] <= threshU && resD[i] <= threshD {
            uIn.append(u[i])
            dIn.append(invD[i])
        }

        if uIn.count >= max(20, count / 2) {
            return (uIn, dIn)
        }
        return (Array(u.prefix(count)), Array(invD.prefix(count)))
    }

    // MARK: - Step 3: Robust Affine & Regularized Quadratic Regression (Accelerate)

    /// Fits `1/d = a * u + b` via forward-unbiased Huber IRLS (`u = alpha * (1/d) + beta`, inverted).
    static func fitAffineHuberUnbiased(u: [Double], invD: [Double]) throws -> (a: Double, b: Double) {
        guard u.count == invD.count, u.count >= 3 else {
            throw FocusCalibrationError.insufficientSamples(min(u.count, invD.count))
        }
        guard let (alpha, beta) = fitHuberForwardLine(x: invD, y: u) else {
            throw FocusCalibrationError.degenerateFit("Huber forward regression failed to converge")
        }
        guard abs(alpha) >= 1e-6, alpha < 0 else {
            throw FocusCalibrationError.degenerateFit(String(format: "Non-physical affine slope alpha=%.5f", alpha))
        }
        return (1.0 / alpha, -beta / alpha)
    }

    /// Fits `1/d = a * u + b` via forward-unbiased deterministic RANSAC (`u = alpha * (1/d) + beta`, inverted).
    static func fitAffineRansacUnbiased(
        u: [Double],
        invD: [Double],
        residualThresholdU: Double = 0.025,
        seed: UInt64 = 42,
        iterations: Int = 250
    ) throws -> (a: Double, b: Double) {
        let count = min(u.count, invD.count)
        guard count >= 3 else {
            throw FocusCalibrationError.insufficientSamples(count)
        }

        var rng = DeterministicRNG(seed: seed)
        var bestInliers: [Int] = []

        for _ in 0..<iterations {
            let i = rng.nextInt(upperBound: count)
            let j = rng.nextInt(upperBound: count)
            if i == j { continue }
            let dx = invD[j] - invD[i]
            if abs(dx) < 1e-4 { continue }

            let alpha = (u[j] - u[i]) / dx
            guard alpha < -1e-6 else { continue }
            let beta = u[i] - alpha * invD[i]

            var inliers: [Int] = []
            inliers.reserveCapacity(count / 2)
            for k in 0..<count {
                if abs(u[k] - (alpha * invD[k] + beta)) <= residualThresholdU {
                    inliers.append(k)
                }
            }
            if inliers.count > bestInliers.count {
                bestInliers = inliers
            }
        }

        guard bestInliers.count >= 3 else {
            return try fitAffineHuberUnbiased(u: u, invD: invD)
        }

        let xIn = bestInliers.map { invD[$0] }
        let yIn = bestInliers.map { u[$0] }
        guard let (alpha, beta) = fitWeightedLine(x: xIn, y: yIn, weights: [Double](repeating: 1.0, count: xIn.count)) else {
            return try fitAffineHuberUnbiased(u: u, invD: invD)
        }
        guard abs(alpha) >= 1e-6, alpha < 0 else {
            throw FocusCalibrationError.degenerateFit(String(format: "Non-physical RANSAC slope alpha=%.5f", alpha))
        }
        return (1.0 / alpha, -beta / alpha)
    }

    /// Solves Ridge-regularized normal equations `(X^T X + lambda * diag(1, 0, 1)) [a, b, c]^T = X^T y`
    /// with `X = [u, 1, u^2]`, `y = invD`, using Accelerate `vDSP` + LAPACK `dgesv_`.
    static func fitRidgeQuadratic(
        u: [Double],
        invD: [Double],
        lambda: Double = 1e-2
    ) throws -> (a: Double, b: Double, c: Double) {
        let n = min(u.count, invD.count)
        guard n >= 4 else {
            throw FocusCalibrationError.insufficientSamples(n)
        }

        var u2 = [Double](repeating: 0, count: n)
        vDSP_vsqD(u, 1, &u2, 1, vDSP_Length(n))

        var sumU = 0.0
        var sumU2 = 0.0
        var sumU3 = 0.0
        var sumU4 = 0.0
        var sumY = 0.0
        var sumUY = 0.0
        var sumU2Y = 0.0

        vDSP_sveD(u, 1, &sumU, vDSP_Length(n))
        vDSP_sveD(u2, 1, &sumU2, vDSP_Length(n))
        vDSP_dotprD(u, 1, u2, 1, &sumU3, vDSP_Length(n))
        vDSP_dotprD(u2, 1, u2, 1, &sumU4, vDSP_Length(n))
        vDSP_sveD(invD, 1, &sumY, vDSP_Length(n))
        vDSP_dotprD(u, 1, invD, 1, &sumUY, vDSP_Length(n))
        vDSP_dotprD(u2, 1, invD, 1, &sumU2Y, vDSP_Length(n))

        let nd = Double(n)
        // Normal equations (X^T X + lambda * diag(1, 0, 1)) [a, b, c]^T = X^T y
        let matrix = simd_double3x3(columns: (
            SIMD3<Double>(sumU2 + lambda, sumU, sumU3),
            SIMD3<Double>(sumU, nd, sumU2),
            SIMD3<Double>(sumU3, sumU2, sumU4 + lambda)
        ))
        let det = simd_determinant(matrix)
        guard det.isFinite, abs(det) > 1e-12 else {
            throw FocusCalibrationError.degenerateFit("Singular quadratic normal equations (det=\(det))")
        }
        let coeffs = matrix.inverse * SIMD3<Double>(sumUY, sumY, sumU2Y)
        guard coeffs.x.isFinite, coeffs.y.isFinite, coeffs.z.isFinite else {
            throw FocusCalibrationError.degenerateFit("Non-finite quadratic coefficients")
        }
        return (coeffs.x, coeffs.y, coeffs.z)
    }

    // MARK: - Step 4: Monotonicity Validation & Safe Domain Clamping

    struct QuadraticDomainValidation: Sendable, Equatable {
        let isMonotonicFullDomain: Bool
        let isMonotonicObserved: Bool
        let safeUMin: Double
        let safeUMax: Double
        let wasClamped: Bool
    }

    static func validateQuadraticMonotonicity(
        a: Double,
        b: Double,
        c: Double,
        observedUMin: Double,
        observedUMax: Double,
        minDiopter: Double = 0.2,
        maxDiopter: Double = 4.0
    ) -> QuadraticDomainValidation {
        guard a.isFinite, b.isFinite, c.isFinite else {
            return QuadraticDomainValidation(
                isMonotonicFullDomain: false,
                isMonotonicObserved: false,
                safeUMin: 0,
                safeUMax: 1,
                wasClamped: false
            )
        }

        let obsLo = min(max(observedUMin, 0.0), 1.0)
        let obsHi = min(max(observedUMax, 0.0), 1.0)
        let derivEps = -1e-6

        func deriv(_ u: Double) -> Double { a + 2.0 * c * u }
        func invD(_ u: Double) -> Double { a * u + b + c * u * u }

        // Dense grid check over [0, 1]
        let steps = 200
        var fullValid = true
        for idx in 0...steps {
            let u = Double(idx) / Double(steps)
            if !(deriv(u) < derivEps) {
                fullValid = false
                break
            }
        }
        if fullValid {
            let d0 = invD(0.0)
            let d1 = invD(1.0)
            let loD = max(minDiopter, min(d0, d1))
            let hiD = min(maxDiopter, max(d0, d1))
            if loD.isFinite, hiD.isFinite, loD > 0, loD < hiD {
                return QuadraticDomainValidation(
                    isMonotonicFullDomain: true,
                    isMonotonicObserved: true,
                    safeUMin: 0.0,
                    safeUMax: 1.0,
                    wasClamped: false
                )
            }
        }

        // Check monotonicity across observed [obsLo, obsHi]
        let obsValid = (obsLo < obsHi) && (deriv(obsLo) < derivEps) && (deriv(obsHi) < derivEps)
        guard obsValid else {
            return QuadraticDomainValidation(
                isMonotonicFullDomain: false,
                isMonotonicObserved: false,
                safeUMin: obsLo,
                safeUMax: obsHi,
                wasClamped: false
            )
        }

        // Clamp [safeUMin, safeUMax] to largest contiguous monotonic sub-interval in [0, 1]
        // containing [obsLo, obsHi] where deriv(u) < -1e-6.
        var safeLo = 0.0
        var safeHi = 1.0
        if abs(c) > 1e-12 {
            let uTurn = (derivEps - a) / (2.0 * c)
            let margin = 1e-4
            if c > 0 {
                // Derivative increases with u; non-monotonic for u >= uTurn
                if uTurn < 1.0 {
                    safeHi = min(1.0, max(obsHi, uTurn - margin))
                }
            } else {
                // Derivative decreases with u; non-monotonic for u <= uTurn
                if uTurn > 0.0 {
                    safeLo = max(0.0, min(obsLo, uTurn + margin))
                }
            }
        }

        guard safeLo < safeHi,
              deriv(safeLo) < derivEps,
              deriv(safeHi) < derivEps else {
            return QuadraticDomainValidation(
                isMonotonicFullDomain: false,
                isMonotonicObserved: false,
                safeUMin: obsLo,
                safeUMax: obsHi,
                wasClamped: false
            )
        }

        let dLo = invD(safeLo)
        let dHi = invD(safeHi)
        let loD = max(minDiopter, min(dLo, dHi))
        let hiD = min(maxDiopter, max(dLo, dHi))
        guard loD.isFinite, hiD.isFinite, loD > 0, loD < hiD else {
            return QuadraticDomainValidation(
                isMonotonicFullDomain: false,
                isMonotonicObserved: false,
                safeUMin: obsLo,
                safeUMax: obsHi,
                wasClamped: false
            )
        }

        return QuadraticDomainValidation(
            isMonotonicFullDomain: false,
            isMonotonicObserved: true,
            safeUMin: safeLo,
            safeUMax: safeHi,
            wasClamped: (safeLo > 0.0 || safeHi < 1.0)
        )
    }

    // MARK: - Step 5: Fit Metrics & Candidate LUT Assembly

    static func computeFitMetrics(
        u: [Double],
        invDTrue: [Double],
        a: Double,
        b: Double,
        c: Double = 0.0,
        minDiopter: Double = 0.2,
        maxDiopter: Double = 4.0
    ) -> CalibrationFitMetrics {
        let n = min(u.count, invDTrue.count)
        guard n > 0 else {
            return CalibrationFitMetrics(r2Diopter: 0, rmseDiopter: 0, rmseMeters: 0, absRel: 0)
        }

        var meanTrue = 0.0
        for i in 0..<n {
            meanTrue += invDTrue[i]
        }
        meanTrue /= Double(n)

        var ssRes = 0.0
        var ssTot = 0.0
        var sumSqMeters = 0.0
        var sumAbsRel = 0.0

        for i in 0..<n {
            let predRaw = a * u[i] + b + c * u[i] * u[i]
            let errD = invDTrue[i] - predRaw
            ssRes += errD * errD
            let dev = invDTrue[i] - meanTrue
            ssTot += dev * dev

            let predClamped = min(max(predRaw, minDiopter), maxDiopter)
            let dPred = 1.0 / predClamped
            let dTrue = 1.0 / invDTrue[i]
            let errM = dPred - dTrue
            sumSqMeters += errM * errM
            sumAbsRel += abs(errM) / dTrue
        }

        let nd = Double(n)
        let r2 = ssTot > 1e-12 ? (1.0 - ssRes / ssTot) : 0.0
        let rmseD = sqrt(ssRes / nd)
        let rmseM = sqrt(sumSqMeters / nd)
        let absRel = sumAbsRel / nd
        return CalibrationFitMetrics(r2Diopter: r2, rmseDiopter: rmseD, rmseMeters: rmseM, absRel: absRel)
    }

    static func fitCurves(
        uAll: [Double],
        invDAll: [Double],
        deviceModel: String,
        machineId: String,
        cameraPosition: String = "back_wide",
        focusOperator: String = "modified_laplacian",
        filterMode: String = "guided",
        workingResolution: [Int] = [640, 480],
        breathingSlope: Double = -0.082,
        breathingIntercept: Double = 1.058,
        bundleSummaries: [CalibrationBundleSummary] = [],
        samplingConfig: CalibrationSamplingConfig = CalibrationSamplingConfig(),
        createdAt: Date = Date()
    ) throws -> FocusCalibrationFitResult {
        let rawCount = min(uAll.count, invDAll.count)
        guard rawCount >= 20 else {
            throw FocusCalibrationError.insufficientSamples(rawCount)
        }

        let rawCoverage = DiopterBandCoverage.compute(from: invDAll)
        let balanced = balanceSamplesByDiopter(
            u: uAll,
            invD: invDAll,
            binWidth: samplingConfig.diopterBinWidth,
            maxPerBin: samplingConfig.maxSamplesPerBin,
            seed: samplingConfig.randomSeed
        )
        let balancedCoverage = DiopterBandCoverage.compute(from: balanced.invD)
        let filtered = filterCalibrationOutliers(u: balanced.u, invD: balanced.invD)
        guard filtered.u.count >= 10 else {
            throw FocusCalibrationError.insufficientSamples(filtered.u.count)
        }

        let uFit = filtered.u
        let vFit = filtered.invD
        let minDiopter = 1.0 / Double(samplingConfig.maxDepthM)
        let maxDiopter = 1.0 / Double(samplingConfig.minDepthM)

        let (aHuber, bHuber) = try fitAffineHuberUnbiased(u: uFit, invD: vFit)
        let huberMetrics = computeFitMetrics(
            u: uFit,
            invDTrue: vFit,
            a: aHuber,
            b: bHuber,
            c: 0.0,
            minDiopter: minDiopter,
            maxDiopter: maxDiopter
        )

        let ransacPair = try? fitAffineRansacUnbiased(
            u: uFit,
            invD: vFit,
            residualThresholdU: samplingConfig.ransacResidualU,
            seed: samplingConfig.randomSeed
        )
        let aRansac = ransacPair?.a ?? aHuber
        let bRansac = ransacPair?.b ?? bHuber
        let ransacMetrics = computeFitMetrics(
            u: uFit,
            invDTrue: vFit,
            a: aRansac,
            b: bRansac,
            c: 0.0,
            minDiopter: minDiopter,
            maxDiopter: maxDiopter
        )

        let obsUMin = uFit.min() ?? 0.0
        let obsUMax = uFit.max() ?? 1.0

        // Fit Ridge-regularized quadratic with regularization ladder fallback if needed
        var quadResult: (a: Double, b: Double, c: Double, metrics: CalibrationFitMetrics, domain: QuadraticDomainValidation)?
        let lambdas = [samplingConfig.quadraticRidgeLambda, 5e-2, 2e-1, 1.0]
        var baseQuad: (a: Double, b: Double, c: Double, metrics: CalibrationFitMetrics, domain: QuadraticDomainValidation)?
        for lambda in lambdas {
            if let q = try? fitRidgeQuadratic(u: uFit, invD: vFit, lambda: lambda) {
                let qm = computeFitMetrics(
                    u: uFit,
                    invDTrue: vFit,
                    a: q.a,
                    b: q.b,
                    c: q.c,
                    minDiopter: minDiopter,
                    maxDiopter: maxDiopter
                )
                let qDom = validateQuadraticMonotonicity(
                    a: q.a,
                    b: q.b,
                    c: q.c,
                    observedUMin: obsUMin,
                    observedUMax: obsUMax,
                    minDiopter: minDiopter,
                    maxDiopter: maxDiopter
                )
                if baseQuad == nil {
                    baseQuad = (q.a, q.b, q.c, qm, qDom)
                }
                if qDom.isMonotonicFullDomain {
                    quadResult = (q.a, q.b, q.c, qm, qDom)
                    break
                } else if quadResult == nil && qDom.isMonotonicObserved {
                    quadResult = (q.a, q.b, q.c, qm, qDom)
                }
            }
        }
        let diagQuad = quadResult ?? baseQuad

        let isoTimestamp = SceneBundleWriter.makeISO8601String(date: createdAt)
        let scenesUsed = bundleSummaries.map(\.sceneId)

        let affineInvD0 = aHuber * 0.0 + bHuber
        let affineInvD1 = aHuber * 1.0 + bHuber
        let affineCovMinD = max(minDiopter, min(affineInvD0, affineInvD1))
        let affineCovMaxD = min(maxDiopter, max(affineInvD0, affineInvD1))

        let huberSummary = CalibrationLUT.ModelFitSummary(
            a: aHuber,
            b: bHuber,
            c: nil,
            r2Diopter: huberMetrics.r2Diopter,
            rmseDiopter: huberMetrics.rmseDiopter,
            rmseMeters: huberMetrics.rmseMeters,
            absRel: huberMetrics.absRel
        )
        let ransacSummary = CalibrationLUT.ModelFitSummary(
            a: aRansac,
            b: bRansac,
            c: nil,
            r2Diopter: ransacMetrics.r2Diopter,
            rmseDiopter: ransacMetrics.rmseDiopter,
            rmseMeters: ransacMetrics.rmseMeters,
            absRel: ransacMetrics.absRel
        )
        let quadSummary = diagQuad.map {
            CalibrationLUT.ModelFitSummary(
                a: $0.a,
                b: $0.b,
                c: $0.c,
                r2Diopter: $0.metrics.r2Diopter,
                rmseDiopter: $0.metrics.rmseDiopter,
                rmseMeters: $0.metrics.rmseMeters,
                absRel: $0.metrics.absRel
            )
        }

        let affineDiagnostics = CalibrationLUT.FitDiagnostics(
            method: "huber_unbiased",
            sampleCountRaw: rawCount,
            sampleCountBalanced: balanced.u.count,
            sampleCountFiltered: uFit.count,
            scenesUsed: scenesUsed,
            r2Diopter: huberMetrics.r2Diopter,
            rmseDiopter: huberMetrics.rmseDiopter,
            rmseMeters: huberMetrics.rmseMeters,
            absRel: huberMetrics.absRel,
            quadraticMonotonicFullDomain: diagQuad?.domain.isMonotonicFullDomain ?? false,
            isMonotonic: true,
            uCoverageMin: 0.0,
            uCoverageMax: 1.0,
            diopterCoverageMin: affineCovMinD,
            diopterCoverageMax: affineCovMaxD,
            nearCount: rawCoverage.nearCount,
            midCount: rawCoverage.midCount,
            farCount: rawCoverage.farCount,
            huberAffine: huberSummary,
            ransacAffine: ransacSummary,
            quadraticComparison: quadSummary
        )

        let affineLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: deviceModel,
            machineId: machineId,
            cameraPosition: cameraPosition,
            focusOperator: focusOperator,
            filterMode: filterMode,
            workingResolution: workingResolution,
            modelType: "affine_inv_depth",
            coefficients: .init(a: aHuber, b: bHuber, c: 0.0),
            domain: .init(
                uMin: 0.0,
                uMax: 1.0,
                minDepthM: Double(samplingConfig.minDepthM),
                maxDepthM: Double(samplingConfig.maxDepthM),
                minDiopter: minDiopter,
                maxDiopter: maxDiopter
            ),
            breathingPrior: .init(slope: breathingSlope, intercept: breathingIntercept),
            fitDiagnostics: affineDiagnostics,
            createdAtIso8601: isoTimestamp
        )

        var quadraticLUT: CalibrationLUT?
        var recommendedModelType = "affine_inv_depth"
        var chosenDiagnostics = affineDiagnostics
        var quadraticClamped = false

        if let q = quadResult, q.domain.isMonotonicObserved {
            let uLo = q.domain.safeUMin
            let uHi = q.domain.safeUMax
            let qInvLo = q.a * uLo + q.b + q.c * uLo * uLo
            let qInvHi = q.a * uHi + q.b + q.c * uHi * uHi
            let qCovMinD = max(minDiopter, min(qInvLo, qInvHi))
            let qCovMaxD = min(maxDiopter, max(qInvLo, qInvHi))
            quadraticClamped = q.domain.wasClamped

            let qDiag = CalibrationLUT.FitDiagnostics(
                method: "ridge_quadratic",
                sampleCountRaw: rawCount,
                sampleCountBalanced: balanced.u.count,
                sampleCountFiltered: uFit.count,
                scenesUsed: scenesUsed,
                r2Diopter: q.metrics.r2Diopter,
                rmseDiopter: q.metrics.rmseDiopter,
                rmseMeters: q.metrics.rmseMeters,
                absRel: q.metrics.absRel,
                quadraticMonotonicFullDomain: q.domain.isMonotonicFullDomain,
                isMonotonic: true,
                uCoverageMin: uLo,
                uCoverageMax: uHi,
                diopterCoverageMin: qCovMinD,
                diopterCoverageMax: qCovMaxD,
                nearCount: rawCoverage.nearCount,
                midCount: rawCoverage.midCount,
                farCount: rawCoverage.farCount,
                huberAffine: huberSummary,
                ransacAffine: ransacSummary,
                quadraticComparison: quadSummary
            )

            let candidateQuadLUT = CalibrationLUT(
                schemaVersion: "1.0",
                deviceModel: deviceModel,
                machineId: machineId,
                cameraPosition: cameraPosition,
                focusOperator: focusOperator,
                filterMode: filterMode,
                workingResolution: workingResolution,
                modelType: "quadratic_inv_depth",
                coefficients: .init(a: q.a, b: q.b, c: q.c),
                domain: .init(
                    uMin: uLo,
                    uMax: uHi,
                    minDepthM: Double(samplingConfig.minDepthM),
                    maxDepthM: Double(samplingConfig.maxDepthM),
                    minDiopter: minDiopter,
                    maxDiopter: maxDiopter
                ),
                breathingPrior: .init(slope: breathingSlope, intercept: breathingIntercept),
                fitDiagnostics: qDiag,
                createdAtIso8601: isoTimestamp
            )
            if candidateQuadLUT.calibratedDiopterRange != nil {
                quadraticLUT = candidateQuadLUT
                if q.metrics.rmseDiopter < huberMetrics.rmseDiopter * 0.90 {
                    recommendedModelType = "quadratic_inv_depth"
                    chosenDiagnostics = qDiag
                }
            }
        }

        return FocusCalibrationFitResult(
            affineLUT: affineLUT,
            quadraticLUT: quadraticLUT,
            recommendedModelType: recommendedModelType,
            diagnostics: chosenDiagnostics,
            rawCoverage: rawCoverage,
            balancedCoverage: balancedCoverage,
            bundleSummaries: bundleSummaries,
            quadraticDomainClamped: quadraticClamped
        )
    }

    // MARK: - Private Math Helpers

    private static func fitHuberForwardLine(
        x: [Double],
        y: [Double],
        epsilon: Double = 1.35,
        maxIterations: Int = 40
    ) -> (alpha: Double, beta: Double)? {
        let count = min(x.count, y.count)
        guard count >= 2 else { return nil }

        var weights = [Double](repeating: 1.0, count: count)
        guard var line = fitWeightedLine(x: x, y: y, weights: weights) else { return nil }

        var residuals = [Double](repeating: 0, count: count)
        for _ in 0..<maxIterations {
            for i in 0..<count {
                residuals[i] = abs(y[i] - (line.alpha * x[i] + line.beta))
            }
            let sigma = max(1.4826 * medianDouble(residuals), 1e-6)
            let delta = epsilon * sigma
            for i in 0..<count {
                let r = residuals[i]
                weights[i] = (r <= delta) ? 1.0 : (delta / r)
            }
            guard let updated = fitWeightedLine(x: x, y: y, weights: weights) else { break }
            let diff = abs(updated.alpha - line.alpha) + abs(updated.beta - line.beta)
            line = updated
            if diff < 1e-8 { break }
        }
        return line
    }

    private static func fitWeightedLine(
        x: [Double],
        y: [Double],
        weights: [Double]
    ) -> (alpha: Double, beta: Double)? {
        let count = min(x.count, min(y.count, weights.count))
        guard count >= 2 else { return nil }

        var sw = 0.0
        var swx = 0.0
        var swy = 0.0
        for i in 0..<count {
            let w = weights[i]
            sw += w
            swx += w * x[i]
            swy += w * y[i]
        }
        guard sw > 1e-12 else { return nil }
        let mx = swx / sw
        let my = swy / sw

        var num = 0.0
        var den = 0.0
        for i in 0..<count {
            let dx = x[i] - mx
            num += weights[i] * dx * (y[i] - my)
            den += weights[i] * dx * dx
        }
        guard den > 1e-12 else { return nil }
        let alpha = num / den
        let beta = my - alpha * mx
        guard alpha.isFinite, beta.isFinite else { return nil }
        return (alpha, beta)
    }

    private static func reflect101(_ idx: Int, _ len: Int) -> Int {
        guard len > 1 else { return 0 }
        var x = idx
        while x < 0 || x >= len {
            if x < 0 { x = -x }
            if x >= len { x = 2 * len - 2 - x }
        }
        return x
    }

    private static func medianDouble(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 {
            return sorted[mid]
        }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    private static func medianFloat(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 {
            return sorted[mid]
        }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}
