import CoreGraphics
import Foundation
import ImageIO
import UIKit

enum SceneBundleInputError: LocalizedError, Equatable {
    case missingMetadata(URL)
    case missingReferenceRGB(URL)
    case invalidReferenceRGB(URL)
    case missingDepthSource(String)
    case invalidDepthData(String)

    var errorDescription: String? {
        switch self {
        case .missingMetadata(let url):
            return "Missing metadata.json at \(url.path)"
        case .missingReferenceRGB(let url):
            return "Missing reference RGB image at \(url.path)"
        case .invalidReferenceRGB(let url):
            return "Failed to decode reference RGB image at \(url.path)"
        case .missingDepthSource(let detail):
            return "Missing depth source: \(detail)"
        case .invalidDepthData(let detail):
            return "Invalid depth data: \(detail)"
        }
    }
}

struct DepthMap2D: Sendable, Equatable {
    let values: [Float]
    let width: Int
    let height: Int
    let confidence: [UInt8]?
    let minConfidence: UInt8

    init(
        values: [Float],
        width: Int,
        height: Int,
        confidence: [UInt8]? = nil,
        minConfidence: UInt8 = 1
    ) {
        self.values = values
        self.width = width
        self.height = height
        self.confidence = confidence
        self.minConfidence = minConfidence
    }

    var isValidDimensions: Bool {
        width > 0 && height > 0 && values.count == width * height
            && (confidence == nil || confidence?.count == width * height)
    }

    func valueIfValid(x: Int, y: Int) -> Float? {
        guard x >= 0, x < width, y >= 0, y < height else { return nil }
        let idx = y * width + x
        guard idx < values.count else { return nil }
        if let confidence, idx < confidence.count, confidence[idx] < minConfidence {
            return nil
        }
        let v = values[idx]
        guard v.isFinite, v > 0 else { return nil }
        return v
    }

    func finitePositiveRange(lowerPercentile: Double = 0.02, upperPercentile: Double = 0.98) -> (min: Float, max: Float) {
        var valid: [Float] = []
        valid.reserveCapacity(values.count)
        for i in 0..<min(values.count, width * height) {
            if let confidence, i < confidence.count, confidence[i] < minConfidence {
                continue
            }
            let v = values[i]
            if v.isFinite, v > 0 {
                valid.append(v)
            }
        }
        guard !valid.isEmpty else {
            return (0.25, 5.0)
        }
        valid.sort()
        let loIdx = min(max(Int(Double(valid.count - 1) * lowerPercentile), 0), valid.count - 1)
        let hiIdx = min(max(Int(Double(valid.count - 1) * upperPercentile), loIdx), valid.count - 1)
        let lo = valid[loIdx]
        let hi = max(valid[hiIdx], lo + 0.05)
        return (lo, hi)
    }
}

struct DepthPatchStats: Sendable, Equatable {
    let medianMeters: Double
    let iqrMeters: Double
    let validCount: Int
    let totalCount: Int

    var validRatio: Double {
        totalCount > 0 ? Double(validCount) / Double(totalCount) : 0.0
    }
}

enum DepthPatchSampler {
    /// Maps normalized `[0, 1]` coordinates (relative to `referenceWidth x referenceHeight`) onto `depthMap`
    /// and computes the median over valid positive finite depth samples within `patchRadius`.
    static func samplePatch(
        in depthMap: DepthMap2D,
        normalizedXY: [Double],
        patchRadius: Int,
        referenceWidth: Int,
        referenceHeight: Int
    ) -> DepthPatchStats? {
        guard normalizedXY.count >= 2, depthMap.isValidDimensions else { return nil }

        let nx = min(max(normalizedXY[0], 0.0), 1.0)
        let ny = min(max(normalizedXY[1], 0.0), 1.0)
        guard nx.isFinite, ny.isFinite else { return nil }

        let w = depthMap.width
        let h = depthMap.height
        let cx = nx * Double(max(w - 1, 0))
        let cy = ny * Double(max(h - 1, 0))

        let radiusPx = max(patchRadius, 0)
        let refW = Double(max(referenceWidth, 1))
        let refH = Double(max(referenceHeight, 1))
        let rx = Double(radiusPx) * Double(w) / refW
        let ry = Double(radiusPx) * Double(h) / refH

        var validSamples: [Float] = []
        var totalSamples = 0

        if radiusPx == 0 || (rx < 0.75 && ry < 0.75) {
            let px = min(max(Int(cx.rounded()), 0), w - 1)
            let py = min(max(Int(cy.rounded()), 0), h - 1)
            totalSamples = 1
            if let v = depthMap.valueIfValid(x: px, y: py) {
                validSamples.append(v)
            }
        } else {
            let minX = max(0, Int(floor(cx - rx)))
            let maxX = min(w - 1, Int(ceil(cx + rx)))
            let minY = max(0, Int(floor(cy - ry)))
            let maxY = min(h - 1, Int(ceil(cy + ry)))
            let effRx = max(rx, 0.5)
            let effRy = max(ry, 0.5)

            for py in minY...maxY {
                let dy = (Double(py) - cy) / effRy
                for px in minX...maxX {
                    let dx = (Double(px) - cx) / effRx
                    if dx * dx + dy * dy <= 1.0 {
                        totalSamples += 1
                        if let v = depthMap.valueIfValid(x: px, y: py) {
                            validSamples.append(v)
                        }
                    }
                }
            }
        }

        guard !validSamples.isEmpty else { return nil }
        validSamples.sort()
        let median = percentile(sorted: validSamples, q: 0.5)
        let q25 = percentile(sorted: validSamples, q: 0.25)
        let q75 = percentile(sorted: validSamples, q: 0.75)
        return DepthPatchStats(
            medianMeters: Double(median),
            iqrMeters: Double(max(0, q75 - q25)),
            validCount: validSamples.count,
            totalCount: totalSamples
        )
    }

    static func sampleMedianDepth(
        in depthMap: DepthMap2D,
        normalizedXY: [Double],
        patchRadius: Int,
        referenceWidth: Int,
        referenceHeight: Int
    ) -> Double? {
        samplePatch(
            in: depthMap,
            normalizedXY: normalizedXY,
            patchRadius: patchRadius,
            referenceWidth: referenceWidth,
            referenceHeight: referenceHeight
        )?.medianMeters
    }

    private static func percentile(sorted: [Float], q: Double) -> Float {
        guard !sorted.isEmpty else { return 0 }
        if sorted.count == 1 { return sorted[0] }
        let pos = q * Double(sorted.count - 1)
        let lo = Int(floor(pos))
        let hi = Int(ceil(pos))
        if lo == hi { return sorted[lo] }
        let frac = Float(pos - Double(lo))
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

struct SoMMarker: Codable, Sendable, Equatable, Identifiable {
    let id: Int
    let normalizedXY: [Double]
    let patchRadius: Int
    let dffDepthM: Double?
    let lidarDepthM: Double?

    enum CodingKeys: String, CodingKey {
        case id
        case normalizedXY = "normalized_xy"
        case patchRadius = "patch_radius"
        case dffDepthM = "dff_depth_m"
        case lidarDepthM = "lidar_depth_m"
    }

    init(
        id: Int,
        normalizedXY: [Double],
        patchRadius: Int,
        dffDepthM: Double?,
        lidarDepthM: Double?
    ) {
        self.id = id
        self.normalizedXY = normalizedXY
        self.patchRadius = patchRadius
        self.dffDepthM = dffDepthM
        self.lidarDepthM = lidarDepthM
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(normalizedXY, forKey: .normalizedXY)
        try container.encode(patchRadius, forKey: .patchRadius)
        // Always emit explicit null when a depth source has no valid samples.
        try container.encode(dffDepthM, forKey: .dffDepthM)
        try container.encode(lidarDepthM, forKey: .lidarDepthM)
    }

    func depthMeters(for source: DepthSource) -> Double? {
        switch source {
        case .rgbOnly:
            return nil
        case .dff:
            return dffDepthM
        case .lidar:
            return lidarDepthM
        }
    }
}

struct SoMAnnotationSet: Codable, Sendable, Equatable {
    static let currentSchemaVersion = "1.0"

    let schemaVersion: String
    let sceneId: String
    let referenceWidth: Int
    let referenceHeight: Int
    let defaultPatchRadius: Int
    let updatedAtIso8601: String
    let markers: [SoMMarker]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sceneId = "scene_id"
        case referenceWidth = "reference_width"
        case referenceHeight = "reference_height"
        case defaultPatchRadius = "default_patch_radius"
        case updatedAtIso8601 = "updated_at_iso8601"
        case markers
    }

    init(
        schemaVersion: String = SoMAnnotationSet.currentSchemaVersion,
        sceneId: String,
        referenceWidth: Int,
        referenceHeight: Int,
        defaultPatchRadius: Int,
        updatedAtIso8601: String = SceneBundleWriter.makeISO8601String(date: Date()),
        markers: [SoMMarker]
    ) {
        self.schemaVersion = schemaVersion
        self.sceneId = sceneId
        self.referenceWidth = referenceWidth
        self.referenceHeight = referenceHeight
        self.defaultPatchRadius = defaultPatchRadius
        self.updatedAtIso8601 = updatedAtIso8601
        self.markers = markers
    }
}

enum SoMAnnotationStore {
    static let filename = "som_markers.json"

    static func fileURL(in bundleURL: URL) -> URL {
        bundleURL.appendingPathComponent(filename)
    }

    static func save(_ annotationSet: SoMAnnotationSet, to bundleURL: URL) throws {
        try FileManager.default.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(annotationSet)
        try data.write(to: fileURL(in: bundleURL), options: .atomic)
    }

    static func load(from bundleURL: URL) throws -> SoMAnnotationSet? {
        let url = fileURL(in: bundleURL)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(SoMAnnotationSet.self, from: data)
    }

    /// Re-indexes markers sequentially `1...markers.count` without altering coordinates or sampled depths.
    static func reindexed(_ markers: [SoMMarker]) -> [SoMMarker] {
        markers.enumerated().map { index, marker in
            SoMMarker(
                id: index + 1,
                normalizedXY: marker.normalizedXY,
                patchRadius: marker.patchRadius,
                dffDepthM: marker.dffDepthM,
                lidarDepthM: marker.lidarDepthM
            )
        }
    }
}

enum SoMAutoMarkerGenerator {
    struct CandidateSample {
        let normalizedXY: [Double]
        let lidarDepthM: Double?
        let lidarValidCount: Int
        let dffDepthM: Double?
        let dffValidCount: Int
    }

    /// Deterministically picks up to `maxMarkers` well-spaced markers backed by valid LiDAR (and DfF) patches.
    static func generateMarkers(
        for bundle: SceneBundleV1Input,
        maxMarkers: Int = 3,
        patchRadius: Int = 16
    ) -> [SoMMarker] {
        let targetCount = max(1, maxMarkers)
        let gridSteps = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
        let lidarTarget = bundle.alignedLidarDepth ?? bundle.lidarDepth

        var candidates: [CandidateSample] = []
        candidates.reserveCapacity(gridSteps.count * gridSteps.count)
        for ny in gridSteps {
            for nx in gridSteps {
                let xy = [nx, ny]
                let lidarStats = lidarTarget.flatMap {
                    DepthPatchSampler.samplePatch(
                        in: $0,
                        normalizedXY: xy,
                        patchRadius: patchRadius,
                        referenceWidth: bundle.referenceWidth,
                        referenceHeight: bundle.referenceHeight
                    )
                }
                let dffStats = bundle.dffDepth.flatMap {
                    DepthPatchSampler.samplePatch(
                        in: $0,
                        normalizedXY: xy,
                        patchRadius: patchRadius,
                        referenceWidth: bundle.referenceWidth,
                        referenceHeight: bundle.referenceHeight
                    )
                }
                candidates.append(
                    CandidateSample(
                        normalizedXY: xy,
                        lidarDepthM: lidarStats?.medianMeters,
                        lidarValidCount: lidarStats?.validCount ?? 0,
                        dffDepthM: dffStats?.medianMeters,
                        dffValidCount: dffStats?.validCount ?? 0
                    )
                )
            }
        }

        // Prefer candidates with solid LiDAR coverage and valid DfF depth, sorted deterministically by depth & coverage.
        let lidarCandidates = candidates
            .filter { $0.lidarDepthM != nil && $0.lidarValidCount >= 4 }
            .sorted { lhs, rhs in
                let lhsHasDff = lhs.dffDepthM != nil
                let rhsHasDff = rhs.dffDepthM != nil
                if lhsHasDff != rhsHasDff { return lhsHasDff }
                if lhs.lidarValidCount != rhs.lidarValidCount { return lhs.lidarValidCount > rhs.lidarValidCount }
                return (lhs.lidarDepthM ?? 0) < (rhs.lidarDepthM ?? 0)
            }

        var chosen: [CandidateSample] = []
        func selectFrom(
            _ pool: [CandidateSample],
            minScreenDist: Double,
            minDepthGapM: Double,
            useLidarDepth: Bool
        ) {
            for cand in pool {
                if chosen.count >= targetCount { break }
                let cx = cand.normalizedXY[0]
                let cy = cand.normalizedXY[1]
                let candDepth = useLidarDepth ? cand.lidarDepthM : cand.dffDepthM
                let tooCloseInScreen = chosen.contains { existing in
                    let dx = existing.normalizedXY[0] - cx
                    let dy = existing.normalizedXY[1] - cy
                    return hypot(dx, dy) < minScreenDist
                }
                if tooCloseInScreen { continue }
                if minDepthGapM > 0, let d = candDepth {
                    let tooCloseInDepth = chosen.contains { existing in
                        guard let ed = (useLidarDepth ? existing.lidarDepthM : existing.dffDepthM) else { return false }
                        return abs(ed - d) < minDepthGapM
                    }
                    if tooCloseInDepth { continue }
                }
                chosen.append(cand)
            }
        }

        // Tier 1: strong spatial + metric separation on LiDAR
        selectFrom(lidarCandidates, minScreenDist: 0.19, minDepthGapM: 0.15, useLidarDepth: true)
        // Tier 2: relax metric separation if the scene is relatively planar
        if chosen.count < targetCount {
            selectFrom(lidarCandidates, minScreenDist: 0.18, minDepthGapM: 0.05, useLidarDepth: true)
        }
        // Tier 3: relax spatial separation on LiDAR
        if chosen.count < targetCount {
            selectFrom(lidarCandidates, minScreenDist: 0.11, minDepthGapM: 0.0, useLidarDepth: true)
        }

        // Tier 4: fallback to DfF candidates (for bundles without LiDAR returns)
        if chosen.count < targetCount {
            let dffCandidates = candidates
                .filter { $0.dffDepthM != nil && $0.dffValidCount >= 4 }
                .sorted { $0.dffValidCount > $1.dffValidCount }
            selectFrom(dffCandidates, minScreenDist: 0.18, minDepthGapM: 0.10, useLidarDepth: false)
            if chosen.count < targetCount {
                selectFrom(dffCandidates, minScreenDist: 0.11, minDepthGapM: 0.0, useLidarDepth: false)
            }
        }

        // Tier 5: ultimate geometric fallback if both depth maps are empty
        let fallbackCoords: [[Double]] = [[0.28, 0.45], [0.50, 0.55], [0.72, 0.40]]
        for xy in fallbackCoords where chosen.count < targetCount {
            let tooClose = chosen.contains { hypot($0.normalizedXY[0] - xy[0], $0.normalizedXY[1] - xy[1]) < 0.10 }
            if !tooClose {
                chosen.append(
                    CandidateSample(
                        normalizedXY: xy,
                        lidarDepthM: nil,
                        lidarValidCount: 0,
                        dffDepthM: nil,
                        dffValidCount: 0
                    )
                )
            }
        }

        return chosen.prefix(targetCount).enumerated().map { index, sample in
            bundle.makeMarker(
                id: index + 1,
                normalizedXY: sample.normalizedXY,
                patchRadius: patchRadius
            )
        }
    }

    /// Loads existing `som_markers.json` when it contains at least 2 markers; otherwise generates and saves `[1]..[3]`.
    static func loadOrCreateMarkers(
        for bundle: SceneBundleV1Input,
        defaultPatchRadius: Int = 16
    ) throws -> (markers: [SoMMarker], autoGenerated: Bool) {
        if let existing = try SoMAnnotationStore.load(from: bundle.bundleURL),
           existing.markers.count >= 2 {
            return (existing.markers, false)
        }
        let generated = generateMarkers(for: bundle, maxMarkers: 3, patchRadius: defaultPatchRadius)
        let set = SoMAnnotationSet(
            sceneId: bundle.sceneId,
            referenceWidth: bundle.referenceWidth,
            referenceHeight: bundle.referenceHeight,
            defaultPatchRadius: defaultPatchRadius,
            markers: generated
        )
        try SoMAnnotationStore.save(set, to: bundle.bundleURL)
        return (generated, true)
    }
}

struct SceneBundleV1Input: Sendable {
    let sceneId: String
    let bundleURL: URL
    let metadata: SceneBundleMetadata?
    let referenceRGB: CGImage
    let referenceWidth: Int
    let referenceHeight: Int
    let dffDepth: DepthMap2D?
    let lidarDepth: DepthMap2D?
    let alignedLidarDepth: DepthMap2D?

    init(
        sceneId: String,
        bundleURL: URL,
        metadata: SceneBundleMetadata? = nil,
        referenceRGB: CGImage,
        dffDepth: DepthMap2D? = nil,
        lidarDepth: DepthMap2D? = nil,
        alignedLidarDepth: DepthMap2D? = nil
    ) {
        self.sceneId = sceneId
        self.bundleURL = bundleURL
        self.metadata = metadata
        self.referenceRGB = referenceRGB
        self.referenceWidth = referenceRGB.width
        self.referenceHeight = referenceRGB.height
        self.dffDepth = dffDepth
        self.lidarDepth = lidarDepth
        self.alignedLidarDepth = alignedLidarDepth ?? lidarDepth
    }

    func depthMap(for source: DepthSource) -> DepthMap2D? {
        switch source {
        case .rgbOnly:
            return nil
        case .dff:
            return dffDepth
        case .lidar:
            return alignedLidarDepth ?? lidarDepth
        }
    }

    func makeMarker(
        id: Int,
        normalizedXY: [Double],
        patchRadius: Int
    ) -> SoMMarker {
        let clampedXY = [
            min(max(normalizedXY.first ?? 0.5, 0.0), 1.0),
            min(max(normalizedXY.dropFirst().first ?? 0.5, 0.0), 1.0)
        ]
        let dff = dffDepth.flatMap {
            DepthPatchSampler.sampleMedianDepth(
                in: $0,
                normalizedXY: clampedXY,
                patchRadius: patchRadius,
                referenceWidth: referenceWidth,
                referenceHeight: referenceHeight
            )
        }
        let lidarTarget = alignedLidarDepth ?? lidarDepth
        let lidar = lidarTarget.flatMap {
            DepthPatchSampler.sampleMedianDepth(
                in: $0,
                normalizedXY: clampedXY,
                patchRadius: patchRadius,
                referenceWidth: referenceWidth,
                referenceHeight: referenceHeight
            )
        }
        return SoMMarker(
            id: id,
            normalizedXY: clampedXY,
            patchRadius: patchRadius,
            dffDepthM: dff,
            lidarDepthM: lidar
        )
    }

    func resampleMarkers(_ markers: [SoMMarker], patchRadius: Int? = nil) -> [SoMMarker] {
        markers.enumerated().map { idx, m in
            makeMarker(
                id: idx + 1,
                normalizedXY: m.normalizedXY,
                patchRadius: patchRadius ?? m.patchRadius
            )
        }
    }
}

enum SceneBundleV1Reader {
    static func load(bundleURL: URL) throws -> SceneBundleV1Input {
        let fm = FileManager.default
        let metadataURL = bundleURL.appendingPathComponent("metadata.json")
        let metadata: SceneBundleMetadata?
        if fm.fileExists(atPath: metadataURL.path) {
            let data = try Data(contentsOf: metadataURL)
            metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: data)
        } else {
            metadata = nil
        }

        let refFilename = metadata?.lidar.referenceRgbFile ?? "rgb_reference.png"
        let refURL = bundleURL.appendingPathComponent(refFilename)
        guard fm.fileExists(atPath: refURL.path) else {
            throw SceneBundleInputError.missingReferenceRGB(refURL)
        }
        guard let refCG = loadCGImage(at: refURL) else {
            throw SceneBundleInputError.invalidReferenceRGB(refURL)
        }

        let rgbW = metadata?.intrinsics.rgb.width ?? refCG.width
        let rgbH = metadata?.intrinsics.rgb.height ?? refCG.height

        let dffURL = bundleURL.appendingPathComponent("dff_depth.bin")
        let dffMap: DepthMap2D?
        if fm.fileExists(atPath: dffURL.path) {
            let values = try readFloat32Binary(
                url: dffURL,
                expectedWidth: rgbW,
                expectedHeight: rgbH
            )
            dffMap = DepthMap2D(values: values, width: rgbW, height: rgbH)
        } else {
            dffMap = nil
        }

        let lidarFilename = metadata?.lidar.depthFile ?? "lidar_depth.bin"
        let lidarURL = bundleURL.appendingPathComponent(lidarFilename)
        let lidarMap: DepthMap2D?
        let alignedLidarMap: DepthMap2D?

        if fm.fileExists(atPath: lidarURL.path),
           let lidarMeta = metadata?.lidar {
            let values = try readFloat32Binary(
                url: lidarURL,
                expectedWidth: lidarMeta.width,
                expectedHeight: lidarMeta.height
            )
            let confURL = bundleURL.appendingPathComponent(lidarMeta.confidenceFile)
            let conf: [UInt8]?
            if fm.fileExists(atPath: confURL.path) {
                let confBytes = [UInt8](try Data(contentsOf: confURL))
                conf = confBytes.count == lidarMeta.width * lidarMeta.height ? confBytes : nil
            } else {
                conf = nil
            }
            lidarMap = DepthMap2D(
                values: values,
                width: lidarMeta.width,
                height: lidarMeta.height,
                confidence: conf,
                minConfidence: 1
            )

            if let intrinsics = metadata?.intrinsics {
                let confForProj = conf ?? [UInt8](repeating: 2, count: values.count)
                let projected = DepthMetricsAndPreview.projectLidarToRGBGrid(
                    lidarDepth: values,
                    lidarConfidence: confForProj,
                    lidarIntrinsics: intrinsics.lidar,
                    rgbIntrinsics: intrinsics.rgb,
                    targetWidth: rgbW,
                    targetHeight: rgbH
                )
                alignedLidarMap = DepthMap2D(
                    values: projected.depth,
                    width: rgbW,
                    height: rgbH,
                    confidence: projected.confidence,
                    minConfidence: 1
                )
            } else {
                alignedLidarMap = lidarMap
            }
        } else {
            lidarMap = nil
            alignedLidarMap = nil
        }

        let sceneId = metadata?.sceneId ?? bundleURL.lastPathComponent
        return SceneBundleV1Input(
            sceneId: sceneId,
            bundleURL: bundleURL,
            metadata: metadata,
            referenceRGB: refCG,
            dffDepth: dffMap,
            lidarDepth: lidarMap,
            alignedLidarDepth: alignedLidarMap
        )
    }

    static func loadCGImage(at url: URL) -> CGImage? {
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
           let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) {
            return cg
        }
        return UIImage(contentsOfFile: url.path)?.cgImage
    }

    private static func readFloat32Binary(url: URL, expectedWidth: Int, expectedHeight: Int) throws -> [Float] {
        guard expectedWidth > 0, expectedHeight > 0 else {
            throw SceneBundleInputError.invalidDepthData("Invalid dimensions \(expectedWidth)x\(expectedHeight)")
        }
        return try DffDepthBinary.read(from: url, width: expectedWidth, height: expectedHeight)
    }
}
