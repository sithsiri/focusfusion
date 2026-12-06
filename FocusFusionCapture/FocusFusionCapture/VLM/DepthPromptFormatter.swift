import CoreGraphics
import Foundation
import UIKit

enum DepthCondition: String, Codable, CaseIterable, Sendable {
    case rgbOnly = "rgb_only"
    case visualColormap = "visual_colormap"
    case metricPrompt = "metric_prompt"

    var displayName: String {
        switch self {
        case .rgbOnly:
            return "RGB Only"
        case .visualColormap:
            return "Visual Colormap"
        case .metricPrompt:
            return "Metric Prompt"
        }
    }
}

enum DepthSource: String, Codable, CaseIterable, Sendable {
    case rgbOnly = "rgb_only"
    case dff = "dff"
    case lidar = "lidar"

    var displayName: String {
        switch self {
        case .rgbOnly:
            return "RGB"
        case .dff:
            return "DfF"
        case .lidar:
            return "LiDAR"
        }
    }
}

struct EvaluationConditionPair: Hashable, Sendable, Identifiable {
    let condition: DepthCondition
    let depthSource: DepthSource

    var id: String { "\(condition.rawValue)__\(depthSource.rawValue)" }

    var label: String {
        if condition == .rgbOnly {
            return "rgb_only"
        }
        return "\(condition.rawValue) (\(depthSource.displayName))"
    }

    /// Canonical 5-condition ablation suite for on-device evaluation.
    static let allFive: [EvaluationConditionPair] = [
        EvaluationConditionPair(condition: .rgbOnly, depthSource: .rgbOnly),
        EvaluationConditionPair(condition: .visualColormap, depthSource: .dff),
        EvaluationConditionPair(condition: .visualColormap, depthSource: .lidar),
        EvaluationConditionPair(condition: .metricPrompt, depthSource: .dff),
        EvaluationConditionPair(condition: .metricPrompt, depthSource: .lidar),
    ]
}

enum DepthPromptFormatterError: LocalizedError, Equatable {
    case incompatibleConditionAndSource(condition: DepthCondition, depthSource: DepthSource)
    case missingDepthSource(DepthSource)
    case failedToRenderComposite

    var errorDescription: String? {
        switch self {
        case .incompatibleConditionAndSource(let condition, let depthSource):
            return "Incompatible depth encoding configuration: condition '\(condition.rawValue)' cannot be paired with depth source '\(depthSource.rawValue)'."
        case .missingDepthSource(let depthSource):
            return "Required depth source '\(depthSource.rawValue)' is missing from the Scene Bundle."
        case .failedToRenderComposite:
            return "Failed to render side-by-side RGB and Turbo depth composite image."
        }
    }
}

struct FormattedVQAInput: Sendable {
    let condition: DepthCondition
    let depthSource: DepthSource
    let images: [CGImage]
    let promptText: String
    let metricSummary: String?
    let isCompositeImage: Bool
    let depthRangeMeters: (min: Float, max: Float)?
}

enum DepthPromptFormatter {
    static func validate(condition: DepthCondition, depthSource: DepthSource) throws {
        switch (condition, depthSource) {
        case (.rgbOnly, .rgbOnly),
             (.visualColormap, .dff),
             (.visualColormap, .lidar),
             (.metricPrompt, .dff),
             (.metricPrompt, .lidar):
            return
        default:
            throw DepthPromptFormatterError.incompatibleConditionAndSource(
                condition: condition,
                depthSource: depthSource
            )
        }
    }

    static func format(
        bundle: SceneBundleV1Input,
        markers: [SoMMarker],
        question: String,
        condition: DepthCondition,
        depthSource: DepthSource,
        supportsMultipleImages: Bool,
        maxLongEdge: Int? = 896,
        preferLiveBundleDepths: Bool = false
    ) throws -> FormattedVQAInput {
        try validate(condition: condition, depthSource: depthSource)

        let trimmedQuestion = question.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedMarkers = resolveMarkerDepthsIfNeeded(
            markers: markers,
            bundle: bundle,
            preferLiveBundleDepths: preferLiveBundleDepths
        )
        let markedRGBBase = SoMMarkerRenderer.render(
            markers: resolvedMarkers,
            onto: bundle.referenceRGB,
            referenceWidth: bundle.referenceWidth
        )
        let markedRGB = resizeIfNeeded(markedRGBBase, maxLongEdge: maxLongEdge)

        switch condition {
        case .rgbOnly:
            return FormattedVQAInput(
                condition: condition,
                depthSource: depthSource,
                images: [markedRGB],
                promptText: trimmedQuestion,
                metricSummary: nil,
                isCompositeImage: false,
                depthRangeMeters: nil
            )

        case .visualColormap:
            guard let depthMap = bundle.depthMap(for: depthSource) else {
                throw DepthPromptFormatterError.missingDepthSource(depthSource)
            }

            let targetSize = CGSize(width: markedRGB.width, height: markedRGB.height)
            let colorized = try TurboDepthColorizer.colorize(
                depthMap: depthMap,
                sourceLabel: depthSource.displayName,
                markers: resolvedMarkers,
                referenceWidth: bundle.referenceWidth,
                outputSize: targetSize
            )

            if supportsMultipleImages {
                let prompt = """
                Image 1 is the marked RGB photo. Image 2 is the aligned \(depthSource.displayName) depth map (Turbo colormap with meter scale bar) sharing identical [1], [2], ... markers.
                Question: \(trimmedQuestion)
                """
                return FormattedVQAInput(
                    condition: condition,
                    depthSource: depthSource,
                    images: [markedRGB, colorized.image],
                    promptText: prompt,
                    metricSummary: nil,
                    isCompositeImage: false,
                    depthRangeMeters: (colorized.minMeters, colorized.maxMeters)
                )
            } else {
                let composite = try makeSideBySideComposite(
                    leftRGB: markedRGB,
                    rightDepthWithLegend: colorized.image
                )
                let prompt = """
                Left shows the marked RGB photo; right shows the aligned \(depthSource.displayName) depth map (Turbo colormap with meter scale bar) with matching [1], [2], ... markers.
                Question: \(trimmedQuestion)
                """
                return FormattedVQAInput(
                    condition: condition,
                    depthSource: depthSource,
                    images: [composite],
                    promptText: prompt,
                    metricSummary: nil,
                    isCompositeImage: true,
                    depthRangeMeters: (colorized.minMeters, colorized.maxMeters)
                )
            }

        case .metricPrompt:
            guard bundle.depthMap(for: depthSource) != nil else {
                throw DepthPromptFormatterError.missingDepthSource(depthSource)
            }
            let metricSummary = formatMetricSummary(markers: resolvedMarkers, source: depthSource)
            let prompt: String
            if metricSummary.isEmpty {
                prompt = trimmedQuestion
            } else {
                prompt = """
                Depths (\(depthSource.displayName)): \(metricSummary)
                Question: \(trimmedQuestion)
                """
            }
            return FormattedVQAInput(
                condition: condition,
                depthSource: depthSource,
                images: [markedRGB],
                promptText: prompt,
                metricSummary: metricSummary,
                isCompositeImage: false,
                depthRangeMeters: nil
            )
        }
    }

    static func formatMetricSummary(markers: [SoMMarker], source: DepthSource) -> String {
        markers.map { marker in
            if let depthM = marker.depthMeters(for: source), depthM.isFinite, depthM > 0 {
                return String(format: "[%d]: %.2fm", marker.id, depthM)
            } else {
                return "[\(marker.id)]: N/A"
            }
        }
        .joined(separator: ", ")
    }

    static func makeSideBySideComposite(
        leftRGB: CGImage,
        rightDepthWithLegend: CGImage,
        gapPixels: Int = 8
    ) throws -> CGImage {
        let gap = max(gapPixels, 0)
        let targetH = max(leftRGB.height, rightDepthWithLegend.height)
        let leftW = Int((CGFloat(leftRGB.width) * CGFloat(targetH) / CGFloat(max(leftRGB.height, 1))).rounded())
        let rightW = Int((CGFloat(rightDepthWithLegend.width) * CGFloat(targetH) / CGFloat(max(rightDepthWithLegend.height, 1))).rounded())
        let totalW = max(leftW + gap + rightW, 1)

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: CGSize(width: totalW, height: targetH), format: format)
        let composite = renderer.image { ctx in
            let cg = ctx.cgContext
            cg.setFillColor(UIColor(white: 0.08, alpha: 1.0).cgColor)
            cg.fill(CGRect(x: 0, y: 0, width: totalW, height: targetH))

            UIImage(cgImage: leftRGB).draw(in: CGRect(x: 0, y: 0, width: leftW, height: targetH))
            UIImage(cgImage: rightDepthWithLegend).draw(in: CGRect(x: leftW + gap, y: 0, width: rightW, height: targetH))
        }

        guard let cg = composite.cgImage else {
            throw DepthPromptFormatterError.failedToRenderComposite
        }
        return cg
    }

    private static func resolveMarkerDepthsIfNeeded(
        markers: [SoMMarker],
        bundle: SceneBundleV1Input,
        preferLiveBundleDepths: Bool
    ) -> [SoMMarker] {
        markers.map { marker in
            let dff: Double?
            if preferLiveBundleDepths, let dffMap = bundle.dffDepth {
                dff = DepthPatchSampler.sampleMedianDepth(
                    in: dffMap,
                    normalizedXY: marker.normalizedXY,
                    patchRadius: marker.patchRadius,
                    referenceWidth: bundle.referenceWidth,
                    referenceHeight: bundle.referenceHeight
                )
            } else {
                dff = marker.dffDepthM ?? bundle.dffDepth.flatMap {
                    DepthPatchSampler.sampleMedianDepth(
                        in: $0,
                        normalizedXY: marker.normalizedXY,
                        patchRadius: marker.patchRadius,
                        referenceWidth: bundle.referenceWidth,
                        referenceHeight: bundle.referenceHeight
                    )
                }
            }
            let lidarTarget = bundle.alignedLidarDepth ?? bundle.lidarDepth
            let lidar = marker.lidarDepthM ?? lidarTarget.flatMap {
                DepthPatchSampler.sampleMedianDepth(
                    in: $0,
                    normalizedXY: marker.normalizedXY,
                    patchRadius: marker.patchRadius,
                    referenceWidth: bundle.referenceWidth,
                    referenceHeight: bundle.referenceHeight
                )
            }
            return SoMMarker(
                id: marker.id,
                normalizedXY: marker.normalizedXY,
                patchRadius: marker.patchRadius,
                dffDepthM: dff,
                lidarDepthM: lidar
            )
        }
    }

    private static func resizeIfNeeded(_ image: CGImage, maxLongEdge: Int?) -> CGImage {
        guard let maxLongEdge, maxLongEdge > 0 else { return image }
        let longEdge = max(image.width, image.height)
        guard longEdge > maxLongEdge else { return image }

        let scale = CGFloat(maxLongEdge) / CGFloat(longEdge)
        let newW = max(Int((CGFloat(image.width) * scale).rounded()), 1)
        let newH = max(Int((CGFloat(image.height) * scale).rounded()), 1)

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        format.preferredRange = .standard
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: newW, height: newH), format: format)
        let resized = renderer.image { _ in
            UIImage(cgImage: image).draw(in: CGRect(x: 0, y: 0, width: newW, height: newH))
        }
        return resized.cgImage ?? image
    }
}
