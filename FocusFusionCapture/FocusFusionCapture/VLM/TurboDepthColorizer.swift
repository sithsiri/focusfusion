import CoreGraphics
import Foundation
import UIKit

enum TurboColormapLUT {
    static let tableSize = 256

    /// Precomputed 256-entry Google Turbo RGB lookup table for normalized `t in [0, 1]`.
    static let entries: [(r: UInt8, g: UInt8, b: UInt8)] = (0..<tableSize).map { idx in
        let t = Float(idx) / Float(tableSize - 1)
        let rgb = DepthMetricsAndPreview.turboColor(t)
        return (rgb.0, rgb.1, rgb.2)
    }

    static func lookup(_ t: Float) -> (r: UInt8, g: UInt8, b: UInt8) {
        guard t.isFinite else { return entries[0] }
        let clamped = min(max(t, 0.0), 1.0)
        let index = min(max(Int((clamped * Float(tableSize - 1)).rounded()), 0), tableSize - 1)
        return entries[index]
    }
}

struct ColorizedDepthOutput: Sendable {
    let image: CGImage
    let minMeters: Float
    let maxMeters: Float
    let depthAreaRect: CGRect
    let legendRect: CGRect?
}

enum TurboDepthColorizer {
    static let defaultLegendHeight = 44

    /// Renders a Turbo-colorized depth map with deterministic min/max meter normalization,
    /// invalid/NaN pixel masking, optional `[N]` Set-of-Mark overlays, and an embedded meter legend bar.
    static func colorize(
        depthMap: DepthMap2D,
        sourceLabel: String? = nil,
        markers: [SoMMarker] = [],
        referenceWidth: Int? = nil,
        minMeters: Float? = nil,
        maxMeters: Float? = nil,
        outputSize: CGSize? = nil,
        legendHeight: Int = defaultLegendHeight
    ) throws -> ColorizedDepthOutput {
        guard depthMap.isValidDimensions else {
            throw SceneBundleInputError.invalidDepthData("Invalid depth map dimensions \(depthMap.width)x\(depthMap.height)")
        }

        let resolvedRange: (min: Float, max: Float)
        if let minMeters, let maxMeters, minMeters.isFinite, maxMeters.isFinite {
            let lo = minMeters
            let hi = max(maxMeters, lo + 1e-3)
            resolvedRange = (lo, hi)
        } else {
            resolvedRange = depthMap.finitePositiveRange()
        }

        let vmin = resolvedRange.min
        let vmax = resolvedRange.max
        let span = max(vmax - vmin, 1e-4)

        let rawImage = renderRawTurboCGImage(
            depthMap: depthMap,
            vmin: vmin,
            vmax: vmax,
            span: span
        )

        let targetDepthW = max(Int((outputSize?.width ?? CGFloat(depthMap.width)).rounded()), 1)
        let targetDepthH = max(Int((outputSize?.height ?? CGFloat(depthMap.height)).rounded()), 1)
        let resolvedLegendH = max(legendHeight, 0)
        let totalH = targetDepthH + resolvedLegendH

        let depthRect = CGRect(x: 0, y: 0, width: targetDepthW, height: targetDepthH)
        let legendRect: CGRect? = resolvedLegendH > 0
            ? CGRect(x: 0, y: targetDepthH, width: targetDepthW, height: resolvedLegendH)
            : nil

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: CGSize(width: targetDepthW, height: totalH), format: format)
        let composed = renderer.image { ctx in
            let cg = ctx.cgContext
            cg.setFillColor(UIColor.black.cgColor)
            cg.fill(CGRect(x: 0, y: 0, width: targetDepthW, height: totalH))

            // Draw nearest/interpolated depth map cleanly into depthRect
            cg.saveGState()
            cg.interpolationQuality = .none
            UIImage(cgImage: rawImage).draw(in: depthRect)
            cg.restoreGState()

            if !markers.isEmpty {
                SoMMarkerRenderer.drawMarkers(
                    markers,
                    in: cg,
                    imageRect: depthRect,
                    referenceWidth: referenceWidth
                )
            }

            if let legendRect {
                drawLegendBar(
                    in: cg,
                    rect: legendRect,
                    vmin: vmin,
                    vmax: vmax,
                    sourceLabel: sourceLabel
                )
            }
        }

        guard let finalCG = composed.cgImage else {
            throw SceneBundleInputError.invalidDepthData("Failed to compose Turbo depth visualization")
        }

        return ColorizedDepthOutput(
            image: finalCG,
            minMeters: vmin,
            maxMeters: vmax,
            depthAreaRect: depthRect,
            legendRect: legendRect
        )
    }

    private static func renderRawTurboCGImage(
        depthMap: DepthMap2D,
        vmin: Float,
        vmax: Float,
        span: Float
    ) -> CGImage {
        let width = depthMap.width
        let height = depthMap.height
        var rgba = [UInt8](repeating: 255, count: width * height * 4)

        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                let offset = idx * 4
                guard let d = depthMap.valueIfValid(x: x, y: y) else {
                    rgba[offset] = 0
                    rgba[offset + 1] = 0
                    rgba[offset + 2] = 0
                    rgba[offset + 3] = 255
                    continue
                }
                let t = (d - vmin) / span
                let rgb = TurboColormapLUT.lookup(t)
                rgba[offset] = rgb.r
                rgba[offset + 1] = rgb.g
                rgba[offset + 2] = rgb.b
                rgba[offset + 3] = 255
            }
        }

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
        return cgImage ?? UIImage().cgImage!
    }

    private static func drawLegendBar(
        in cg: CGContext,
        rect: CGRect,
        vmin: Float,
        vmax: Float,
        sourceLabel: String?
    ) {
        cg.saveGState()
        cg.setFillColor(UIColor(white: 0.08, alpha: 1.0).cgColor)
        cg.fill(rect)

        let padX: CGFloat = max(8.0, rect.width * 0.03)
        let barHeight: CGFloat = max(8.0, min(14.0, rect.height * 0.30))
        let barRect = CGRect(
            x: rect.minX + padX,
            y: rect.minY + 6.0,
            width: max(rect.width - padX * 2.0, 20.0),
            height: barHeight
        )

        let stepCount = 32
        let sliceW = barRect.width / CGFloat(stepCount)
        for s in 0..<stepCount {
            let t = Float(s) / Float(stepCount - 1)
            let rgb = TurboColormapLUT.lookup(t)
            let sliceRect = CGRect(
                x: barRect.minX + CGFloat(s) * sliceW,
                y: barRect.minY,
                width: ceil(sliceW),
                height: barRect.height
            )
            cg.setFillColor(
                UIColor(
                    red: CGFloat(rgb.r) / 255.0,
                    green: CGFloat(rgb.g) / 255.0,
                    blue: CGFloat(rgb.b) / 255.0,
                    alpha: 1.0
                ).cgColor
            )
            cg.fill(sliceRect)
        }

        cg.setStrokeColor(UIColor.white.withAlphaComponent(0.35).cgColor)
        cg.setLineWidth(1.0)
        cg.stroke(barRect)

        let fontSize = max(9.0, min(13.0, rect.height * 0.28))
        let attrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.monospacedSystemFont(ofSize: fontSize, weight: .semibold),
            .foregroundColor: UIColor.white
        ]

        let minText = String(format: "%.2fm", vmin) as NSString
        let midText: NSString
        if let sourceLabel, !sourceLabel.isEmpty {
            midText = String(format: "%@ | %.2fm", sourceLabel, 0.5 * (vmin + vmax)) as NSString
        } else {
            midText = String(format: "%.2fm", 0.5 * (vmin + vmax)) as NSString
        }
        let maxText = String(format: "%.2fm", vmax) as NSString

        let labelY = barRect.maxY + 3.0
        minText.draw(at: CGPoint(x: barRect.minX, y: labelY), withAttributes: attrs)

        let midSize = midText.size(withAttributes: attrs)
        midText.draw(
            at: CGPoint(x: barRect.midX - midSize.width * 0.5, y: labelY),
            withAttributes: attrs
        )

        let maxSize = maxText.size(withAttributes: attrs)
        maxText.draw(
            at: CGPoint(x: barRect.maxX - maxSize.width, y: labelY),
            withAttributes: attrs
        )

        cg.restoreGState()
    }
}
