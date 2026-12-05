import CoreGraphics
import Foundation
import UIKit

struct SoMRenderStyle: Sendable {
    var drawPatchCircle: Bool = true
    var badgeBackgroundColor: UIColor = UIColor(red: 0.08, green: 0.08, blue: 0.10, alpha: 0.88)
    var badgeBorderColor: UIColor = UIColor(red: 1.0, green: 0.84, blue: 0.0, alpha: 1.0)
    var textColor: UIColor = .white
    var dotColor: UIColor = UIColor(red: 1.0, green: 0.84, blue: 0.0, alpha: 1.0)
}

enum SoMMarkerRenderer {
    /// Renders high-contrast `[1]`, `[2]`, ... Set-of-Mark overlays onto `image` at normalized top-left coordinates.
    static func render(
        markers: [SoMMarker],
        onto image: CGImage,
        referenceWidth: Int? = nil,
        style: SoMRenderStyle = SoMRenderStyle()
    ) -> CGImage {
        let width = max(image.width, 1)
        let height = max(image.height, 1)
        return render(
            markers: markers,
            onto: image,
            canvasSize: CGSize(width: width, height: height),
            referenceWidth: referenceWidth,
            style: style
        )
    }

    static func render(
        markers: [SoMMarker],
        onto image: CGImage,
        canvasSize: CGSize,
        referenceWidth: Int? = nil,
        style: SoMRenderStyle = SoMRenderStyle()
    ) -> CGImage {
        let width = max(Int(canvasSize.width.rounded()), 1)
        let height = max(Int(canvasSize.height.rounded()), 1)
        let rect = CGRect(x: 0, y: 0, width: width, height: height)

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: rect.size, format: format)
        let rendered = renderer.image { ctx in
            let cg = ctx.cgContext
            UIImage(cgImage: image).draw(in: rect)
            drawMarkers(markers, in: cg, imageRect: rect, referenceWidth: referenceWidth, style: style)
        }
        return rendered.cgImage ?? image
    }

    /// Draws `[N]` markers into the current top-left-origin `UIGraphics` context inside `imageRect`.
    static func drawMarkers(
        _ markers: [SoMMarker],
        in cg: CGContext,
        imageRect: CGRect,
        referenceWidth: Int? = nil,
        style: SoMRenderStyle = SoMRenderStyle()
    ) {
        guard !markers.isEmpty, imageRect.width > 0, imageRect.height > 0 else { return }

        let minDim = min(imageRect.width, imageRect.height)
        let fontSize = max(12.0, min(28.0, minDim * 0.032))
        let font = UIFont.monospacedSystemFont(ofSize: fontSize, weight: .heavy)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: style.textColor
        ]

        let borderWidth = max(1.5, min(3.5, minDim * 0.004))
        let dotRadius = max(3.0, min(7.0, minDim * 0.008))

        for marker in markers where marker.normalizedXY.count >= 2 {
            let nx = min(max(CGFloat(marker.normalizedXY[0]), 0.0), 1.0)
            let ny = min(max(CGFloat(marker.normalizedXY[1]), 0.0), 1.0)
            let cx = imageRect.minX + nx * max(imageRect.width - 1.0, 0.0)
            let cy = imageRect.minY + ny * max(imageRect.height - 1.0, 0.0)

            // Optional patch-radius circle scaled proportionally to imageRect
            if style.drawPatchCircle && marker.patchRadius > 0 {
                let refW = CGFloat(max(referenceWidth ?? Int(imageRect.width), 1))
                let scaledRadius = max(dotRadius + 2.0, CGFloat(marker.patchRadius) * (imageRect.width / refW))
                let circleRect = CGRect(
                    x: cx - scaledRadius,
                    y: cy - scaledRadius,
                    width: scaledRadius * 2.0,
                    height: scaledRadius * 2.0
                )
                cg.saveGState()
                cg.setStrokeColor(UIColor.black.withAlphaComponent(0.75).cgColor)
                cg.setLineWidth(borderWidth + 1.5)
                cg.strokeEllipse(in: circleRect)
                cg.setStrokeColor(style.badgeBorderColor.withAlphaComponent(0.9).cgColor)
                cg.setLineWidth(borderWidth)
                cg.strokeEllipse(in: circleRect)
                cg.restoreGState()
            }

            // High-contrast center dot
            let dotRect = CGRect(
                x: cx - dotRadius,
                y: cy - dotRadius,
                width: dotRadius * 2.0,
                height: dotRadius * 2.0
            )
            cg.saveGState()
            cg.setFillColor(style.dotColor.cgColor)
            cg.setStrokeColor(UIColor.black.cgColor)
            cg.setLineWidth(max(1.5, borderWidth * 0.8))
            cg.fillEllipse(in: dotRect)
            cg.strokeEllipse(in: dotRect)
            cg.restoreGState()

            // Numbered `[N]` badge positioned beside the anchor and clamped within imageRect
            let label = "[\(marker.id)]" as NSString
            let textSize = label.size(withAttributes: attributes)
            let padX = max(5.0, fontSize * 0.35)
            let padY = max(2.0, fontSize * 0.16)
            let badgeW = textSize.width + padX * 2.0
            let badgeH = textSize.height + padY * 2.0
            let offset = dotRadius + 4.0

            var badgeX = cx + offset
            if badgeX + badgeW > imageRect.maxX - 2.0 {
                badgeX = cx - offset - badgeW
            }
            badgeX = min(max(badgeX, imageRect.minX + 2.0), max(imageRect.minX + 2.0, imageRect.maxX - badgeW - 2.0))

            var badgeY = cy - badgeH * 0.5
            badgeY = min(max(badgeY, imageRect.minY + 2.0), max(imageRect.minY + 2.0, imageRect.maxY - badgeH - 2.0))

            let badgeRect = CGRect(x: badgeX, y: badgeY, width: badgeW, height: badgeH)
            let cornerRadius = min(badgeH * 0.35, 8.0)
            let badgePath = UIBezierPath(roundedRect: badgeRect, cornerRadius: cornerRadius)

            cg.saveGState()
            cg.setFillColor(style.badgeBackgroundColor.cgColor)
            cg.addPath(badgePath.cgPath)
            cg.fillPath()

            cg.setStrokeColor(style.badgeBorderColor.cgColor)
            cg.setLineWidth(borderWidth)
            cg.addPath(badgePath.cgPath)
            cg.strokePath()
            cg.restoreGState()

            let textPoint = CGPoint(
                x: badgeRect.minX + padX,
                y: badgeRect.minY + padY
            )
            label.draw(at: textPoint, withAttributes: attributes)
        }
    }
}
