import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import UIKit

struct FocusRenderingInputs {
    let metadata: SceneBundleMetadata
    let reference: UIImage
    let depth: [Float]
    let frames: [UIImage]
    let frameLenses: [Float]
    let frameDiopters: [Float]
    let frameWarps: [FrameWarpMatrix]
    let focusEvidence: [Float]
    let evidenceWidth: Int
    let evidenceHeight: Int
    let bundleURL: URL
    let sourceWidth: Int
    let sourceHeight: Int

    var width: Int { Int(reference.size.width * reference.scale) }
    var height: Int { Int(reference.size.height * reference.scale) }
}

enum FocusRenderingError: LocalizedError {
    case missing(String)
    case invalid(String)
    var errorDescription: String? {
        switch self {
        case .missing(let item): return "Focus rendering requires \(item). Add or regenerate this input, then try again."
        case .invalid(let detail): return "Focus rendering could not load this scene: \(detail)"
        }
    }
}

enum FocusRenderingLoader {
    static func load(bundleURL: URL, previewMaxDimension: Int? = 1280) throws -> FocusRenderingInputs {
        let fm = FileManager.default
        let metadataURL = bundleURL.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metadataURL) else { throw FocusRenderingError.missing("metadata.json") }
        let metadata: SceneBundleMetadata
        do { metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: data) }
        catch { throw FocusRenderingError.invalid("metadata.json is corrupt (\(error.localizedDescription))") }
        guard metadata.schemaVersion == "1.0" || metadata.schemaVersion == "1" else {
            throw FocusRenderingError.invalid("unsupported Scene Bundle version \(metadata.schemaVersion)")
        }
        guard let ref = UIImage(contentsOfFile: bundleURL.appendingPathComponent("rgb_reference.png").path), let cgRef = ref.cgImage else {
            throw FocusRenderingError.missing("a readable rgb_reference.png")
        }
        let sourceWidth=cgRef.width, sourceHeight=cgRef.height
        guard !metadata.focalSweep.frames.isEmpty, metadata.focalSweep.frameCount == metadata.focalSweep.frames.count else {
            throw FocusRenderingError.missing("a complete focal-stack frame list")
        }
        var frames: [UIImage] = []
        var lenses: [Float] = []
        var diopters: [Float] = []
        for frame in metadata.focalSweep.frames {
            let url = bundleURL.appendingPathComponent(frame.file).standardizedFileURL
            guard url.path.hasPrefix(bundleURL.standardizedFileURL.path + "/"), fm.fileExists(atPath: url.path),
                  let image = UIImage(contentsOfFile: url.path), let cg = image.cgImage else {
                throw FocusRenderingError.invalid("frame \(frame.file) is missing or corrupt")
            }
            guard cg.width == cgRef.width && cg.height == cgRef.height else {
                throw FocusRenderingError.invalid("frame \(frame.file) dimensions do not match the reference image")
            }
            frames.append(image); lenses.append(frame.lensPosition); diopters.append(Float(frame.targetDiopter))
        }
        let depthURL = bundleURL.appendingPathComponent("dff_depth.bin")
        guard fm.fileExists(atPath: depthURL.path) else { throw FocusRenderingError.missing("dff_depth.bin (run DfF for this scene)") }
        let fullDepth: [Float]
        do { fullDepth = try DffDepthBinary.read(from: depthURL, width: cgRef.width, height: cgRef.height) }
        catch { throw FocusRenderingError.invalid("dff_depth.bin is corrupt or has mismatched dimensions (\(error.localizedDescription))") }
        guard metadata.intrinsics.rgb.referenceDimensions.count == 2,
              cgRef.width == metadata.intrinsics.rgb.referenceDimensions[0],
              cgRef.height == metadata.intrinsics.rgb.referenceDimensions[1] else {
            throw FocusRenderingError.invalid("reference image dimensions disagree with metadata.json")
        }
        guard fullDepth.contains(where: { $0.isFinite && $0 >= 0.1 }) else {
            throw FocusRenderingError.invalid("dff_depth.bin has no valid metric depth samples")
        }
        let workW = min(320, cgRef.width), workH = min(320, cgRef.height)
        let referenceLuma = try FocalStackRegistration.downsampleCGImageToLuma(cgRef, targetWidth: workW, targetHeight: workH)
        let frameLumas = try frames.map { image in
            try FocalStackRegistration.downsampleCGImageToLuma(image.cgImage!, targetWidth: workW, targetHeight: workH)
        }
        let registration: RegisteredLumaStack
        do {
            registration = try FocalStackRegistration.estimateStackWarps(
                referenceLuma: referenceLuma,
                frameLumas: frameLumas,
                lensPositions: lenses,
                width: workW,
                height: workH,
                settings: RegistrationSettings(workingWidth: workW, workingHeight: workH, registrationWidth: workW, registrationHeight: workH)
            )
        } catch {
            throw FocusRenderingError.invalid("focal-stack registration failed (\(error.localizedDescription))")
        }
        let sortedIndices = lenses.indices.sorted { lenses[$0] < lenses[$1] }
        let sortedWarps = registration.frameWarps
        var evidence = [Float](repeating: 0, count: workW * workH)
        for frameIndex in registration.frameLumas.indices {
            let luma=registration.frameLumas[frameIndex], warp=sortedWarps[frameIndex]
            guard workW > 2, workH > 2 else { continue }
            for y in 1..<(workH-1) { for x in 1..<(workW-1) {
                let sx=Int((warp.m00*Float(x)+warp.m01*Float(y)+warp.m02).rounded())
                let sy=Int((warp.m10*Float(x)+warp.m11*Float(y)+warp.m12).rounded())
                guard sx>0, sx<workW-1, sy>0, sy<workH-1 else { continue }
                let left=luma[sy*workW+sx-1], right=luma[sy*workW+sx+1]
                let up=luma[(sy-1)*workW+sx], down=luma[(sy+1)*workW+sx]
                evidence[y*workW+x]=max(evidence[y*workW+x],abs(right-left)+abs(down-up))
            }}
        }
        let targetScale: CGFloat
        if let previewMaxDimension, max(sourceWidth, sourceHeight) > previewMaxDimension {
            targetScale=CGFloat(previewMaxDimension)/CGFloat(max(sourceWidth,sourceHeight))
        } else { targetScale=1 }
        let targetWidth=max(1,Int((CGFloat(sourceWidth)*targetScale).rounded()))
        let targetHeight=max(1,Int((CGFloat(sourceHeight)*targetScale).rounded()))
        let referenceImage=resized(ref,width:targetWidth,height:targetHeight)
        let registered = try sortedIndices.enumerated().map { index, sourceIndex in
            let downsampled=resized(frames[sourceIndex],width:targetWidth,height:targetHeight)
            return UIImage(cgImage: try warpImage(downsampled.cgImage!, warp: sortedWarps[index], workingWidth: workW, workingHeight: workH))
        }
        let depth=downsampleDepth(fullDepth,sourceWidth:sourceWidth,sourceHeight:sourceHeight,targetWidth:targetWidth,targetHeight:targetHeight)
        return FocusRenderingInputs(
            metadata: metadata, reference: referenceImage, depth: depth, frames: registered,
            frameLenses: sortedIndices.map { lenses[$0] }, frameDiopters: sortedIndices.map { diopters[$0] },
            frameWarps: sortedWarps, focusEvidence: evidence, evidenceWidth: workW, evidenceHeight: workH,
            bundleURL: bundleURL, sourceWidth:sourceWidth, sourceHeight:sourceHeight
        )
    }

    private static func resized(_ image: UIImage, width: Int, height: Int) -> UIImage {
        let format=UIGraphicsImageRendererFormat(); format.scale=1
        let renderer=UIGraphicsImageRenderer(size:CGSize(width:width,height:height),format:format)
        return renderer.image { _ in image.draw(in:CGRect(x:0,y:0,width:width,height:height)) }
    }

    private static func downsampleDepth(_ depth:[Float],sourceWidth:Int,sourceHeight:Int,targetWidth:Int,targetHeight:Int)->[Float] {
        guard sourceWidth != targetWidth || sourceHeight != targetHeight else { return depth }
        return (0..<targetHeight).flatMap { y in
            (0..<targetWidth).map { x in
                let sx=min(sourceWidth-1,Int((Double(x)+0.5)*Double(sourceWidth)/Double(targetWidth)))
                let sy=min(sourceHeight-1,Int((Double(y)+0.5)*Double(sourceHeight)/Double(targetHeight)))
                return depth[sy*sourceWidth+sx]
            }
        }
    }

    static func warpImage(_ image: CGImage, warp: FrameWarpMatrix, workingWidth: Int, workingHeight: Int) throws -> CGImage {
        guard [warp.m00, warp.m01, warp.m02, warp.m10, warp.m11, warp.m12].allSatisfy(\.isFinite),
              workingWidth > 0, workingHeight > 0 else {
            throw FocusRenderingError.invalid("frame registration produced an invalid transform")
        }
        let width=image.width, height=image.height
        var source=[UInt8](repeating:0,count:width*height*4), output=[UInt8](repeating:0,count:width*height*4)
        let drewImage = source.withUnsafeMutableBytes { raw -> Bool in
            guard let context=CGContext(data:raw.baseAddress,width:width,height:height,bitsPerComponent:8,bytesPerRow:width*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.draw(image,in:CGRect(x:0,y:0,width:width,height:height)); return true
        }
        guard drewImage else { throw FocusRenderingError.invalid("could not allocate frame registration buffer") }
        output.withUnsafeMutableBytes { raw in
            guard let dst=raw.baseAddress?.assumingMemoryBound(to:UInt8.self) else { return }
            for y in 0..<height { for x in 0..<width {
                let wx=Float(x)*Float(workingWidth)/Float(width), wy=Float(y)*Float(workingHeight)/Float(height)
                let sx=(warp.m00*wx+warp.m01*wy+warp.m02)*Float(width)/Float(workingWidth)
                let sy=(warp.m10*wx+warp.m11*wy+warp.m12)*Float(height)/Float(workingHeight)
                let ix=Int(sx.rounded()), iy=Int(sy.rounded())
                guard ix>=0, ix<width, iy>=0, iy<height else { continue }
                let si=(iy*width+ix)*4, di=(y*width+x)*4
                for c in 0..<4 { dst[di+c]=source[si+c] }
            }}
        }
        guard let provider=CGDataProvider(data:Data(output) as CFData), let result=CGImage(width:width,height:height,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:width*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedLast.rawValue),provider:provider,decode:nil,shouldInterpolate:true,intent:.defaultIntent) else {
            throw FocusRenderingError.invalid("could not create registered frame")
        }
        return result
    }
}

enum FocusImageRenderer {
    static func coverageFraction(_ inputs: FocusRenderingInputs) -> Float {
        guard !inputs.focusEvidence.isEmpty else { return 0 }
        return Float(inputs.focusEvidence.filter { $0 >= 0.02 }.count) / Float(inputs.focusEvidence.count)
    }

    static func focusDepth(at point: CGPoint, imageSize: CGSize, inputs: FocusRenderingInputs) -> Float? {
        guard imageSize.width > 0, imageSize.height > 0, inputs.width > 0, inputs.height > 0,
              inputs.evidenceWidth > 0, inputs.evidenceHeight > 0 else { return nil }
        let x = min(max(Int(point.x / imageSize.width * CGFloat(inputs.width)), 0), inputs.width - 1)
        let y = min(max(Int(point.y / imageSize.height * CGFloat(inputs.height)), 0), inputs.height - 1)
        let i = y * inputs.width + x
        let ex=min(max(Int(point.x / imageSize.width * CGFloat(inputs.evidenceWidth)),0),inputs.evidenceWidth-1)
        let ey=min(max(Int(point.y / imageSize.height * CGFloat(inputs.evidenceHeight)),0),inputs.evidenceHeight-1)
        let evidenceIndex=ey*inputs.evidenceWidth+ex
        guard inputs.depth.indices.contains(i), inputs.depth[i].isFinite, inputs.depth[i] >= 0.1,
              inputs.focusEvidence.indices.contains(evidenceIndex), inputs.focusEvidence[evidenceIndex] >= 0.01 else { return nil }
        return inputs.depth[i]
    }

    static func allInFocus(_ inputs: FocusRenderingInputs, size: CGSize? = nil) -> UIImage {
        // The sharpest local source wins; the reference remains the fallback wherever no stack evidence is available.
        let images = inputs.frames.compactMap(\.cgImage)
        let w = images[0].width, h = images[0].height
        var best = [Float](repeating: -1, count: w * h)
        var secondBest = [Float](repeating: -1, count: w * h)
        var out = rgba(inputs.reference.cgImage!)
        var secondColor=out
        for image in images {
            let bytes = rgba(image)
            guard w > 2, h > 2 else { continue }
            for y in 1..<(h - 1) {
                if Task.isCancelled { return makeImage(out, width: w, height: h) }
                for x in 1..<(w - 1) {
                let i = y * w + x
                let center = luminance(bytes,i)
                let depth=inputs.depth[i]
                var sharp: Float = 0
                if sameSurface(depth, inputs.depth[i-1]) && sameSurface(depth, inputs.depth[i+1]) { sharp += abs(2*center-luminance(bytes,i-1)-luminance(bytes,i+1)) }
                if sameSurface(depth, inputs.depth[i-w]) && sameSurface(depth, inputs.depth[i+w]) { sharp += abs(2*center-luminance(bytes,i-w)-luminance(bytes,i+w)) }
                if sharp > max(best[i], 0.02) {
                    secondBest[i]=best[i]
                    secondColor.replaceSubrange(i*4..<i*4+4, with: out[i*4..<i*4+4])
                    best[i] = sharp
                    out.replaceSubrange(i*4..<i*4+4, with: bytes[i*4..<i*4+4])
                } else if sharp > max(secondBest[i], 0.02) {
                    secondBest[i]=sharp
                    secondColor.replaceSubrange(i*4..<i*4+4, with: bytes[i*4..<i*4+4])
                }
                }
            }
        }
        if w > 2 && h > 2 {
            for y in 1..<(h-1) { for x in 1..<(w-1) {
                let i=y*w+x, d=inputs.depth[i]
                guard secondBest[i] > 0.02,
                      sameSurface(d,inputs.depth[i-1]), sameSurface(d,inputs.depth[i+1]),
                      sameSurface(d,inputs.depth[i-w]), sameSurface(d,inputs.depth[i+w]) else { continue }
                let alpha=min(0.18,0.18*secondBest[i]/max(best[i],0.02))
                for c in 0..<3 {
                    out[i*4+c]=UInt8((Float(out[i*4+c])*(1-alpha)+Float(secondColor[i*4+c])*alpha).rounded())
                }
            }}
        }
        let result = makeImage(out, width: w, height: h)
        guard let size else { return result }
        return resized(result, size: size)
    }

    static func allInFocusAtSourceResolution(_ inputs: FocusRenderingInputs) throws -> UIImage {
        let referenceURL=inputs.bundleURL.appendingPathComponent("rgb_reference.png")
        guard let reference=UIImage(contentsOfFile:referenceURL.path)?.cgImage else { throw FocusRenderingError.missing("a readable rgb_reference.png") }
        let width=inputs.sourceWidth, height=inputs.sourceHeight
        let depth=try DffDepthBinary.read(from:inputs.bundleURL.appendingPathComponent("dff_depth.bin"),width:width,height:height)
        var best=[Float](repeating:-1,count:width*height)
        var output=rgba(reference)
        let sortedIndices=inputs.metadata.focalSweep.frames.indices.sorted {
            inputs.metadata.focalSweep.frames[$0].lensPosition < inputs.metadata.focalSweep.frames[$1].lensPosition
        }
        for (warpIndex,sourceIndex) in sortedIndices.enumerated() {
            if Task.isCancelled { throw CancellationError() }
            try autoreleasepool {
                let frameMeta=inputs.metadata.focalSweep.frames[sourceIndex]
                let frameURL=inputs.bundleURL.appendingPathComponent(frameMeta.file).standardizedFileURL
                guard frameURL.path.hasPrefix(inputs.bundleURL.standardizedFileURL.path+"/"),
                      let frame=UIImage(contentsOfFile:frameURL.path)?.cgImage else {
                    throw FocusRenderingError.invalid("frame \(frameMeta.file) is missing or corrupt during export")
                }
                guard frame.width==width,frame.height==height else { throw FocusRenderingError.invalid("frame \(frameMeta.file) dimensions changed during export") }
                let registered=try FocusRenderingLoader.warpImage(
                    frame,warp:inputs.frameWarps[warpIndex],
                    workingWidth:min(320,width),workingHeight:min(320,height)
                )
                guard let raw=registered.dataProvider?.data, let pixels=CFDataGetBytePtr(raw) else {
                    throw FocusRenderingError.invalid("could not read registered export frame")
                }
                for y in 1..<(height-1) {
                    if Task.isCancelled { throw CancellationError() }
                    for x in 1..<(width-1) {
                        let i=y*width+x, depthM=depth[i]
                        let centerLuma=pixelLuma(pixels,i*4)
                        var sharp:Float=0
                        if sameSurface(depthM,depth[i-1]) && sameSurface(depthM,depth[i+1]) {
                            sharp += abs(2*centerLuma-pixelLuma(pixels,(i-1)*4)-pixelLuma(pixels,(i+1)*4))
                        }
                        if sameSurface(depthM,depth[i-width]) && sameSurface(depthM,depth[i+width]) {
                            sharp += abs(2*centerLuma-pixelLuma(pixels,(i-width)*4)-pixelLuma(pixels,(i+width)*4))
                        }
                        if sharp>max(best[i],0.02) {
                            best[i]=sharp
                            let src=i*4
                            output[src]=pixels[src]; output[src+1]=pixels[src+1]; output[src+2]=pixels[src+2]; output[src+3]=pixels[src+3]
                        }
                    }
                }
            }
        }
        return makeImage(output,width:width,height:height)
    }

    static func refocus(_ inputs: FocusRenderingInputs, distance: Float, range: Float, strength: Float, size: CGSize? = nil) -> UIImage {
        let w = inputs.width, h = inputs.height
        let reference = rgba(inputs.reference.cgImage!)
        let targetDiopter = 1 / max(distance, 0.05)
        let selected = inputs.frameDiopters.indices.min { abs(inputs.frameDiopters[$0] - targetDiopter) < abs(inputs.frameDiopters[$1] - targetDiopter) } ?? 0
        let chosen = inputs.frames[selected].cgImage.map(rgba) ?? reference
        let depth = inputs.depth
        var out = chosen
        let maxRadius = max(0, min(12, Int(strength.rounded())))
        if w > 2 && h > 2 && out.count >= w*h*4 {
            for y in 0..<h {
                if Task.isCancelled { return makeImage(out, width: w, height: h) }
                for x in 0..<w {
                let i = y*w+x, d = depth[i]
                guard d.isFinite, d > 0, abs(d-distance) > range else { continue }
                let radius = blurRadius(forDepth: d, distance: distance, range: range, strength: Float(maxRadius))
                if radius == 0 { continue }
                var sums = [Int](repeating: 0, count: 3), count = 0
                for yy in max(0,y-radius)...min(h-1,y+radius) { for xx in max(0,x-radius)...min(w-1,x+radius) {
                    let j = (yy*w+xx)*4
                    let neighborD = depth[yy*w+xx]
                    if neighborD.isFinite && ((d > 1000.0 && neighborD > 1000.0) || abs(neighborD - d) < max(0.08, d * 0.04)) {
                        for c in 0..<3 { sums[c] += Int(chosen[j+c]) }; count += 1
                    }
                }}
                if count > 0 { for c in 0..<3 { out[i*4+c] = UInt8(sums[c]/count) } }
                }
            }
        }
        let image = makeImage(out, width: w, height: h)
        return size.map { resized(image, size: $0) } ?? image
    }

    static func blurRadius(forDepth depth: Float, distance: Float, range: Float, strength: Float) -> Int {
        guard depth.isFinite, depth > 0, distance.isFinite, range.isFinite, strength.isFinite,
              abs(depth-distance) > max(0, range) else { return 0 }
        return max(0, min(12, Int((min(1, abs(depth-distance) / max(range, 0.05)) * max(0, strength)).rounded(.down))))
    }

    private static func rgba(_ image: CGImage) -> [UInt8] {
        let w=image.width, h=image.height; var bytes=[UInt8](repeating:0,count:w*h*4)
        bytes.withUnsafeMutableBytes { raw in
            let ctx=CGContext(data:raw.baseAddress,width:w,height:h,bitsPerComponent:8,bytesPerRow:w*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)
            ctx?.draw(image,in:CGRect(x:0,y:0,width:w,height:h))
        }
        return bytes
    }
    private static func luminance(_ b:[UInt8],_ i:Int)->Float { let p=i*4; return 0.2126*Float(b[p])+0.7152*Float(b[p+1])+0.0722*Float(b[p+2]) }
    private static func sameSurface(_ center: Float, _ neighbor: Float) -> Bool {
        guard center.isFinite, center > 0 else { return true }
        guard neighbor.isFinite, neighbor > 0 else { return false }
        if center > 1000.0 && neighbor > 1000.0 { return true }
        return abs(neighbor-center) <= max(0.08, center*0.04)
    }
    private static func pixelLuma(_ pixels: UnsafePointer<UInt8>,_ p:Int)->Float {
        0.2126*Float(pixels[p])+0.7152*Float(pixels[p+1])+0.0722*Float(pixels[p+2])
    }
    private static func makeImage(_ b:[UInt8],width:Int,height:Int)->UIImage {
        let data=Data(b); let provider=CGDataProvider(data:data as CFData)!
        let cg=CGImage(width:width,height:height,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:width*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedLast.rawValue),provider:provider,decode:nil,shouldInterpolate:true,intent:.defaultIntent)!
        return UIImage(cgImage:cg)
    }
    private static func resized(_ image:UIImage,size:CGSize)->UIImage { let f=UIGraphicsImageRendererFormat(); f.scale=1; let r=UIGraphicsImageRenderer(size:size,format:f); return r.image { _ in image.draw(in:CGRect(origin:.zero,size:size)) } }
}
