import CoreGraphics
import Darwin
import Foundation
import Metal

struct DffRuntimeConfig: Sendable {
    var focusOperator: String = "modified_laplacian"
    var laplacianStep: Int = 1
    var filterMode: String = "guided"
    var guidedRadius: Int = 24
    var guidedEps: Float = 1e-3
    var bilateralRadius: Int = 9
    var bilateralSigmaSpace: Float = 6.0
    var bilateralSigmaColor: Float = 0.08
    var noiseFloor: Float = 1e-3
    var boundaryConfidenceScale: Float = 0.25
    var refineLensWithConfidence: Bool = true
    var refinementRadius: Int = 32
    var refinementMinWeight: Float = 1e-4
    var registration: RegistrationSettings = RegistrationSettings()
}

struct MemorySnapshot: Sendable, Equatable {
    let prePipelineBytes: UInt64
    let peakDuringDffBytes: UInt64
    let postTeardownBytes: UInt64

    var preMB: Double { Double(prePipelineBytes) / (1024.0 * 1024.0) }
    var peakMB: Double { Double(peakDuringDffBytes) / (1024.0 * 1024.0) }
    var postMB: Double { Double(postTeardownBytes) / (1024.0 * 1024.0) }
}

struct DffReconstructionResult: Sendable {
    let sceneId: String
    let dffDepthURL: URL
    let outputWidth: Int
    let outputHeight: Int
    let workingWidth: Int
    let workingHeight: Int
    let latencyMs: Double
    let registrationMs: Double
    let metalComputeMs: Double
    let medianConfidence: Float
    let fallbackFrameCount: Int
    let memorySnapshot: MemorySnapshot
}

enum ProcessMemoryMonitor {
    static func currentPhysFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return info.phys_footprint
    }
}

/// Holds all transient Metal textures and buffers for one DfF run and releases them explicitly.
private final class DfFScratchContext {
    var srcLumaTex: MTLTexture?
    var guideTex: MTLTexture?
    var alignedStackTex: MTLTexture?
    var rawVolumeTex: MTLTexture?
    var filteredVolumeTex: MTLTexture?
    var scratchRG0: MTLTexture?
    var scratchRG1: MTLTexture?
    var guideStatsTex: MTLTexture?
    var scratchRG2: MTLTexture?
    var scratchRG3: MTLTexture?
    var lensMapTex: MTLTexture?
    var confMapTex: MTLTexture?
    var depthWorkingTex: MTLTexture?
    var outDepthBuffer: MTLBuffer?

    init(
        device: MTLDevice,
        workWidth: Int,
        workHeight: Int,
        sliceCount: Int,
        outWidth: Int,
        outHeight: Int
    ) throws {
        func makeTex2D(_ format: MTLPixelFormat, usage: MTLTextureUsage) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format,
                width: workWidth,
                height: workHeight,
                mipmapped: false
            )
            desc.usage = usage
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else {
                throw DffPipelineError.metalUnavailable("Failed to allocate 2D texture \(workWidth)x\(workHeight)")
            }
            return tex
        }

        func makeTexArray(_ format: MTLPixelFormat, usage: MTLTextureUsage, storage: MTLStorageMode = .private) throws -> MTLTexture {
            let desc = MTLTextureDescriptor()
            desc.textureType = .type2DArray
            desc.pixelFormat = format
            desc.width = workWidth
            desc.height = workHeight
            desc.arrayLength = sliceCount
            desc.mipmapLevelCount = 1
            desc.usage = usage
            desc.storageMode = storage
            guard let tex = device.makeTexture(descriptor: desc) else {
                throw DffPipelineError.metalUnavailable("Failed to allocate 2D array texture \(workWidth)x\(workHeight)x\(sliceCount)")
            }
            return tex
        }

        srcLumaTex = try makeTexArray(.r32Float, usage: [.shaderRead], storage: .shared)
        guideTex = try makeTex2D(.r32Float, usage: [.shaderRead])
        alignedStackTex = try makeTexArray(.r16Float, usage: [.shaderRead, .shaderWrite])
        rawVolumeTex = try makeTexArray(.r32Float, usage: [.shaderRead, .shaderWrite])
        filteredVolumeTex = try makeTexArray(.r32Float, usage: [.shaderRead, .shaderWrite])

        scratchRG0 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG1 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        guideStatsTex = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG2 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG3 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])

        lensMapTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])
        confMapTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])
        depthWorkingTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])

        let outBytes = outWidth * outHeight * MemoryLayout<Float>.size
        guard let buf = device.makeBuffer(length: outBytes, options: [.storageModeShared]) else {
            throw DffPipelineError.metalUnavailable("Failed to allocate output depth buffer (\(outBytes) bytes)")
        }
        outDepthBuffer = buf
    }

    func releaseAll() {
        srcLumaTex = nil
        guideTex = nil
        alignedStackTex = nil
        rawVolumeTex = nil
        filteredVolumeTex = nil
        scratchRG0 = nil
        scratchRG1 = nil
        guideStatsTex = nil
        scratchRG2 = nil
        scratchRG3 = nil
        lensMapTex = nil
        confMapTex = nil
        depthWorkingTex = nil
        outDepthBuffer = nil
    }
}

private struct WarpParamsCPU {
    var width: UInt32
    var height: UInt32
    var sliceIndex: UInt32
    var m00: Float
    var m01: Float
    var m02: Float
    var m10: Float
    var m11: Float
    var m12: Float
}

private struct FocusParamsCPU {
    var width: UInt32
    var height: UInt32
    var sliceIndex: UInt32
    var focusOperator: UInt32
    var laplacianStep: Int32
}

private struct BoxFilterParamsCPU {
    var width: UInt32
    var height: UInt32
    var radius: Int32
}

private struct GuidedParamsCPU {
    var width: UInt32
    var height: UInt32
    var sliceIndex: UInt32
    var eps: Float
}

private struct BilateralParamsCPU {
    var width: UInt32
    var height: UInt32
    var sliceIndex: UInt32
    var radius: Int32
    var invTwoSigmaSpaceSq: Float
    var invTwoSigmaColorSq: Float
}

private struct WtaParamsCPU {
    var width: UInt32
    var height: UInt32
    var sliceCount: UInt32
    var noiseFloor: Float
    var boundaryConfidenceScale: Float
    var lensPositions: (
        Float, Float, Float, Float, Float, Float, Float, Float,
        Float, Float, Float, Float, Float, Float, Float, Float,
        Float, Float, Float, Float, Float, Float, Float, Float
    )
}

private struct RefinePackParamsCPU {
    var width: UInt32
    var height: UInt32
    var minWeight: Float
    var uMin: Float
    var uMax: Float
}

private struct LutEvalParamsCPU {
    var workWidth: UInt32
    var workHeight: UInt32
    var outWidth: UInt32
    var outHeight: UInt32
    var a: Float
    var b: Float
    var c: Float
    var uMin: Float
    var uMax: Float
    var minDiopter: Float
    var maxDiopter: Float
}

final class MetalDffPipeline {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    private let warpLumaPSO: MTLComputePipelineState
    private let computeFocusPSO: MTLComputePipelineState
    private let boxHorizPSO: MTLComputePipelineState
    private let boxVertPSO: MTLComputePipelineState
    private let guidedPackGuideSqPSO: MTLComputePipelineState
    private let guidedFinalizeStatsPSO: MTLComputePipelineState
    private let guidedPackSliceGPPSO: MTLComputePipelineState
    private let guidedComputeABPSO: MTLComputePipelineState
    private let guidedApplyABPSO: MTLComputePipelineState
    private let jointBilateralPSO: MTLComputePipelineState
    private let wtaPeakPSO: MTLComputePipelineState
    private let packWeightedLensPSO: MTLComputePipelineState
    private let guidedPackRGPSO: MTLComputePipelineState
    private let unpackRefinedLensPSO: MTLComputePipelineState
    private let evaluateLutPSO: MTLComputePipelineState
    private let upsampleDepthPSO: MTLComputePipelineState

    init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let dev = device else {
            throw DffPipelineError.metalUnavailable("No Metal device available")
        }
        guard let queue = dev.makeCommandQueue() else {
            throw DffPipelineError.metalUnavailable("Failed to create MTLCommandQueue")
        }
        guard let library = dev.makeDefaultLibrary() ?? (try? dev.makeDefaultLibrary(bundle: Bundle(for: MetalDffPipeline.self))) else {
            throw DffPipelineError.metalUnavailable("Failed to load default Metal library")
        }

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw DffPipelineError.metalUnavailable("Missing Metal kernel '\(name)'")
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.device = dev
        self.commandQueue = queue
        self.warpLumaPSO = try makePSO("warpLumaToSlice")
        self.computeFocusPSO = try makePSO("computeFocusSlice")
        self.boxHorizPSO = try makePSO("boxFilterHorizRG32F")
        self.boxVertPSO = try makePSO("boxFilterVertRG32F")
        self.guidedPackGuideSqPSO = try makePSO("guidedPackGuideSq")
        self.guidedFinalizeStatsPSO = try makePSO("guidedFinalizeGuideStats")
        self.guidedPackSliceGPPSO = try makePSO("guidedPackSliceGP")
        self.guidedComputeABPSO = try makePSO("guidedComputeAB")
        self.guidedApplyABPSO = try makePSO("guidedApplyABToSlice")
        self.jointBilateralPSO = try makePSO("jointBilateralSlice")
        self.wtaPeakPSO = try makePSO("wtaQuadraticPeak")
        self.packWeightedLensPSO = try makePSO("packWeightedLens")
        self.guidedPackRGPSO = try makePSO("guidedPackRG")
        self.unpackRefinedLensPSO = try makePSO("unpackRefinedLens")
        self.evaluateLutPSO = try makePSO("evaluateLutWorking")
        self.upsampleDepthPSO = try makePSO("upsampleDepthToFloatBuffer")
    }

    /// Runs registration + Metal DfF over pre-downsampled working luma frames and releases all
    /// intermediate GPU/CPU stack allocations before returning.
    func reconstructFromLumaFrames(
        sceneId: String,
        referenceLuma: [Float],
        frameLumas: [[Float]],
        lensPositions: [Float],
        workingWidth: Int,
        workingHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        lut: CalibrationLUT,
        destinationURL: URL,
        config: DffRuntimeConfig = DffRuntimeConfig()
    ) throws -> DffReconstructionResult {
        guard !frameLumas.isEmpty, frameLumas.count <= 24 else {
            throw DffPipelineError.invalidInputFrames("Expected 1..24 frames, got \(frameLumas.count)")
        }

        let preBytes = ProcessMemoryMonitor.currentPhysFootprintBytes()
        var peakBytes = preBytes
        let totalStart = DispatchTime.now().uptimeNanoseconds

        var regMs: Double = 0
        var metalMs: Double = 0
        var medianConf: Float = 0
        var fallbackCount = 0

        try autoreleasepool {
            let regStart = DispatchTime.now().uptimeNanoseconds
            let registered = try FocalStackRegistration.estimateStackWarps(
                referenceLuma: referenceLuma,
                frameLumas: frameLumas,
                lensPositions: lensPositions,
                width: workingWidth,
                height: workingHeight,
                breathingPrior: (Float(lut.breathingPrior.slope), Float(lut.breathingPrior.intercept)),
                settings: config.registration
            )
            let regEnd = DispatchTime.now().uptimeNanoseconds
            regMs = Double(regEnd - regStart) / 1_000_000.0
            fallbackCount = registered.frameWarps.filter(\.usedFallback).count

            let metalStart = DispatchTime.now().uptimeNanoseconds
            let scratch = try DfFScratchContext(
                device: device,
                workWidth: workingWidth,
                workHeight: workingHeight,
                sliceCount: registered.frameLumas.count,
                outWidth: outputWidth,
                outHeight: outputHeight
            )
            defer { scratch.releaseAll() }

            guard let guideTex = scratch.guideTex,
                  let srcTex = scratch.srcLumaTex,
                  let alignedStack = scratch.alignedStackTex,
                  let rawVol = scratch.rawVolumeTex,
                  let filteredVol = scratch.filteredVolumeTex,
                  let scratch0 = scratch.scratchRG0,
                  let scratch1 = scratch.scratchRG1,
                  let guideStats = scratch.guideStatsTex,
                  let scratch2 = scratch.scratchRG2,
                  let scratch3 = scratch.scratchRG3,
                  let lensMap = scratch.lensMapTex,
                  let confMap = scratch.confMapTex,
                  let depthWorking = scratch.depthWorkingTex,
                  let outBuf = scratch.outDepthBuffer else {
                throw DffPipelineError.metalUnavailable("Scratch context missing textures")
            }

            // Upload guide luminance and all source luma slices once
            let workRegion = MTLRegionMake2D(0, 0, workingWidth, workingHeight)
            let rowBytesF32 = workingWidth * MemoryLayout<Float>.size
            registered.referenceLuma.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                guideTex.replace(region: workRegion, mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytesF32)
            }
            for k in registered.frameLumas.indices {
                registered.frameLumas[k].withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    srcTex.replace(
                        region: workRegion,
                        mipmapLevel: 0,
                        slice: k,
                        withBytes: base,
                        bytesPerRow: rowBytesF32,
                        bytesPerImage: rowBytesF32 * workingHeight
                    )
                }
            }

            // Encode the entire pipeline (warp -> focus -> filter -> WTA -> refine -> LUT -> upsample) in one command buffer
            guard let cmd = commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw DffPipelineError.metalUnavailable("Failed to create command buffer for DfF pipeline")
            }

            for k in registered.frameLumas.indices {
                let w = registered.frameWarps[k]
                var wp = WarpParamsCPU(
                    width: UInt32(workingWidth),
                    height: UInt32(workingHeight),
                    sliceIndex: UInt32(k),
                    m00: w.m00, m01: w.m01, m02: w.m02,
                    m10: w.m10, m11: w.m11, m12: w.m12
                )
                enc.setComputePipelineState(warpLumaPSO)
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(alignedStack, index: 1)
                enc.setBytes(&wp, length: MemoryLayout<WarpParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: warpLumaPSO, width: workingWidth, height: workingHeight)
            }

            let opId: UInt32 = (config.focusOperator == "tenengrad") ? 1 : 0
            for k in registered.frameLumas.indices {
                var fp = FocusParamsCPU(
                    width: UInt32(workingWidth),
                    height: UInt32(workingHeight),
                    sliceIndex: UInt32(k),
                    focusOperator: opId,
                    laplacianStep: Int32(config.laplacianStep)
                )
                enc.setComputePipelineState(computeFocusPSO)
                enc.setTexture(alignedStack, index: 0)
                enc.setTexture(rawVol, index: 1)
                enc.setBytes(&fp, length: MemoryLayout<FocusParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: computeFocusPSO, width: workingWidth, height: workingHeight)
            }

            let nSlices = registered.frameLumas.count
            if config.filterMode == "joint_bilateral" {
                let r = Int32(config.bilateralRadius)
                let invSS = -0.5 / max(config.bilateralSigmaSpace * config.bilateralSigmaSpace, 1e-6)
                let invSC = -0.5 / max(config.bilateralSigmaColor * config.bilateralSigmaColor, 1e-6)
                for k in 0..<nSlices {
                    var bp = BilateralParamsCPU(
                        width: UInt32(workingWidth),
                        height: UInt32(workingHeight),
                        sliceIndex: UInt32(k),
                        radius: r,
                        invTwoSigmaSpaceSq: invSS,
                        invTwoSigmaColorSq: invSC
                    )
                    enc.setComputePipelineState(jointBilateralPSO)
                    enc.setTexture(guideTex, index: 0)
                    enc.setTexture(rawVol, index: 1)
                    enc.setTexture(filteredVol, index: 2)
                    enc.setBytes(&bp, length: MemoryLayout<BilateralParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: jointBilateralPSO, width: workingWidth, height: workingHeight)
                }
            } else {
                // Precompute guide mean & variance once for all N slices
                var gp = GuidedParamsCPU(width: UInt32(workingWidth), height: UInt32(workingHeight), sliceIndex: 0, eps: config.guidedEps)
                var bp = BoxFilterParamsCPU(width: UInt32(workingWidth), height: UInt32(workingHeight), radius: Int32(config.guidedRadius))

                enc.setComputePipelineState(guidedPackGuideSqPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch0, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedPackGuideSqPSO, width: workingWidth, height: workingHeight)

                encodeBoxFilter(enc: enc, src: scratch0, tmp: scratch1, dst: scratch0, params: &bp)

                enc.setComputePipelineState(guidedFinalizeStatsPSO)
                enc.setTexture(scratch0, index: 0)
                enc.setTexture(guideStats, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedFinalizeStatsPSO, width: workingWidth, height: workingHeight)

                for k in 0..<nSlices {
                    var sliceGP = GuidedParamsCPU(width: UInt32(workingWidth), height: UInt32(workingHeight), sliceIndex: UInt32(k), eps: config.guidedEps)
                    enc.setComputePipelineState(guidedPackSliceGPPSO)
                    enc.setTexture(guideTex, index: 0)
                    enc.setTexture(rawVol, index: 1)
                    enc.setTexture(scratch0, index: 2)
                    enc.setBytes(&sliceGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: guidedPackSliceGPPSO, width: workingWidth, height: workingHeight)

                    encodeBoxFilter(enc: enc, src: scratch0, tmp: scratch1, dst: scratch0, params: &bp)

                    enc.setComputePipelineState(guidedComputeABPSO)
                    enc.setTexture(guideStats, index: 0)
                    enc.setTexture(scratch0, index: 1)
                    enc.setTexture(scratch1, index: 2)
                    enc.setBytes(&sliceGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: guidedComputeABPSO, width: workingWidth, height: workingHeight)

                    encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch0, dst: scratch1, params: &bp)

                    enc.setComputePipelineState(guidedApplyABPSO)
                    enc.setTexture(guideTex, index: 0)
                    enc.setTexture(scratch1, index: 1)
                    enc.setTexture(filteredVol, index: 2)
                    enc.setBytes(&sliceGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: guidedApplyABPSO, width: workingWidth, height: workingHeight)
                }
            }

            // 3. WTA + quadratic sub-frame peak interpolation + confidence
            let lensTuple = makeLensTuple(registered.lensPositions)
            var wtaParams = WtaParamsCPU(
                width: UInt32(workingWidth),
                height: UInt32(workingHeight),
                sliceCount: UInt32(nSlices),
                noiseFloor: config.noiseFloor,
                boundaryConfidenceScale: config.boundaryConfidenceScale,
                lensPositions: lensTuple
            )
            enc.setComputePipelineState(wtaPeakPSO)
            enc.setTexture(filteredVol, index: 0)
            enc.setTexture(lensMap, index: 1)
            enc.setTexture(confMap, index: 2)
            enc.setBytes(&wtaParams, length: MemoryLayout<WtaParamsCPU>.stride, index: 0)
            dispatch2D(encoder: enc, pso: wtaPeakPSO, width: workingWidth, height: workingHeight)

            // 4. Optional confidence-weighted guided refinement on continuous lensPosition map
            if config.refineLensWithConfidence && config.filterMode != "none" {
                let uMin = registered.lensPositions.first ?? 0
                let uMax = registered.lensPositions.last ?? 1
                var rp = RefinePackParamsCPU(
                    width: UInt32(workingWidth),
                    height: UInt32(workingHeight),
                    minWeight: config.refinementMinWeight,
                    uMin: uMin,
                    uMax: uMax
                )
                enc.setComputePipelineState(packWeightedLensPSO)
                enc.setTexture(lensMap, index: 0)
                enc.setTexture(confMap, index: 1)
                enc.setTexture(scratch0, index: 2)
                enc.setBytes(&rp, length: MemoryLayout<RefinePackParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: packWeightedLensPSO, width: workingWidth, height: workingHeight)

                // Recompute guide stats if refinementRadius differs from guidedRadius
                var refBP = BoxFilterParamsCPU(
                    width: UInt32(workingWidth),
                    height: UInt32(workingHeight),
                    radius: Int32(config.refinementRadius)
                )
                var refGP = GuidedParamsCPU(
                    width: UInt32(workingWidth),
                    height: UInt32(workingHeight),
                    sliceIndex: 0,
                    eps: config.guidedEps
                )
                enc.setComputePipelineState(guidedPackGuideSqPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch1, index: 1)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedPackGuideSqPSO, width: workingWidth, height: workingHeight)

                encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch2, dst: scratch1, params: &refBP)

                enc.setComputePipelineState(guidedFinalizeStatsPSO)
                enc.setTexture(scratch1, index: 0)
                enc.setTexture(guideStats, index: 1)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedFinalizeStatsPSO, width: workingWidth, height: workingHeight)

                // Pack (w*u, g*w*u) and (w, g*w)
                enc.setComputePipelineState(guidedPackRGPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch0, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setTexture(scratch2, index: 3)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedPackRGPSO, width: workingWidth, height: workingHeight)

                // Filter numerator channel (scratch1) -> ab0 in scratch3
                encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch0, dst: scratch1, params: &refBP)
                enc.setComputePipelineState(guidedComputeABPSO)
                enc.setTexture(guideStats, index: 0)
                enc.setTexture(scratch1, index: 1)
                enc.setTexture(scratch3, index: 2)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedComputeABPSO, width: workingWidth, height: workingHeight)
                encodeBoxFilter(enc: enc, src: scratch3, tmp: scratch0, dst: scratch3, params: &refBP)

                // Filter denominator channel (scratch2) -> ab1 in scratch1
                encodeBoxFilter(enc: enc, src: scratch2, tmp: scratch0, dst: scratch2, params: &refBP)
                enc.setComputePipelineState(guidedComputeABPSO)
                enc.setTexture(guideStats, index: 0)
                enc.setTexture(scratch2, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedComputeABPSO, width: workingWidth, height: workingHeight)
                encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch0, dst: scratch1, params: &refBP)

                // Combine to refined lensPositionMap
                enc.setComputePipelineState(unpackRefinedLensPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch3, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setTexture(lensMap, index: 3)
                enc.setBytes(&rp, length: MemoryLayout<RefinePackParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: unpackRefinedLensPSO, width: workingWidth, height: workingHeight)
            }

            // 5. Evaluate 1/d calibration LUT and bilinearly upsample to output resolution
            var lp = LutEvalParamsCPU(
                workWidth: UInt32(workingWidth),
                workHeight: UInt32(workingHeight),
                outWidth: UInt32(outputWidth),
                outHeight: UInt32(outputHeight),
                a: Float(lut.coefficients.a),
                b: Float(lut.coefficients.b),
                c: Float(lut.coefficients.c),
                uMin: Float(lut.domain.uMin),
                uMax: Float(lut.domain.uMax),
                minDiopter: Float(lut.domain.minDiopter),
                maxDiopter: Float(lut.domain.maxDiopter)
            )
            enc.setComputePipelineState(evaluateLutPSO)
            enc.setTexture(lensMap, index: 0)
            enc.setTexture(depthWorking, index: 1)
            enc.setBytes(&lp, length: MemoryLayout<LutEvalParamsCPU>.stride, index: 0)
            dispatch2D(encoder: enc, pso: evaluateLutPSO, width: workingWidth, height: workingHeight)

            enc.setComputePipelineState(upsampleDepthPSO)
            enc.setTexture(depthWorking, index: 0)
            enc.setBuffer(outBuf, offset: 0, index: 1)
            enc.setBytes(&lp, length: MemoryLayout<LutEvalParamsCPU>.stride, index: 0)
            dispatch2D(encoder: enc, pso: upsampleDepthPSO, width: outputWidth, height: outputHeight)

            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let metalEnd = DispatchTime.now().uptimeNanoseconds
            metalMs = Double(metalEnd - metalStart) / 1_000_000.0

            peakBytes = max(peakBytes, ProcessMemoryMonitor.currentPhysFootprintBytes())

            // Sample median confidence cleanly without sorting all pixels on CPU
            var confPixels = [Float](repeating: 0, count: workingWidth * workingHeight)
            confPixels.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                confMap.getBytes(base, bytesPerRow: rowBytesF32, from: workRegion, mipmapLevel: 0)
            }
            var sampledConf: [Float] = []
            sampledConf.reserveCapacity(4096)
            let strideStep = max(1, confPixels.count / 2048)
            var idx = 0
            while idx < confPixels.count {
                sampledConf.append(confPixels[idx])
                idx += strideStep
            }
            sampledConf.sort()
            medianConf = sampledConf.isEmpty ? 0 : sampledConf[sampledConf.count / 2]

            // Write raw little-endian float32 buffer atomically directly from Metal shared buffer
            let outBytes = outputWidth * outputHeight * MemoryLayout<Float>.size
            try FileManager.default.createDirectory(
                at: destinationURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let rawOutData = Data(bytesNoCopy: outBuf.contents(), count: outBytes, deallocator: .none)
            try rawOutData.write(to: destinationURL, options: .atomic)
        }

        let postBytes = ProcessMemoryMonitor.currentPhysFootprintBytes()
        let totalEnd = DispatchTime.now().uptimeNanoseconds
        let totalMs = Double(totalEnd - totalStart) / 1_000_000.0

        return DffReconstructionResult(
            sceneId: sceneId,
            dffDepthURL: destinationURL,
            outputWidth: outputWidth,
            outputHeight: outputHeight,
            workingWidth: workingWidth,
            workingHeight: workingHeight,
            latencyMs: totalMs,
            registrationMs: regMs,
            metalComputeMs: metalMs,
            medianConfidence: medianConf,
            fallbackFrameCount: fallbackCount,
            memorySnapshot: MemorySnapshot(
                prePipelineBytes: preBytes,
                peakDuringDffBytes: peakBytes,
                postTeardownBytes: postBytes
            )
        )
    }

    /// Reconstructs `dff_depth.bin` from a saved Scene Bundle v1 directory without reading `lidar_depth.bin`.
    func processSceneBundle(
        at bundleURL: URL,
        lut: CalibrationLUT,
        config: DffRuntimeConfig = DffRuntimeConfig()
    ) throws -> DffReconstructionResult {
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: metaData)
        let frameCount = metadata.focalSweep.frames.count
        guard frameCount == metadata.focalSweep.frameCount,
              (DiopterSchedule.minFrameCount...DiopterSchedule.maxFrameCount).contains(frameCount) else {
            throw DffPipelineError.invalidInputFrames(
                "Scene Bundle frame count metadata \(metadata.focalSweep.frameCount) does not match supported stack size \(frameCount)"
            )
        }

        let workW = lut.workingWidth
        let workH = lut.workingHeight
        let outW = metadata.intrinsics.rgb.width
        let outH = metadata.intrinsics.rgb.height

        var refLuma: [Float] = []
        var frameLumas: [[Float]] = []
        var lensPositions: [Float] = []

        // Load PNGs one at a time inside autoreleasepool so no full-res buffers accumulate in RAM
        try autoreleasepool {
            let refURL = bundleURL.appendingPathComponent(metadata.lidar.referenceRgbFile)
            let refCG = try FocalStackRegistration.loadCGImage(at: refURL)
            refLuma = try FocalStackRegistration.downsampleCGImageToLuma(refCG, targetWidth: workW, targetHeight: workH)
        }

        frameLumas.reserveCapacity(metadata.focalSweep.frames.count)
        lensPositions.reserveCapacity(metadata.focalSweep.frames.count)
        for frameMeta in metadata.focalSweep.frames {
            try autoreleasepool {
                let frameURL = bundleURL.appendingPathComponent(frameMeta.file)
                let frameCG = try FocalStackRegistration.loadCGImage(at: frameURL)
                let luma = try FocalStackRegistration.downsampleCGImageToLuma(frameCG, targetWidth: workW, targetHeight: workH)
                frameLumas.append(luma)
                lensPositions.append(frameMeta.actualLensPosition)
            }
        }

        let destURL = bundleURL.appendingPathComponent("dff_depth.bin")
        let result = try reconstructFromLumaFrames(
            sceneId: metadata.sceneId,
            referenceLuma: refLuma,
            frameLumas: frameLumas,
            lensPositions: lensPositions,
            workingWidth: workW,
            workingHeight: workH,
            outputWidth: outW,
            outputHeight: outH,
            lut: lut,
            destinationURL: destURL,
            config: config
        )

        refLuma.removeAll(keepingCapacity: false)
        frameLumas.removeAll(keepingCapacity: false)
        return result
    }

    // MARK: - Dispatch Helpers

    private func encodeBoxFilter(
        enc: MTLComputeCommandEncoder,
        src: MTLTexture,
        tmp: MTLTexture,
        dst: MTLTexture,
        params: inout BoxFilterParamsCPU
    ) {
        let w = Int(params.width)
        let h = Int(params.height)
        enc.setComputePipelineState(boxHorizPSO)
        enc.setTexture(src, index: 0)
        enc.setTexture(tmp, index: 1)
        enc.setBytes(&params, length: MemoryLayout<BoxFilterParamsCPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: boxHorizPSO, width: w, height: h)

        enc.setComputePipelineState(boxVertPSO)
        enc.setTexture(tmp, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes(&params, length: MemoryLayout<BoxFilterParamsCPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: boxVertPSO, width: w, height: h)
    }

    private func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pso: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        let w = pso.threadExecutionWidth
        let h = max(1, pso.maxTotalThreadsPerThreadgroup / w)
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadsPerGroup)
    }

    private func makeLensTuple(_ values: [Float]) -> (
        Float, Float, Float, Float, Float, Float, Float, Float,
        Float, Float, Float, Float, Float, Float, Float, Float,
        Float, Float, Float, Float, Float, Float, Float, Float
    ) {
        func at(_ i: Int) -> Float { i < values.count ? values[i] : (values.last ?? 0) }
        return (
            at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7),
            at(8), at(9), at(10), at(11), at(12), at(13), at(14), at(15),
            at(16), at(17), at(18), at(19), at(20), at(21), at(22), at(23)
        )
    }
}
