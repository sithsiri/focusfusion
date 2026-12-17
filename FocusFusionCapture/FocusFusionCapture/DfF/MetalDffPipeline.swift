import CoreGraphics
import Darwin
import Foundation
import Metal

struct DffRuntimeConfig: Sendable {
    var focusOperator: String = "modified_laplacian"
    var laplacianStep: Int = 1
    var filterMode: String = "guided"
    var guidedRadius: Int = 16
    var guidedEps: Float = 2e-4
    var bilateralRadius: Int = 9
    var bilateralSigmaSpace: Float = 6.0
    var bilateralSigmaColor: Float = 0.08
    var noiseFloor: Float = 4e-3
    var boundaryConfidenceScale: Float = 0.25
    var refineLensWithConfidence: Bool = true
    var refinementRadius: Int = 40
    var refinementMinWeight: Float = 1e-4
    var registration: RegistrationSettings = RegistrationSettings()
}

struct MemorySnapshot: Codable, Sendable, Equatable {
    let prePipelineBytes: UInt64
    let peakDuringDffBytes: UInt64
    let postTeardownBytes: UInt64

    enum CodingKeys: String, CodingKey {
        case prePipelineBytes = "pre_pipeline_bytes"
        case peakDuringDffBytes = "peak_during_dff_bytes"
        case postTeardownBytes = "post_teardown_bytes"
    }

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
    let appliedLUT: CalibrationLUT?

    init(
        sceneId: String,
        dffDepthURL: URL,
        outputWidth: Int,
        outputHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        latencyMs: Double,
        registrationMs: Double,
        metalComputeMs: Double,
        medianConfidence: Float,
        fallbackFrameCount: Int,
        memorySnapshot: MemorySnapshot,
        appliedLUT: CalibrationLUT? = nil
    ) {
        self.sceneId = sceneId
        self.dffDepthURL = dffDepthURL
        self.outputWidth = outputWidth
        self.outputHeight = outputHeight
        self.workingWidth = workingWidth
        self.workingHeight = workingHeight
        self.latencyMs = latencyMs
        self.registrationMs = registrationMs
        self.metalComputeMs = metalComputeMs
        self.medianConfidence = medianConfidence
        self.fallbackFrameCount = fallbackFrameCount
        self.memorySnapshot = memorySnapshot
        self.appliedLUT = appliedLUT
    }
}

struct FocusPeakExtractionResult: Sendable {
    let sceneId: String
    let workingWidth: Int
    let workingHeight: Int
    let lensPositionMap: [Float]
    let confidenceMap: [Float]
    let isBoundaryPeak: [Bool]
    let sweepLensPositions: [Float]
    let breathingSlope: Float
    let breathingIntercept: Float
    let validWarpCount: Int
    let totalFrameCount: Int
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
    var srcU8Tex: MTLTexture?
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
    var boundaryMapTex: MTLTexture?
    var refinedDenTex: MTLTexture?
    var depthWorkingTex: MTLTexture?
    var outDepthBuffer: MTLBuffer?

    init(
        device: MTLDevice,
        workWidth: Int,
        workHeight: Int,
        sliceCount: Int,
        outWidth: Int,
        outHeight: Int,
        focusSize: (width: Int, height: Int)? = nil,
        allocateOutputBuffers: Bool = true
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

        func makeTexArray(
            _ format: MTLPixelFormat,
            width: Int,
            height: Int,
            usage: MTLTextureUsage,
            storage: MTLStorageMode = .private
        ) throws -> MTLTexture {
            let desc = MTLTextureDescriptor()
            desc.textureType = .type2DArray
            desc.pixelFormat = format
            desc.width = width
            desc.height = height
            desc.arrayLength = sliceCount
            desc.mipmapLevelCount = 1
            desc.usage = usage
            desc.storageMode = storage
            guard let tex = device.makeTexture(descriptor: desc) else {
                throw DffPipelineError.metalUnavailable("Failed to allocate 2D array texture \(width)x\(height)x\(sliceCount)")
            }
            return tex
        }

        if let focusSize {
            srcU8Tex = try makeTexArray(
                .r8Unorm,
                width: focusSize.width,
                height: focusSize.height,
                usage: [.shaderRead],
                storage: .shared
            )
        } else {
            srcLumaTex = try makeTexArray(
                .r32Float,
                width: workWidth,
                height: workHeight,
                usage: [.shaderRead],
                storage: .shared
            )
            alignedStackTex = try makeTexArray(
                .r16Float,
                width: workWidth,
                height: workHeight,
                usage: [.shaderRead, .shaderWrite]
            )
        }

        guideTex = try makeTex2D(.r32Float, usage: [.shaderRead])
        rawVolumeTex = try makeTexArray(
            .r32Float,
            width: workWidth,
            height: workHeight,
            usage: [.shaderRead, .shaderWrite]
        )
        filteredVolumeTex = try makeTexArray(
            .r32Float,
            width: workWidth,
            height: workHeight,
            usage: [.shaderRead, .shaderWrite]
        )

        scratchRG0 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG1 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        guideStatsTex = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG2 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])
        scratchRG3 = try makeTex2D(.rg32Float, usage: [.shaderRead, .shaderWrite])

        lensMapTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])
        confMapTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])
        boundaryMapTex = try makeTex2D(.r8Uint, usage: [.shaderRead, .shaderWrite])
        refinedDenTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])

        if allocateOutputBuffers {
            depthWorkingTex = try makeTex2D(.r32Float, usage: [.shaderRead, .shaderWrite])
            let outBytes = outWidth * outHeight * MemoryLayout<Float>.size
            guard let buf = device.makeBuffer(length: outBytes, options: [.storageModeShared]) else {
                throw DffPipelineError.metalUnavailable("Failed to allocate output depth buffer (\(outBytes) bytes)")
            }
            outDepthBuffer = buf
        }
    }

    func releaseAll() {
        srcLumaTex = nil
        srcU8Tex = nil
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
        boundaryMapTex = nil
        refinedDenTex = nil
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

private struct HighResFocusParamsCPU {
    var workWidth: UInt32
    var workHeight: UInt32
    var focusWidth: UInt32
    var focusHeight: UInt32
    var sliceIndex: UInt32
    var focusOperator: UInt32
    var laplacianStep: Int32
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
    private let warpAndFocusHighResPSO: MTLComputePipelineState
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
    private let packWeightedLensWithFloorPSO: MTLComputePipelineState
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
        self.warpAndFocusHighResPSO = try makePSO("warpAndComputeFocusHighRes")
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
        self.packWeightedLensWithFloorPSO = try makePSO("packWeightedLensWithFloor")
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
                  let rawVol = scratch.rawVolumeTex else {
                throw DffPipelineError.metalUnavailable("Scratch context missing textures")
            }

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

            medianConf = try encodeAndRunDownstreamStages(
                cmd: cmd,
                enc: enc,
                scratch: scratch,
                sortedLensPositions: registered.lensPositions,
                workingWidth: workingWidth,
                workingHeight: workingHeight,
                outputWidth: outputWidth,
                outputHeight: outputHeight,
                lut: lut,
                destinationURL: destinationURL,
                config: config,
                metalStartNs: metalStart,
                metalMsOut: &metalMs,
                peakBytes: &peakBytes
            )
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
            ),
            appliedLUT: lut
        )
    }

    /// Runs working-resolution registration plus high-res (`focusWidth x focusHeight`) focus
    /// extraction pooled into the `workingWidth x workingHeight` 3D cost volume.
    func reconstructFromHighResU8Frames(
        sceneId: String,
        referenceLuma: [Float],
        frameLumasU8: [[UInt8]],
        focusWidth: Int,
        focusHeight: Int,
        lensPositions: [Float],
        workingWidth: Int,
        workingHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        lut: CalibrationLUT,
        destinationURL: URL,
        config: DffRuntimeConfig = DffRuntimeConfig()
    ) throws -> DffReconstructionResult {
        guard !frameLumasU8.isEmpty, frameLumasU8.count <= 24, frameLumasU8.count == lensPositions.count else {
            throw DffPipelineError.invalidInputFrames("Expected 1..24 frames matching lensPositions")
        }
        guard focusWidth >= workingWidth, focusHeight >= workingHeight else {
            throw DffPipelineError.invalidInputFrames("Invalid high-res focus dimensions \(focusWidth)x\(focusHeight)")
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
            var workingLumas: [[Float]] = frameLumasU8.map {
                FocalStackRegistration.downsampleU8ToPlanarF(
                    $0,
                    srcWidth: focusWidth,
                    srcHeight: focusHeight,
                    dstWidth: workingWidth,
                    dstHeight: workingHeight
                )
            }
            let registered = try FocalStackRegistration.estimateStackWarps(
                referenceLuma: referenceLuma,
                frameLumas: workingLumas,
                lensPositions: lensPositions,
                width: workingWidth,
                height: workingHeight,
                breathingPrior: (Float(lut.breathingPrior.slope), Float(lut.breathingPrior.intercept)),
                settings: config.registration
            )
            workingLumas.removeAll(keepingCapacity: false)
            let regEnd = DispatchTime.now().uptimeNanoseconds
            regMs = Double(regEnd - regStart) / 1_000_000.0
            fallbackCount = registered.frameWarps.filter(\.usedFallback).count

            let sortedIndices = lensPositions.indices.sorted { lensPositions[$0] < lensPositions[$1] }

            let metalStart = DispatchTime.now().uptimeNanoseconds
            let scratch = try DfFScratchContext(
                device: device,
                workWidth: workingWidth,
                workHeight: workingHeight,
                sliceCount: sortedIndices.count,
                outWidth: outputWidth,
                outHeight: outputHeight,
                focusSize: (focusWidth, focusHeight)
            )
            defer { scratch.releaseAll() }

            guard let guideTex = scratch.guideTex,
                  let srcU8Tex = scratch.srcU8Tex,
                  let rawVol = scratch.rawVolumeTex else {
                throw DffPipelineError.metalUnavailable("Scratch context missing high-res textures")
            }

            let workRegion = MTLRegionMake2D(0, 0, workingWidth, workingHeight)
            let rowBytesF32 = workingWidth * MemoryLayout<Float>.size
            registered.referenceLuma.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                guideTex.replace(region: workRegion, mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytesF32)
            }

            let focusRegion = MTLRegionMake2D(0, 0, focusWidth, focusHeight)
            for (sliceIdx, origIdx) in sortedIndices.enumerated() {
                frameLumasU8[origIdx].withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    srcU8Tex.replace(
                        region: focusRegion,
                        mipmapLevel: 0,
                        slice: sliceIdx,
                        withBytes: base,
                        bytesPerRow: focusWidth,
                        bytesPerImage: focusWidth * focusHeight
                    )
                }
            }

            guard let cmd = commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw DffPipelineError.metalUnavailable("Failed to create command buffer for high-res DfF pipeline")
            }

            let sx = Float(focusWidth) / Float(workingWidth)
            let sy = Float(focusHeight) / Float(workingHeight)
            let opId: UInt32 = (config.focusOperator == "tenengrad") ? 1 : 0

            for k in sortedIndices.indices {
                let w = registered.frameWarps[k]
                let m01Hi = w.m01 * (sx / sy)
                let m10Hi = w.m10 * (sy / sx)
                let m02Hi = sx * w.m02 + 0.5 * (sx - 1.0) * (1.0 - w.m00) - 0.5 * (sy - 1.0) * m01Hi
                let m12Hi = sy * w.m12 + 0.5 * (sy - 1.0) * (1.0 - w.m11) - 0.5 * (sx - 1.0) * m10Hi

                var hp = HighResFocusParamsCPU(
                    workWidth: UInt32(workingWidth),
                    workHeight: UInt32(workingHeight),
                    focusWidth: UInt32(focusWidth),
                    focusHeight: UInt32(focusHeight),
                    sliceIndex: UInt32(k),
                    focusOperator: opId,
                    laplacianStep: Int32(config.laplacianStep),
                    m00: w.m00,
                    m01: m01Hi,
                    m02: m02Hi,
                    m10: m10Hi,
                    m11: w.m11,
                    m12: m12Hi
                )
                enc.setComputePipelineState(warpAndFocusHighResPSO)
                enc.setTexture(srcU8Tex, index: 0)
                enc.setTexture(rawVol, index: 1)
                enc.setBytes(&hp, length: MemoryLayout<HighResFocusParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: warpAndFocusHighResPSO, width: workingWidth, height: workingHeight)
            }

            medianConf = try encodeAndRunDownstreamStages(
                cmd: cmd,
                enc: enc,
                scratch: scratch,
                sortedLensPositions: registered.lensPositions,
                workingWidth: workingWidth,
                workingHeight: workingHeight,
                outputWidth: outputWidth,
                outputHeight: outputHeight,
                lut: lut,
                destinationURL: destinationURL,
                config: config,
                metalStartNs: metalStart,
                metalMsOut: &metalMs,
                peakBytes: &peakBytes
            )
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
            ),
            appliedLUT: lut
        )
    }

    private func encodeFilterWtaAndRefinement(
        enc: MTLComputeCommandEncoder,
        scratch: DfFScratchContext,
        sortedLensPositions: [Float],
        workingWidth: Int,
        workingHeight: Int,
        config: DffRuntimeConfig
    ) throws {
        guard let guideTex = scratch.guideTex,
              let rawVol = scratch.rawVolumeTex,
              let filteredVol = scratch.filteredVolumeTex,
              let scratch0 = scratch.scratchRG0,
              let scratch1 = scratch.scratchRG1,
              let guideStats = scratch.guideStatsTex,
              let scratch2 = scratch.scratchRG2,
              let scratch3 = scratch.scratchRG3,
              let lensMap = scratch.lensMapTex,
              let confMap = scratch.confMapTex,
              let boundaryMap = scratch.boundaryMapTex,
              let refinedDen = scratch.refinedDenTex else {
            throw DffPipelineError.metalUnavailable("Scratch context missing downstream textures")
        }

        let nSlices = sortedLensPositions.count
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

        let lensTuple = makeLensTuple(sortedLensPositions)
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
        enc.setTexture(boundaryMap, index: 3)
        enc.setBytes(&wtaParams, length: MemoryLayout<WtaParamsCPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: wtaPeakPSO, width: workingWidth, height: workingHeight)

        if config.refineLensWithConfidence && config.filterMode != "none" {
            let uMin = sortedLensPositions.first ?? 0
            let uMax = sortedLensPositions.last ?? 1
            var rp = RefinePackParamsCPU(
                width: UInt32(workingWidth),
                height: UInt32(workingHeight),
                minWeight: config.refinementMinWeight,
                uMin: uMin,
                uMax: uMax
            )

            func encodeRefinementPass(radius: Int, useDenFloor: Bool) {
                if useDenFloor {
                    enc.setComputePipelineState(packWeightedLensWithFloorPSO)
                    enc.setTexture(lensMap, index: 0)
                    enc.setTexture(confMap, index: 1)
                    enc.setTexture(refinedDen, index: 2)
                    enc.setTexture(scratch0, index: 3)
                    enc.setBytes(&rp, length: MemoryLayout<RefinePackParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: packWeightedLensWithFloorPSO, width: workingWidth, height: workingHeight)
                } else {
                    enc.setComputePipelineState(packWeightedLensPSO)
                    enc.setTexture(lensMap, index: 0)
                    enc.setTexture(confMap, index: 1)
                    enc.setTexture(scratch0, index: 2)
                    enc.setBytes(&rp, length: MemoryLayout<RefinePackParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: packWeightedLensPSO, width: workingWidth, height: workingHeight)
                }

                var refBP = BoxFilterParamsCPU(width: UInt32(workingWidth), height: UInt32(workingHeight), radius: Int32(radius))
                var refGP = GuidedParamsCPU(width: UInt32(workingWidth), height: UInt32(workingHeight), sliceIndex: 0, eps: config.guidedEps)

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

                enc.setComputePipelineState(guidedPackRGPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch0, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setTexture(scratch2, index: 3)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedPackRGPSO, width: workingWidth, height: workingHeight)

                encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch0, dst: scratch1, params: &refBP)
                enc.setComputePipelineState(guidedComputeABPSO)
                enc.setTexture(guideStats, index: 0)
                enc.setTexture(scratch1, index: 1)
                enc.setTexture(scratch3, index: 2)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedComputeABPSO, width: workingWidth, height: workingHeight)
                encodeBoxFilter(enc: enc, src: scratch3, tmp: scratch0, dst: scratch3, params: &refBP)

                encodeBoxFilter(enc: enc, src: scratch2, tmp: scratch0, dst: scratch2, params: &refBP)
                enc.setComputePipelineState(guidedComputeABPSO)
                enc.setTexture(guideStats, index: 0)
                enc.setTexture(scratch2, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setBytes(&refGP, length: MemoryLayout<GuidedParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: guidedComputeABPSO, width: workingWidth, height: workingHeight)
                encodeBoxFilter(enc: enc, src: scratch1, tmp: scratch0, dst: scratch1, params: &refBP)

                enc.setComputePipelineState(unpackRefinedLensPSO)
                enc.setTexture(guideTex, index: 0)
                enc.setTexture(scratch3, index: 1)
                enc.setTexture(scratch1, index: 2)
                enc.setTexture(lensMap, index: 3)
                enc.setTexture(refinedDen, index: 4)
                enc.setBytes(&rp, length: MemoryLayout<RefinePackParamsCPU>.stride, index: 0)
                dispatch2D(encoder: enc, pso: unpackRefinedLensPSO, width: workingWidth, height: workingHeight)
            }

            if config.refinementRadius >= 24 {
                let pass1Radius = max(8, config.refinementRadius / 2)
                encodeRefinementPass(radius: pass1Radius, useDenFloor: false)
                encodeRefinementPass(radius: config.refinementRadius, useDenFloor: true)
            } else {
                encodeRefinementPass(radius: config.refinementRadius, useDenFloor: false)
            }
        }
    }

    private func encodeAndRunDownstreamStages(
        cmd: MTLCommandBuffer,
        enc: MTLComputeCommandEncoder,
        scratch: DfFScratchContext,
        sortedLensPositions: [Float],
        workingWidth: Int,
        workingHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        lut: CalibrationLUT,
        destinationURL: URL,
        config: DffRuntimeConfig,
        metalStartNs: UInt64,
        metalMsOut: inout Double,
        peakBytes: inout UInt64
    ) throws -> Float {
        guard let lensMap = scratch.lensMapTex,
              let confMap = scratch.confMapTex,
              let depthWorking = scratch.depthWorkingTex,
              let outBuf = scratch.outDepthBuffer else {
            throw DffPipelineError.metalUnavailable("Scratch context missing downstream textures")
        }

        try encodeFilterWtaAndRefinement(
            enc: enc,
            scratch: scratch,
            sortedLensPositions: sortedLensPositions,
            workingWidth: workingWidth,
            workingHeight: workingHeight,
            config: config
        )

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
            minDiopter: Float(max(lut.domain.minDiopter, 0.0)),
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
        metalMsOut = Double(metalEnd - metalStartNs) / 1_000_000.0

        peakBytes = max(peakBytes, ProcessMemoryMonitor.currentPhysFootprintBytes())

        let workRegion = MTLRegionMake2D(0, 0, workingWidth, workingHeight)
        let rowBytesF32 = workingWidth * MemoryLayout<Float>.size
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
        let medianConf = sampledConf.isEmpty ? 0 : sampledConf[sampledConf.count / 2]

        let outBytes = outputWidth * outputHeight * MemoryLayout<Float>.size
        try FileManager.default.createDirectory(
            at: destinationURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let rawOutData = Data(bytesNoCopy: outBuf.contents(), count: outBytes, deallocator: .none)
        try rawOutData.write(to: destinationURL, options: .atomic)
        if destinationURL.lastPathComponent == "dff_depth.bin" {
            let confURL = destinationURL
                .deletingLastPathComponent()
                .appendingPathComponent("dff_confidence.bin")
            try DffDepthBinary.write(
                depthMeters: confPixels,
                width: workingWidth,
                height: workingHeight,
                to: confURL
            )
        }
        return medianConf
    }

    /// Reconstructs `dff_depth.bin` from a saved Scene Bundle v1 directory without reading `lidar_depth.bin`.
    func processSceneBundle(
        at bundleURL: URL,
        lut: CalibrationLUT? = nil,
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory(),
        cameraPosition: String = "back_wide",
        destinationURL: URL? = nil,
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

        let resolvedCameraPosition = metadata.device.cameraPosition ?? cameraPosition
        let resolvedLUT: CalibrationLUT
        if let lut {
            resolvedLUT = lut
        } else {
            guard let active = CalibrationLUT.loadActive(
                machineId: metadata.device.machineId,
                cameraPosition: resolvedCameraPosition,
                overrideDirectory: overrideDirectory
            ) else {
                throw DffPipelineError.calibrationUnavailableForCamera(resolvedCameraPosition)
            }
            resolvedLUT = active
        }

        let outW = metadata.intrinsics.rgb.width
        let outH = metadata.intrinsics.rgb.height
        let (workW, workH) = resolvedLUT.orientedWorkingResolution(forWidth: outW, height: outH)
        let useHighResFocus = outW >= workW * 2 && outH >= workH * 2
        let focusW = useHighResFocus ? workW * 2 : workW
        let focusH = useHighResFocus ? workH * 2 : workH

        var refLuma: [Float] = []
        var lensPositions: [Float] = []
        lensPositions.reserveCapacity(metadata.focalSweep.frames.count)

        // Load PNGs one at a time inside autoreleasepool so no full-res buffers accumulate in RAM
        try autoreleasepool {
            let refURL = bundleURL.appendingPathComponent(metadata.lidar.referenceRgbFile)
            let refCG = try FocalStackRegistration.loadCGImage(at: refURL)
            refLuma = try FocalStackRegistration.downsampleCGImageToLuma(refCG, targetWidth: workW, targetHeight: workH)
        }

        let destURL = destinationURL ?? bundleURL.appendingPathComponent("dff_depth.bin")
        if useHighResFocus {
            var frameLumasU8: [[UInt8]] = []
            frameLumasU8.reserveCapacity(metadata.focalSweep.frames.count)
            for frameMeta in metadata.focalSweep.frames {
                try autoreleasepool {
                    let frameURL = bundleURL.appendingPathComponent(frameMeta.file)
                    let frameCG = try FocalStackRegistration.loadCGImage(at: frameURL)
                    let lumaU8 = try FocalStackRegistration.downsampleCGImageToLumaU8(
                        frameCG,
                        targetWidth: focusW,
                        targetHeight: focusH
                    )
                    frameLumasU8.append(lumaU8)
                    lensPositions.append(frameMeta.actualLensPosition)
                }
            }
            let result = try reconstructFromHighResU8Frames(
                sceneId: metadata.sceneId,
                referenceLuma: refLuma,
                frameLumasU8: frameLumasU8,
                focusWidth: focusW,
                focusHeight: focusH,
                lensPositions: lensPositions,
                workingWidth: workW,
                workingHeight: workH,
                outputWidth: outW,
                outputHeight: outH,
                lut: resolvedLUT,
                destinationURL: destURL,
                config: config
            )
            refLuma.removeAll(keepingCapacity: false)
            frameLumasU8.removeAll(keepingCapacity: false)
            return result
        } else {
            var frameLumas: [[Float]] = []
            frameLumas.reserveCapacity(metadata.focalSweep.frames.count)
            for frameMeta in metadata.focalSweep.frames {
                try autoreleasepool {
                    let frameURL = bundleURL.appendingPathComponent(frameMeta.file)
                    let frameCG = try FocalStackRegistration.loadCGImage(at: frameURL)
                    let luma = try FocalStackRegistration.downsampleCGImageToLuma(
                        frameCG,
                        targetWidth: workW,
                        targetHeight: workH
                    )
                    frameLumas.append(luma)
                    lensPositions.append(frameMeta.actualLensPosition)
                }
            }
            let result = try reconstructFromLumaFrames(
                sceneId: metadata.sceneId,
                referenceLuma: refLuma,
                frameLumas: frameLumas,
                lensPositions: lensPositions,
                workingWidth: workW,
                workingHeight: workH,
                outputWidth: outW,
                outputHeight: outH,
                lut: resolvedLUT,
                destinationURL: destURL,
                config: config
            )
            refLuma.removeAll(keepingCapacity: false)
            frameLumas.removeAll(keepingCapacity: false)
            return result
        }
    }

    /// Runs focal-stack registration + focus volume + filtering + WTA peak extraction for calibration
    /// without requiring an existing `CalibrationLUT`, releasing all intermediate GPU/CPU allocations before returning.
    func extractFocusPeakMaps(
        at bundleURL: URL,
        breathingPrior: (slope: Float, intercept: Float)? = nil,
        config: DffRuntimeConfig = DffRuntimeConfig()
    ) throws -> FocusPeakExtractionResult {
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: metaData)
        let frameCount = metadata.focalSweep.frames.count
        guard frameCount >= 3,
              frameCount == metadata.focalSweep.frameCount,
              (1...24).contains(frameCount) else {
            throw DffPipelineError.invalidInputFrames(
                "Calibration requires 3..24 frames, got \(frameCount)"
            )
        }

        let outW = metadata.intrinsics.rgb.width
        let outH = metadata.intrinsics.rgb.height
        let baseW = config.registration.workingWidth
        let baseH = config.registration.workingHeight
        let inputIsPortrait = outH > outW
        let baseIsPortrait = baseH > baseW
        let orientedW = (inputIsPortrait != baseIsPortrait) ? baseH : baseW
        let orientedH = (inputIsPortrait != baseIsPortrait) ? baseW : baseH
        let workW = min(outW, orientedW)
        let workH = min(outH, orientedH)
        let useHighResFocus = outW >= workW * 2 && outH >= workH * 2
        let focusW = useHighResFocus ? workW * 2 : workW
        let focusH = useHighResFocus ? workH * 2 : workH

        let preBytes = ProcessMemoryMonitor.currentPhysFootprintBytes()
        var peakBytes = preBytes

        var lensMapOut: [Float] = []
        var confMapOut: [Float] = []
        var isBoundaryOut: [Bool] = []
        var sweepLensOut: [Float] = []
        var fittedSlope: Float = config.registration.defaultBreathingSlope
        var fittedIntercept: Float = 1.0
        var validWarpCount = 0

        try autoreleasepool {
            var refLuma: [Float] = []
            try autoreleasepool {
                let refURL = bundleURL.appendingPathComponent(metadata.lidar.referenceRgbFile)
                let refCG = try FocalStackRegistration.loadCGImage(at: refURL)
                refLuma = try FocalStackRegistration.downsampleCGImageToLuma(refCG, targetWidth: workW, targetHeight: workH)
            }

            var lensPositions: [Float] = []
            lensPositions.reserveCapacity(frameCount)

            let registered: RegisteredLumaStack
            var frameLumasU8: [[UInt8]] = []
            var sortedIndices: [Int] = []

            if useHighResFocus {
                frameLumasU8.reserveCapacity(frameCount)
                for frameMeta in metadata.focalSweep.frames {
                    try autoreleasepool {
                        let frameURL = bundleURL.appendingPathComponent(frameMeta.file)
                        let frameCG = try FocalStackRegistration.loadCGImage(at: frameURL)
                        let lumaU8 = try FocalStackRegistration.downsampleCGImageToLumaU8(
                            frameCG,
                            targetWidth: focusW,
                            targetHeight: focusH
                        )
                        frameLumasU8.append(lumaU8)
                        lensPositions.append(frameMeta.actualLensPosition)
                    }
                }
                var workingLumas = frameLumasU8.map {
                    FocalStackRegistration.downsampleU8ToPlanarF(
                        $0,
                        srcWidth: focusW,
                        srcHeight: focusH,
                        dstWidth: workW,
                        dstHeight: workH
                    )
                }
                registered = try FocalStackRegistration.estimateStackWarps(
                    referenceLuma: refLuma,
                    frameLumas: workingLumas,
                    lensPositions: lensPositions,
                    width: workW,
                    height: workH,
                    breathingPrior: breathingPrior,
                    settings: config.registration
                )
                workingLumas.removeAll(keepingCapacity: false)
                sortedIndices = lensPositions.indices.sorted { lensPositions[$0] < lensPositions[$1] }
            } else {
                var frameLumas: [[Float]] = []
                frameLumas.reserveCapacity(frameCount)
                for frameMeta in metadata.focalSweep.frames {
                    try autoreleasepool {
                        let frameURL = bundleURL.appendingPathComponent(frameMeta.file)
                        let frameCG = try FocalStackRegistration.loadCGImage(at: frameURL)
                        let luma = try FocalStackRegistration.downsampleCGImageToLuma(
                            frameCG,
                            targetWidth: workW,
                            targetHeight: workH
                        )
                        frameLumas.append(luma)
                        lensPositions.append(frameMeta.actualLensPosition)
                    }
                }
                registered = try FocalStackRegistration.estimateStackWarps(
                    referenceLuma: refLuma,
                    frameLumas: frameLumas,
                    lensPositions: lensPositions,
                    width: workW,
                    height: workH,
                    breathingPrior: breathingPrior,
                    settings: config.registration
                )
                frameLumas.removeAll(keepingCapacity: false)
            }
            refLuma.removeAll(keepingCapacity: false)

            sweepLensOut = registered.lensPositions
            fittedSlope = registered.breathingSlope
            fittedIntercept = registered.breathingIntercept
            validWarpCount = registered.validWarpCount

            let scratch = try DfFScratchContext(
                device: device,
                workWidth: workW,
                workHeight: workH,
                sliceCount: registered.frameLumas.count,
                outWidth: workW,
                outHeight: workH,
                focusSize: useHighResFocus ? (focusW, focusH) : nil,
                allocateOutputBuffers: false
            )
            defer { scratch.releaseAll() }

            guard let guideTex = scratch.guideTex,
                  let lensMapTex = scratch.lensMapTex,
                  let confMapTex = scratch.confMapTex,
                  let boundaryMapTex = scratch.boundaryMapTex else {
                throw DffPipelineError.metalUnavailable("Scratch context missing peak extraction textures")
            }

            let workRegion = MTLRegionMake2D(0, 0, workW, workH)
            let rowBytesF32 = workW * MemoryLayout<Float>.size
            registered.referenceLuma.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                guideTex.replace(region: workRegion, mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytesF32)
            }

            guard let cmd = commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw DffPipelineError.metalUnavailable("Failed to create command buffer for peak extraction")
            }

            let opId: UInt32 = (config.focusOperator == "tenengrad") ? 1 : 0
            if useHighResFocus {
                guard let srcU8Tex = scratch.srcU8Tex,
                      let rawVol = scratch.rawVolumeTex else {
                    throw DffPipelineError.metalUnavailable("Scratch context missing high-res textures")
                }
                let focusRegion = MTLRegionMake2D(0, 0, focusW, focusH)
                for (sliceIdx, origIdx) in sortedIndices.enumerated() {
                    frameLumasU8[origIdx].withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        srcU8Tex.replace(
                            region: focusRegion,
                            mipmapLevel: 0,
                            slice: sliceIdx,
                            withBytes: base,
                            bytesPerRow: focusW,
                            bytesPerImage: focusW * focusH
                        )
                    }
                }
                frameLumasU8.removeAll(keepingCapacity: false)

                let sx = Float(focusW) / Float(workW)
                let sy = Float(focusH) / Float(workH)
                for k in sortedIndices.indices {
                    let w = registered.frameWarps[k]
                    let m01Hi = w.m01 * (sx / sy)
                    let m10Hi = w.m10 * (sy / sx)
                    let m02Hi = sx * w.m02 + 0.5 * (sx - 1.0) * (1.0 - w.m00) - 0.5 * (sy - 1.0) * m01Hi
                    let m12Hi = sy * w.m12 + 0.5 * (sy - 1.0) * (1.0 - w.m11) - 0.5 * (sx - 1.0) * m10Hi

                    var hp = HighResFocusParamsCPU(
                        workWidth: UInt32(workW),
                        workHeight: UInt32(workH),
                        focusWidth: UInt32(focusW),
                        focusHeight: UInt32(focusH),
                        sliceIndex: UInt32(k),
                        focusOperator: opId,
                        laplacianStep: Int32(config.laplacianStep),
                        m00: w.m00,
                        m01: m01Hi,
                        m02: m02Hi,
                        m10: m10Hi,
                        m11: w.m11,
                        m12: m12Hi
                    )
                    enc.setComputePipelineState(warpAndFocusHighResPSO)
                    enc.setTexture(srcU8Tex, index: 0)
                    enc.setTexture(rawVol, index: 1)
                    enc.setBytes(&hp, length: MemoryLayout<HighResFocusParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: warpAndFocusHighResPSO, width: workW, height: workH)
                }
            } else {
                guard let srcTex = scratch.srcLumaTex,
                      let alignedStack = scratch.alignedStackTex,
                      let rawVol = scratch.rawVolumeTex else {
                    throw DffPipelineError.metalUnavailable("Scratch context missing working textures")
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
                            bytesPerImage: rowBytesF32 * workH
                        )
                    }
                }
                for k in registered.frameLumas.indices {
                    let w = registered.frameWarps[k]
                    var wp = WarpParamsCPU(
                        width: UInt32(workW),
                        height: UInt32(workH),
                        sliceIndex: UInt32(k),
                        m00: w.m00, m01: w.m01, m02: w.m02,
                        m10: w.m10, m11: w.m11, m12: w.m12
                    )
                    enc.setComputePipelineState(warpLumaPSO)
                    enc.setTexture(srcTex, index: 0)
                    enc.setTexture(alignedStack, index: 1)
                    enc.setBytes(&wp, length: MemoryLayout<WarpParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: warpLumaPSO, width: workW, height: workH)
                }
                for k in registered.frameLumas.indices {
                    var fp = FocusParamsCPU(
                        width: UInt32(workW),
                        height: UInt32(workH),
                        sliceIndex: UInt32(k),
                        focusOperator: opId,
                        laplacianStep: Int32(config.laplacianStep)
                    )
                    enc.setComputePipelineState(computeFocusPSO)
                    enc.setTexture(alignedStack, index: 0)
                    enc.setTexture(rawVol, index: 1)
                    enc.setBytes(&fp, length: MemoryLayout<FocusParamsCPU>.stride, index: 0)
                    dispatch2D(encoder: enc, pso: computeFocusPSO, width: workW, height: workH)
                }
            }

            try encodeFilterWtaAndRefinement(
                enc: enc,
                scratch: scratch,
                sortedLensPositions: registered.lensPositions,
                workingWidth: workW,
                workingHeight: workH,
                config: config
            )

            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            peakBytes = max(peakBytes, ProcessMemoryMonitor.currentPhysFootprintBytes())

            let pixelCount = workW * workH
            lensMapOut = [Float](repeating: 0, count: pixelCount)
            confMapOut = [Float](repeating: 0, count: pixelCount)
            var boundaryBytes = [UInt8](repeating: 0, count: pixelCount)

            lensMapOut.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                lensMapTex.getBytes(base, bytesPerRow: rowBytesF32, from: workRegion, mipmapLevel: 0)
            }
            confMapOut.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                confMapTex.getBytes(base, bytesPerRow: rowBytesF32, from: workRegion, mipmapLevel: 0)
            }
            boundaryBytes.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                boundaryMapTex.getBytes(base, bytesPerRow: workW, from: workRegion, mipmapLevel: 0)
            }
            isBoundaryOut = boundaryBytes.map { $0 != 0 }
        }

        let postBytes = ProcessMemoryMonitor.currentPhysFootprintBytes()
        return FocusPeakExtractionResult(
            sceneId: metadata.sceneId,
            workingWidth: workW,
            workingHeight: workH,
            lensPositionMap: lensMapOut,
            confidenceMap: confMapOut,
            isBoundaryPeak: isBoundaryOut,
            sweepLensPositions: sweepLensOut,
            breathingSlope: fittedSlope,
            breathingIntercept: fittedIntercept,
            validWarpCount: validWarpCount,
            totalFrameCount: frameCount,
            memorySnapshot: MemorySnapshot(
                prePipelineBytes: preBytes,
                peakDuringDffBytes: peakBytes,
                postTeardownBytes: postBytes
            )
        )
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
