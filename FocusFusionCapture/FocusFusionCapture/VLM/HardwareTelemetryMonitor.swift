import Darwin
import Foundation
import os

enum ThermalLevel: String, Codable, Sendable, Comparable {
    case nominal
    case fair
    case serious
    case critical
    case unknown

    private var severity: Int {
        switch self {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        case .unknown: return -1
        }
    }

    static func < (lhs: ThermalLevel, rhs: ThermalLevel) -> Bool {
        lhs.severity < rhs.severity
    }

    init(processInfoState: ProcessInfo.ThermalState) {
        switch processInfoState {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .unknown
        }
    }
}

struct ProcessMemoryReading: Sendable, Equatable {
    let physFootprintBytes: UInt64
    let availableMemoryBytes: UInt64

    var physFootprintMB: Double {
        Double(physFootprintBytes) / (1024.0 * 1024.0)
    }

    var availableMemoryMB: Double {
        Double(availableMemoryBytes) / (1024.0 * 1024.0)
    }
}

protocol SystemResourceSampling: Sendable {
    func sampleMemory() -> ProcessMemoryReading
    func sampleThermalState() -> ThermalLevel
}

struct LiveSystemResourceSampler: SystemResourceSampling {
    func sampleMemory() -> ProcessMemoryReading {
        let phys = ProcessMemoryMonitor.currentPhysFootprintBytes()
        let avail = UInt64(max(os_proc_available_memory(), 0))
        return ProcessMemoryReading(physFootprintBytes: phys, availableMemoryBytes: avail)
    }

    func sampleThermalState() -> ThermalLevel {
        ThermalLevel(processInfoState: ProcessInfo.processInfo.thermalState)
    }
}

struct HardwareTelemetrySnapshot: Codable, Sendable, Equatable {
    let ttftMs: Double?
    let decodeTokPerSec: Double?
    let totalLatencyMs: Double
    let promptTokens: Int?
    let generatedTokens: Int
    let startPhysFootprintMB: Double
    let peakPhysFootprintMB: Double
    let endPhysFootprintMB: Double
    let startAvailableMemoryMB: Double
    let minAvailableMemoryMB: Double
    let endAvailableMemoryMB: Double
    let thermalStateStart: ThermalLevel
    let thermalStatePeak: ThermalLevel
    let thermalStateEnd: ThermalLevel

    enum CodingKeys: String, CodingKey {
        case ttftMs = "ttft_ms"
        case decodeTokPerSec = "decode_tok_per_sec"
        case totalLatencyMs = "total_latency_ms"
        case promptTokens = "prompt_tokens"
        case generatedTokens = "generated_tokens"
        case startPhysFootprintMB = "start_phys_footprint_mb"
        case peakPhysFootprintMB = "peak_phys_footprint_mb"
        case endPhysFootprintMB = "end_phys_footprint_mb"
        case startAvailableMemoryMB = "start_available_memory_mb"
        case minAvailableMemoryMB = "min_available_memory_mb"
        case endAvailableMemoryMB = "end_available_memory_mb"
        case thermalStateStart = "thermal_state_start"
        case thermalStatePeak = "thermal_state_peak"
        case thermalStateEnd = "thermal_state_end"
    }
}

final class HardwareTelemetryMonitor: @unchecked Sendable {
    private let sampler: any SystemResourceSampling
    private let lock = NSLock()

    private var startNs: UInt64 = 0
    private var firstTokenNs: UInt64?
    private var generatedTokens: Int = 0
    private var startMemory: ProcessMemoryReading
    private var peakPhysBytes: UInt64
    private var minAvailBytes: UInt64
    private var startThermal: ThermalLevel
    private var peakThermal: ThermalLevel

    init(
        sampler: any SystemResourceSampling = LiveSystemResourceSampler(),
        startTimeNs: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) {
        self.sampler = sampler
        let mem = sampler.sampleMemory()
        let thermal = sampler.sampleThermalState()
        self.startNs = startTimeNs
        self.startMemory = mem
        self.peakPhysBytes = mem.physFootprintBytes
        self.minAvailBytes = mem.availableMemoryBytes
        self.startThermal = thermal
        self.peakThermal = thermal
    }

    func recordSample(sampleThermalAndMemory: Bool = true) {
        guard sampleThermalAndMemory else { return }
        let mem = sampler.sampleMemory()
        let thermal = sampler.sampleThermalState()

        lock.lock()
        peakPhysBytes = max(peakPhysBytes, mem.physFootprintBytes)
        if mem.availableMemoryBytes > 0 {
            if minAvailBytes == 0 {
                minAvailBytes = mem.availableMemoryBytes
            } else {
                minAvailBytes = min(minAvailBytes, mem.availableMemoryBytes)
            }
        }
        if thermal > peakThermal {
            peakThermal = thermal
        }
        lock.unlock()
    }

    func recordEmittedToken(
        count: Int = 1,
        atNs: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) {
        guard count > 0 else { return }
        lock.lock()
        if firstTokenNs == nil {
            firstTokenNs = atNs
        }
        generatedTokens += count
        lock.unlock()
        recordSample(sampleThermalAndMemory: true)
    }

    func finish(
        atNs: UInt64 = DispatchTime.now().uptimeNanoseconds,
        promptTokens: Int? = nil,
        overrideGeneratedTokens: Int? = nil
    ) -> HardwareTelemetrySnapshot {
        let endMem = sampler.sampleMemory()
        let endThermal = sampler.sampleThermalState()

        lock.lock()
        let sNs = startNs
        let ftNs = firstTokenNs
        let tokenCount = overrideGeneratedTokens ?? generatedTokens
        let startMem = startMemory
        let peakPhys = max(peakPhysBytes, endMem.physFootprintBytes)
        let minAvail: UInt64
        if endMem.availableMemoryBytes > 0 {
            minAvail = minAvailBytes > 0 ? min(minAvailBytes, endMem.availableMemoryBytes) : endMem.availableMemoryBytes
        } else {
            minAvail = minAvailBytes
        }
        let sThermal = startThermal
        let pThermal = max(peakThermal, endThermal)
        lock.unlock()

        let metrics = Self.computeLatencyMetrics(
            startNs: sNs,
            firstTokenNs: ftNs,
            endNs: atNs,
            generatedTokens: tokenCount
        )

        return HardwareTelemetrySnapshot(
            ttftMs: metrics.ttftMs,
            decodeTokPerSec: metrics.decodeTokPerSec,
            totalLatencyMs: metrics.totalLatencyMs,
            promptTokens: promptTokens,
            generatedTokens: tokenCount,
            startPhysFootprintMB: Double(startMem.physFootprintBytes) / (1024.0 * 1024.0),
            peakPhysFootprintMB: Double(peakPhys) / (1024.0 * 1024.0),
            endPhysFootprintMB: endMem.physFootprintMB,
            startAvailableMemoryMB: startMem.availableMemoryMB,
            minAvailableMemoryMB: Double(minAvail) / (1024.0 * 1024.0),
            endAvailableMemoryMB: endMem.availableMemoryMB,
            thermalStateStart: sThermal,
            thermalStatePeak: pThermal,
            thermalStateEnd: endThermal
        )
    }

    /// Computes TTFT (ms), post-first-token decode throughput (tok/s), and total latency (ms).
    static func computeLatencyMetrics(
        startNs: UInt64,
        firstTokenNs: UInt64?,
        endNs: UInt64,
        generatedTokens: Int
    ) -> (ttftMs: Double?, decodeTokPerSec: Double?, totalLatencyMs: Double) {
        let totalNs = endNs >= startNs ? (endNs - startNs) : 0
        let totalMs = Double(totalNs) / 1_000_000.0

        guard let firstTokenNs, firstTokenNs >= startNs else {
            return (nil, nil, totalMs)
        }

        let ttftMs = Double(firstTokenNs - startNs) / 1_000_000.0
        let postFirstTokens = max(generatedTokens - 1, 0)
        guard postFirstTokens > 0, endNs > firstTokenNs else {
            return (ttftMs, postFirstTokens == 0 ? 0.0 : nil, totalMs)
        }

        let decodeSeconds = Double(endNs - firstTokenNs) / 1_000_000_000.0
        guard decodeSeconds > 0 else {
            return (ttftMs, nil, totalMs)
        }

        return (ttftMs, Double(postFirstTokens) / decodeSeconds, totalMs)
    }
}
