# Tasks

## 1. Scene Inputs and Registered Color Stack

- [x] 1.1 Add a focus-rendering input loader that validates Scene Bundle v1 metadata, frame files, RGB dimensions, and required `dff_depth.bin`; verify missing, corrupt, and mismatched inputs return actionable errors without writing into the bundle.
- [x] 1.2 Reuse focal-stack registration to estimate reference-to-source warps and apply them to color frames; verify registered output coordinates align to the reference RGB frame and use existing registration test fixtures.
- [x] 1.3 Build rendering-time focus reliability from valid metric depth and local stack focus evidence, with optional aligned LiDAR support; verify invalid-depth taps are rejected and scenes without usable LiDAR still produce inputs for rendering.

## 2. Focus Rendering Algorithms

- [x] 2.1 Implement an all-in-focus compositor that selects and blends sharp registered source regions with depth-edge handling; verify a synthetic stack with different focused regions produces one image with detail from each region and returns best-available output for uncovered depth.
- [x] 2.2 Implement synthetic refocus rendering using selected focus distance, focus range, and blur strength; verify near, in-range, and far depth regions respond monotonically to the controls and output dimensions match the requested preview or export size.
- [x] 2.3 Add renderer tests for invalid depth, stack coverage limits, frame-registration failures, and buffer cleanup; verify failure cases return controlled errors or degraded output without mutating source bundle files.

## 3. Saved-Scene Focus Rendering UI

- [x] 3.1 Add a focus-rendering entry point to saved-scene review that passes bundle identity and blocks while conflicting capture or DfF work is active; verify supported scenes open the workflow and unavailable required inputs produce a clear explanation.
- [x] 3.2 Add all-in-focus and refocus previews, tap-to-focus coordinate mapping, a metric focus-distance slider, and blur range/strength controls; verify tapping a valid point updates distance and preview, while an unreliable point preserves the current setting and shows feedback.
- [x] 3.3 Add all-in-focus export and optional refocus save/share actions using standalone image export; verify exported images reflect the displayed result and source bundle files remain unchanged.
- [x] 3.4 Scope preview rendering, cancellation, and temporary-buffer release to the editor lifecycle; verify superseded renders are discarded, closing the editor releases render state, and recoverable failures leave scene review usable.

## 4. Integration Verification

- [x] 4.1 Verify end-to-end all-in-focus and tap-to-refocus flows on representative saved bundles with and without usable LiDAR, including full-resolution export and source-bundle immutability.
- [ ] 4.2 Verify preview responsiveness, export completion, memory cleanup, and graceful failure on supported iPhone hardware; record observed latency and peak memory for the implementation review.
