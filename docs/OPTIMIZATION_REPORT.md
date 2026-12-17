# Ultrasound Beamforming GPU Optimization Report

## 1. Overview

This report summarizes the CUDA beamforming optimization work for the ultrasound image reconstruction pipeline. The main target was `beamform_baseline_kernel`, especially its TX/RX channel loops and 9-tap RF interpolation.

The original baseline was `ver1`. The optimized implementation is descended from `ver4` and includes the later `ver33` sample-mapping change. It combines 8 CUDA streams, a 1024-thread default block, shared channel positions, TX distance caching, direct 9-tap accumulation, interpolation boundary splitting, explicit FMA, RF row-base hoisting, and precomputed sample scaling with shift/mask mapping.

Hardware:

- GPU: NVIDIA GeForce RTX 3070
- Compute capability: 8.6
- GPU memory: 8192 MiB

Test cases: 01 through 06.

## 2. Checked-in Optimized Configuration

The checked-in optimized source contains the following optimizations:

1. 1024 threads/block
2. 8 CUDA streams
3. `-use_fast_math`
4. Shared-memory cache for `xchan`
5. TX distance cache
6. Explicit interpolation boundary split
7. Direct 9-tap accumulation
8. Explicit `__fmaf_rn` operations
9. RF row-base hoisting outside the RX loop
10. Precomputed sample scaling and shift/mask sample-index mapping from ver33

The implementation is in [`src/optimized/beamform.cu`](../src/optimized/beamform.cu).

## 3. Archived ver4 Timing Batch

These are archived medians from a five-run ver4 benchmark batch. They are historical measurements and were not reproduced from the checked-in source snapshot. This is a separate measurement batch from the interleaved baseline comparison in the next section; the two tables should not be combined.

| Case | Median beamforming time |
|---|---:|
| 01 | 1.06559 s |
| 02 | 1.08794 s |
| 03 | 1.04956 s |
| 04 | 0.34871 s |
| 05 | 1.85224 s |
| 06 | 0.63377 s |

Each case produced identical beam data across five runs.

## 4. Archived Baseline versus ver4 Comparison

This archived comparison used the original `ver1` baseline and five interleaved runs per case. The optimized timing is from ver4 before the ver33 sample-mapping change was merged. Therefore this table does not measure the exact optimized source currently checked in.

| Case | ver1 median | ver4 (pre-ver33) median | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| 01 | 2.18590 s | 1.05240 s | 2.077x | 51.86% |
| 02 | 2.11660 s | 1.02872 s | 2.058x | 51.40% |
| 03 | 1.96349 s | 0.96856 s | 2.027x | 50.67% |
| 04 | 0.44397 s | 0.33729 s | 1.316x | 24.03% |
| 05 | 2.48593 s | 1.76486 s | 1.409x | 29.01% |
| 06 | 1.12026 s | 0.59790 s | 1.874x | 46.63% |

This archived comparison reports approximately 1.32x to 2.08x speedup over the original baseline across the six cases.

## 5. Accuracy

The original project recorded these truth-validation results for the optimized mainline. They were not rerun from this repository because the input and truth datasets are not included. The implementation did not retain exact baseline bitwise beam data because `-use_fast_math` changes floating-point evaluation.

Ground-truth validation results:

| Case | Accuracy |
|---|---:|
| 01 | 100% |
| 02 | 99.9991% |
| 03 | 100% |
| 04 | 99.9952% |
| 05 | 100% |
| 06 | 100% |

All cases were accepted. Beam data was also identical across five runs of that historical mainline for every case.

## 6. Optimization Evolution

| Version | Experiment | Result |
|---|---|---|
| ver1 | Original GPU baseline | Baseline |
| ver2 | 9-tap loop and tap arrays | Faster than ver1 |
| ver3 | 4 CUDA streams | 37.8% faster than ver2 |
| ver4 | 8 CUDA streams | Faster than 4-stream ver3 |
| ver6 | Warp RF sharing | About 37% slower |
| ver7 | Two output samples/thread | About 16.5% slower than ver4 |
| ver8 | Interpolation coefficients in constant memory | About 3x slower |
| ver9 | `xchan` in constant memory | About 4.3% slower |
| ver10 | Shared-memory `xchan` | About 2.62% faster |
| ver11 | `-use_fast_math` | About 7.16% faster |
| ver12 | Cache RX distances in a local array | About 18.3% slower |
| ver13 | Cache TX distances | About 1.31% faster |
| ver14 | `float4` RF loads | More than 2x slower |
| ver15 | `__ldg()` RF loads | About 12.37% slower |
| ver16 | `[tx][sample][rx]` RF layout | About 49.7% slower |
| ver17 | Texture-object RF cache | About 8.87% slower |
| ver18 | 24-register limit | About 6.30% slower |
| ver19 | 16-register limit | About 5.86% slower |
| ver20 | Reciprocal-square-root distance | About 3.0% slower |
| ver21 | 9-tap boundary split | About 7.34% faster |
| ver22 | Direct 9-tap accumulation | About 2.05% faster |
| ver23 | Fully written coefficient indices | About 2.01% faster |
| ver24 | Explicit `__fmaf_rn` accumulation | About 2.76% faster |
| ver25 | RF row-base hoisting | About 3.18% faster |
| ver26 | Precomputed sample scale/offset | 0-1.06% case-dependent, not adopted |
| ver29 | TX/RX-pair work unit with atomicAdd | About 54.8% slower |
| ver33 | Precomputed sample scale/offset and shift/mask mm/nn | 4-6.5% faster on 02-05, mixed on 01/06, adopted |
| ver34 | Removed the redundant `nn<upsamp` guard | Exact in all cases, mixed -5.97% to +6.19%, not adopted |
| ver31 | One kernel launch for all beams | Case-dependent; Case 01 improved, but results were mixed across 01-06, not adopted |
| ver32 | TX/shared-distance tile with block TX summation | Corrected variants passed accuracy validation but remained slower than the mainline, not adopted |

## 7. Block Size and Stream Count

Block-size testing showed case-dependent behavior:

| Case | Best block size | Median |
|---|---:|---:|
| 01 | 768 | 1.01810 s |
| 02 | 1024 | 1.06393 s |
| 03 | 768 | 0.99799 s |
| 04 | 768 | 0.33181 s |
| 05 | 1024 | 1.77905 s |
| 06 | 1024 | 0.60928 s |

Stream-count testing showed:

| Case | Best stream count | Median |
|---|---:|---:|
| 01 | 8 | 1.04876 s |
| 02 | 8 | 1.04400 s |
| 03 | 12 | 1.02672 s |
| 04 | 4 | 0.35594 s |
| 05 | 12 | 1.78413 s |
| 06 | 8 | 0.58386 s |

The best block size and stream count varied by case. The checked-in implementation uses 1024 threads and 8 streams as a practical single default, not as the fastest setting for every case. These screening results are historical and were not rerun from this repository checkout.

## 8. Rejected or Not-Recommended Changes

The following ideas were tested and rejected because they were slower, less stable, or too complex:

- Constant memory interpolation coefficients
- Constant memory `xchan`
- Warp-level RF sharing
- Two samples per thread
- Pair/atomic accumulation
- Reciprocal-square-root distance replacement
- `float4` RF loading
- `__ldg()` RF loading
- Texture-object RF loading
- `[tx][sample][rx]` RF layout
- 16/24-register limits
- RX-distance caching
- The ver26 precomputed sample scale/offset variant (distinct from the adopted ver33 mapping)
- Two-stream execution

## 9. Bottleneck Assessment

The kernel still spends substantial work in:

- `Nchan` TX x `Nchan` RX pairs per output sample (128 x 128 in most cases; Case 04 uses 64 x 64)
- One square root for RX and cached TX distances
- 9-tap RF/coefficients multiplication and accumulation
- Integer sample-index conversion
- Global RF loads
- 188-beam scheduling through streams

Small incremental optimization now produces only 1-3% improvements. Further work should therefore focus on larger structural changes rather than extra local micro-optimizations.

## 10. Recommended Next Phase

The original experiments also tested one-launch and TX/shared-distance tiling approaches; neither produced a faster, validated replacement across the cases. Further work should start with fresh full-pipeline and kernel profiling, then evaluate changes against all six cases:

1. Measure the complete pipeline, including RF loading, host-to-device transfer, beamforming, and scan conversion.
2. Use Nsight Systems to identify whether host/device transfer overlap is currently limiting total runtime.
3. Use Nsight Compute to profile a representative kernel after selecting a candidate change.
4. Re-run the same five-run, interleaved benchmark and truth validation before adopting any new implementation.

## 11. Conclusion

The archived ver1-versus-ver4 comparison reports 1.316x to 2.077x beamforming speedup across the six test cases, with accepted ground-truth accuracy. These historical figures should not be presented as a fresh benchmark of the checked-in ver33-inclusive source.

The remaining gains are likely to require changes to work partitioning or memory layout. The current kernel is close to the practical limit of the tested micro-optimization approach.

# Nsight Performance Analysis Report

## Nsight Systems

The only available Systems trace was captured for an intermediate ver3 build,
so it is not included in this baseline-versus-best profile set. A fresh trace
of the checked-in source is needed for current stream-overlap analysis.

## Nsight Compute: Original ver1 Baseline

The original GPU baseline profile is:

- [ver1 Case 01 stall report](./nsight/ver1_case01_stalls.ncu-repz)

Representative launch:

- Block size: 256
- Grid: 64 blocks
- Registers/thread: 38 (40 allocated)
- Kernel duration: 10.26 ms
- Warp cycles per issued instruction: 7.53
- Active warps per scheduler: 2.74
- Eligible warps per scheduler: 0.48

The report attributes about 47.7% of the average issue gap to L1TEX
scoreboard stalls. Stall samples identify where a warp waits, not necessarily
the instruction that produced the awaited data.

## Nsight Compute: Best Available Optimized Build

The best available optimized profile is from the historical ver4 build:

- [ver4 Case 01 NCU report](./nsight/ver4_case01_full.ncu-repz)

Representative launch:

- Block size: 1024
- Grid: 16 blocks
- Registers/thread: 40
- Kernel duration: 13.99 ms
- Memory throughput: 32.15%
- Memory workload throughput: 15.38 Gbyte/s
- L1/TEX hit rate: 96.78%
- L2 hit rate: 26.47%
- Warp cycles per issued instruction: 14.73
- Achieved occupancy: 65.92%

The ver4 profile predates the ver33 sample-mapping change and does not
represent the exact optimized source currently checked in.

| Metric | ver1 baseline | ver4 optimized profile |
|---|---:|---:|
| Block size | 256 | 1024 |
| Grid size | 64 | 16 |
| Registers/thread | 38 (40 allocated) | 40 |
| Kernel duration | 10.26 ms | 13.99 ms |
| Warp cycles/instruction | 7.53 | 14.73 |
| Eligible warps/scheduler | 0.48 | 1.38 |

These are single-kernel Nsight measurements, not end-to-end benchmark
results. The profiler adds overhead, and the launch configurations differ;
use the five-run interleaved timing table above for performance claims.

## Nsight Interpretation

The optimized profile indicates the following for its historical ver4
kernel:

1. Memory does not appear to be DRAM-bandwidth saturated.
2. Its L1/TEX hit rate is high at about 96.8%.
3. Memory latency and instruction scheduling remain relevant; high cache hit
   rate does not by itself establish the cause of all stalls.
4. The measured achieved occupancy is about 65.92%.

## Recommended Nsight Follow-up

The archived optimized profiles predate the ver33-inclusive source in this
repository. To update the comparison, profile the checked-in baseline and
optimized versions with identical inputs and launch configuration:

1. Capture the full pipeline with Nsight Systems to measure transfer and
   stream overlap.
2. Use Nsight Compute on representative baseline and optimized beam kernels
   with scheduler, warp
   state, memory workload, instruction, and occupancy sections.
3. Compare kernel metrics separately from end-to-end wall-clock medians.
4. Confirm whether source-line sampling is available before drawing
   source-level conclusions.

## Nsight Report Files

- [ver1 baseline NCU report](./nsight/ver1_case01_stalls.ncu-repz)
- [ver4 NCU report](./nsight/ver4_case01_full.ncu-repz)
- [Source stall-sampling NCU report](./nsight/ver4_case01_stall_sampling.ncu-repz)
- [Line-info source-sampling NCU report](./nsight/ver4_case01_lineinfo.ncu-repz)

## Latest Stall-Sampling Findings

The archived source stall-sampling profile collected `smsp__pcsamp_sample_count` for one representative beam kernel launch.

The scheduler found:

- Each scheduler issues an instruction every 1.9 cycles.
- An average of 7.92 active warps are available per scheduler.
- Only 1.38 warps are eligible to issue per cycle.
- This leaves 46.24% of issue-slot capacity unused according to Nsight.
- Warp cycles per issued instruction remain 14.73.
- Achieved occupancy is 65.92%.

The source counter table showed that the central loop has large sample counts on:

- Shared-memory loads for `sxchan`
- Floating-point FMA instructions
- MUFU square-root instructions
- Integer address/index calculation
- RCP, multiplication, and sample-index conversion
- RF/8-tap global-load instructions

The most heavily sampled central-loop instruction groups included:

| Instruction group | Example sample count |
|---|---:|
| Shared-memory loads | 2346 |
| Floating-point FMA | 15222 |
| RCP | 1377 |
| FMUL | 1678 |
| FMA/sample-index conversion | 1783 |
| Integer-to-signed conversion/mapping | 4479 |
| Global RF loads | 48 or fewer for individual representative loads |

The source counter warning for barrier stall metrics remained:

- `smsp__pcsamp_warps_issue_stalled_barrier_not_issued` was unavailable.
- Nsight could therefore report stall categories and instruction sampling, but not every barrier stall category.

## Data-Driven Next Optimization

The profiles do not establish that DRAM bandwidth is the limiting factor. The historical tests also found that warp-level RF reuse and corrected shared-distance tiling did not outperform the mainline. Any new approach should therefore be treated as a hypothesis and measured against the complete six-case workload; the profiling data alone does not justify another specific kernel redesign.
