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

The archived Nsight Systems report for ver3 is:

- [ver3 Case 01 trace](./nsight/ver3_case01.nsys-rep)

Nsight Systems showed 188 beam kernel launches, because Case 01 has 188 beams. All 188 launches used `beamform_baseline_kernel`.

The CUDA API summary for ver3 showed:

| Operation | Count | Total time |
|---|---:|---:|
| cudaDeviceSynchronize | 1 | 1.162 s |
| cudaMalloc | 4 | 152.768 ms |
| cudaMemcpy | 191 | 28.965 ms |
| cudaLaunchKernel | 188 | 3.469 ms |
| cudaMemsetAsync | 188 | 2.636 ms |

The GPU kernel summary showed:

| Kernel | Instances | Total time | Average | Median |
|---|---:|---:|---:|---:|
| beamform_baseline_kernel | 188 | 4.032 s | 21.446 ms | 20.446 ms |

The report also confirmed the 188 independent output kernels were spread across 4 streams in the ver3 implementation.

The Nsight Systems D2H transfer summary showed:

| Operation | Count | Average | Total |
|---|---:|---:|---:|
| D2H beam copy | 188 | 3.601 us | 677 us |
| Beam memset | 188 | 4.275 us | 804 us |

The main scheduling bottleneck visible in Nsight Systems was the overall beam kernel workload, not the D2H/H2D copy volume. The D2H total was only 12.321 MB across 188 outputs.

## Nsight Compute: ver3

The archived ver3 NCU report is:

- [ver3 Case 01 full report](./nsight/ver3_case01_full.ncu-repz)

Representative launch:

- Block size: 256
- Grid: 64 blocks
- Registers/thread: 40
- Kernel duration: 9.94 ms
- Memory throughput: 41.90%
- Memory workload throughput: 16.93 Gbyte/s
- L1/TEX hit rate: 96.76%
- L2 hit rate: 32.25%
- Warp cycles per issued instruction: 6.58
- Theoretical occupancy: 100%
- Achieved occupancy: 22.79%

Nsight Compute identified the following:

- ALU utilization was 26.5% and not the dominant pipeline bottleneck.
- LSU/memory instruction utilization was 41.9% by executed-instruction count.
- L1TEX Long Scoreboard stalls were the largest stated stall reason.
- L1TEX stall represented about 41.5% of the 6.58 average cycles between instruction issues.
- Theoretical occupancy was 100%, but achieved occupancy was only 22.79%.
- This is consistent with workload imbalance, divergent warps, and long sampling/latency behavior rather than a bandwidth saturation.

The source counter warning is important: stall samples were attributed to instructions waiting for memory, not necessarily to the RF load instruction that produced the data. Therefore, the RF load and later consumers such as `val +=` must be analyzed together.

## Nsight Compute: Historical ver4 Mainline

A full selected-section NCU report was produced for the historical ver4 mainline:

- [ver4 Case 01 NCU report](./nsight/ver4_case01_full.ncu-repz)

Representative launch:

- Block size: 1024
- Grid: 16 blocks
- Registers/thread: 32
- Kernel duration: 13.99 ms
- Memory throughput: 32.15%
- Memory workload throughput: 15.38 Gbyte/s
- L1/TEX hit rate: 96.78%
- L2 hit rate: 26.47%
- Warp cycles per issued instruction: 14.73
- Theoretical occupancy: 66.67%
- Achieved occupancy: 65.92%

Compared with the ver3 report:

| Metric | ver3 | Final ver4 |
|---|---:|---:|
| Block size | 256 | 1024 |
| Registers/thread | 40 | 32 |
| Duration | 9.94 ms | 13.99 ms |
| Memory throughput | 41.90% | 32.15% |
| L1/TEX hit rate | 96.76% | 96.78% |
| L2 hit rate | 32.25% | 26.47% |
| Warp cycles/instruction | 6.58 | 14.73 |
| Theoretical occupancy | 100% | 66.67% |
| Achieved occupancy | 22.79% | 65.92% |

The comparison is informative but not directly a speed ranking:

- ver3 used 256 threads/block and a smaller launch shape.
- The historical ver4 mainline used 1024 threads/block and additional optimizations.
- A single launch profile is not a replacement for 5-run wall-clock median testing.
- The final kernel has better achieved occupancy, but more warp cycles per instruction.
- The historical ver4 stall-sampling report did not expose a complete CPI stall table because `smsp__pcsamp_sample_count` was unavailable in this profile.

## Nsight Interpretation

The NCU evidence supports the following conclusions:

1. Memory does not appear to be DRAM-bandwidth saturated.
2. L1/TEX hit rate remains high in both profiles, around 96.8%.
3. The likely limiting factors are memory latency, instruction scheduling, and workload imbalance.
4. The final 1024-block shape improves achieved occupancy to about 65.92%.
5. The final kernel still spends 14.73 warp cycles per issued instruction, compared with 6.58 for the older ver3 shape.
6. The 188 separate beam launches and stream scheduling can hide independent beam kernels, but stream overlap cannot remove the compute/memory cost of each beam.

## Recommended Nsight Follow-up

The archived profiles predate the ver33-inclusive optimized source in this
repository. To update the evidence, profile the checked-in baseline and
optimized versions with identical inputs and launch configuration:

1. Use Nsight Systems to capture full-pipeline transfer and stream overlap.
2. Use Nsight Compute on a representative beam kernel with scheduler, warp
   state, memory workload, instruction, and occupancy sections.
3. Compare kernel metrics separately from end-to-end wall-clock medians.
4. Confirm whether source-line sampling is available before drawing
   source-level conclusions.

## Nsight Report Files

- [ver3 full NCU report](./nsight/ver3_case01_full.ncu-repz)
- [ver3 Nsight Systems report](./nsight/ver3_case01.nsys-rep)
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
