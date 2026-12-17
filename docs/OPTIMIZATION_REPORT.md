# CUDA Beamforming: Base vs Opt

## Overview

This report compares the original CUDA beamformer (**Base**) with the
optimized implementation (**Opt**). It focuses on their implementation
differences and what the available Nsight Compute and Nsight Systems
measurements show.

- GPU: NVIDIA GeForce RTX 3070 (compute capability 8.6, 8 GiB)
- Profile workload: Case 01
- Base source: [`src/baseline/beamform.cu`](../src/baseline/beamform.cu)
- Opt source: [`src/optimized/beamform.cu`](../src/optimized/beamform.cu)

## Base

Base assigns one CUDA thread to each upsampled output sample. For each beam,
it launches the kernel, synchronizes, copies the result to the host, and then
continues to the next beam. Its default block size is 256 threads.

For each output sample, the kernel loops over every TX/RX pair and performs
the RF sample-index calculation and 9-tap interpolation. Each tap checks its
RF boundary inside the loop.

### Base profile analysis

The Case 01 Nsight Compute profile measured a 10.25 ms kernel duration and
22.81% achieved occupancy. It averaged 2.74 active warps and 0.48 eligible
warps per scheduler. The L1/TEX hit rate was 96.81%, while DRAM throughput
was 4.12%.

The low eligible-warp count indicates that relatively few warps were ready to
issue instructions at a given time in this profiled launch. The low DRAM
throughput does not, by itself, identify the kernel's limiting factor.

## Opt

Opt keeps the one-thread-per-output-sample mapping and the same RF data
layout, while changing the following:

| Area | Base | Opt |
|---|---|---|
| Beam scheduling | Processes beams sequentially | Queues beams round-robin across 8 CUDA streams |
| Synchronization and output | Synchronizes and copies after each beam | Synchronizes after queuing the beams, then copies results |
| Default block size | 256 threads | 1024 threads |
| Channel positions | Reads channel positions from global memory | Loads channel positions into shared memory per block |
| TX path distance | Computes the TX path during the TX/RX loop | Precomputes TX path distances for reuse in the RX accumulation |
| Sample indexing | Uses division and modulo for the upsample factor of 8 | Uses shift and mask for the same index mapping |
| Interpolation | Loops over 9 taps with a boundary check per tap | Uses an unrolled interior fast path and a boundary-safe edge path |
| Address calculation | Rebuilds the RF address for each tap | Hoists the TX/RX row base outside the tap accumulation |
| Accumulation | Uses regular multiply-add expressions | Uses explicit fused multiply-add operations |
| Math build option | Default math behavior | Built with `-use_fast_math` |

Together, these changes target launch/synchronization overhead, repeated
address and index work, and interpolation overhead. Opt also allocates space
for all beam outputs so independent beam kernels can be queued before the
device-wide synchronization.

### Five-run Base-to-Opt benchmark

The current checked-in Base and Opt sources were built and compared using
five interleaved runs per case on the RTX 3070. Values are median times for
the beamforming stage.

| Case | Base | Opt | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| 01 | 2.25964 s | 1.04776 s | 2.157x | 53.63% |
| 02 | 2.12250 s | 1.00564 s | 2.111x | 52.62% |
| 03 | 2.05812 s | 0.98183 s | 2.096x | 52.29% |
| 04 | 0.47678 s | 0.34999 s | 1.362x | 26.59% |
| 05 | 2.64425 s | 1.76842 s | 1.495x | 33.12% |
| 06 | 1.16714 s | 0.62046 s | 1.881x | 46.84% |

The geometric mean speedup across the six cases is **1.82x**. These timings
measure the beamforming stage, not the complete reconstruction pipeline.
Per-run measurements are available in
[`benchmarks/ablation_timings.csv`](../benchmarks/ablation_timings.csv).

### Does streaming alone make Base fastest?

In a separate five-run interleaved experiment, the Base kernel body and
256-thread block were kept unchanged. Only beam scheduling, output buffers,
and synchronization/copy timing were changed to queue beams across streams.
This isolates the effect of applying the multi-stream strategy to the
original kernel.

| Case | Base sequential | Base + 8 streams | Current Opt | Base + 8-stream speedup |
|---|---:|---:|---:|---:|
| 01 | 2.09299 s | 1.21640 s | 1.02607 s | 1.721x |
| 02 | 2.14771 s | 1.22470 s | 1.02468 s | 1.754x |
| 03 | 2.05003 s | 1.14920 s | 0.98706 s | 1.784x |
| 04 | 0.46809 s | 0.36841 s | 0.34842 s | 1.271x |
| 05 | 2.60061 s | 2.08332 s | 1.77766 s | 1.248x |
| 06 | 1.19477 s | 0.66328 s | 0.58912 s | 1.801x |

Using 8 streams with the Base kernel alone achieved a **1.58x geometric-mean
speedup** over sequential Base. The current Opt achieved **1.81x** in the
same batch and was faster than Base + 8 streams in every case. Thus, the
faster single-kernel Base profile does not make Base + streams the fastest
overall; streaming helps substantially, and the current Opt's combined
kernel and configuration changes add further benefit. The Base-kernel
stream-count comparison measured 1.02x, 1.50x, 1.58x, and 1.57x geometric
mean speedups for 1, 4, 8, and 12 streams, respectively.

Raw results for this focused test are in
[`benchmarks/base_kernel_streaming_timings.csv`](../benchmarks/base_kernel_streaming_timings.csv).

### Why does Opt beat Base + 8 streams?

The Case 01 Nsight Systems traces show that both versions queue the same 188
beam kernels across 8 streams. The default Base + 8-stream build (256 threads)
actually reaches more simultaneous kernels than Opt, so Opt's lead is not
explained by using more streams or obtaining more overlap. All three traces
overlap for at least 99% of their kernel timeline; the peak
simultaneous-kernel counts are shown below.

| Variant | Block / grid | Mean / median live kernel duration | Kernel timeline span | Peak simultaneous kernels |
|---|---:|---:|---:|---:|
| Base + 8 streams | 256 / 64 | 30.90 / 28.67 ms | 0.951 s | 8 |
| Base + 8 streams, block-size control | 1024 / 16 | 18.32 / 15.48 ms | 0.923 s | 6 |
| Opt, same block size | 1024 / 16 | 16.99 / 14.50 ms | 0.793 s | 7 |

Kernel durations in this table are individual GPU activities from one live
multi-stream trace; their sum exceeds the elapsed timeline because kernels
overlap. The control build changes only Base's block size from 256 to 1024;
its kernel body and 8-stream scheduling remain unchanged. The traces show why
the isolated NCU result is not predictive of live execution: a separate
single-launch replay measured Base + 8 streams at 10.80 ms and Opt at 13.19 ms,
but under the full stream workload the Base kernel's live durations are
longer. The replay and live trace measure different execution conditions.

An unprofiled, five-run interleaved Case 01 test gives a better estimate of
stage time:

| Variant | Median beamforming time |
|---|---:|
| Base + 8 streams, 256 threads | 1.18393 s |
| Base + 8 streams, 1024 threads | 1.13755 s |
| Opt, 8 streams, 1024 threads | 0.98765 s |

Changing Base to 1024 threads per block reduces this case's median by about
4%; Opt is still about 13% faster than the block-size-matched Base control.
This shows that block size contributes, but does not account for Opt's full
lead. The remaining difference is consistent with the combined Opt kernel
changes (including the interpolation fast path and reduced index/address
work), but this comparison does not isolate the contribution of each change.
The existing ablations found that removing fast math was effectively neutral
and removing the boundary split was about 1.9% slower; other kernel changes
were not individually ablated. Treat the trace as diagnostic evidence and the
interleaved stage timings as the performance comparison.

The raw five-run measurements are in
[`benchmarks/case01_blocksize_interleaved.csv`](../benchmarks/case01_blocksize_interleaved.csv).
The matched Nsight Systems traces are
[Base 256](./nsight/base_stream8_256_case01.nsys-rep),
[Base 1024 control](./nsight/base_stream8_1024_case01.nsys-rep), and
[Opt 1024](./nsight/opt_stream8_1024_case01.nsys-rep).

### Ablation results

To see which changes matter in the current implementation, we changed one
configuration or feature at a time, kept the other Opt settings fixed, and
compared five interleaved runs across all six cases. The table shows the sum
of each case's median beamforming time; lower is better.

| Build variant | Six-case sum of medians | Change vs Opt |
|---|---:|---:|
| Base | 10.7284 s | +85.8% |
| Opt: 8 streams, 1024 threads | 5.7741 s | Reference |
| Opt: 1 stream, 1024 threads | 11.8428 s | +105.1% |
| Opt: 4 streams, 1024 threads | 5.8592 s | +1.5% |
| Opt: 12 streams, 1024 threads | 5.7798 s | +0.1% |
| Opt: 8 streams, 768 threads | 5.7692 s | -0.1% |
| Opt without interpolation boundary split | 5.8812 s | +1.9% |
| Opt without `-use_fast_math` | 5.7814 s | +0.1% |

Interpretation:

- Reducing execution to one stream more than doubled the six-case total,
  supporting multi-stream scheduling as a high-impact change.
- Four, eight, and twelve streams were close in the six-case aggregate, while
  their per-case results differed. Eight streams remains a reasonable default,
  not a proven per-case optimum.
- In the first screen, 768 and 1024 threads were effectively tied overall;
  the broader same-batch sweep below nominally favors 1024, but not by a
  decisive margin over 512 or 768.
- Removing the boundary-split path caused a small, mixed change across cases;
  its contribution is modest compared with stream scheduling.
- Removing `-use_fast_math` had no measurable aggregate timing penalty in
  this run, and all six outputs remained accepted. It is a candidate to drop
  if a follow-up confirms the result and favors simpler numerical behavior.

### Four-size Opt block-size sweep

A separate five-run interleaved sweep compared 256, 512, 768, and 1024
threads with Opt's 8-stream scheduling and math settings held fixed. Values
are the sum of the six per-case median beamforming times from this batch.

| Threads per block | Six-case sum of medians | Change vs 1024 | Cases with lowest median |
|---:|---:|---:|---|
| 256 | 5.5339 s | +2.2% | 01 |
| 512 | 5.4658 s | +0.9% | 04 |
| 768 | 5.4744 s | +1.1% | 02 |
| 1024 | 5.4155 s | Reference | 03, 05, 06 |

Paired 95% bootstrap intervals for the mean time ratio versus 1024 were
1.0001–1.1052 for 256, 0.9906–1.0898 for 512, and 0.9784–1.0261 for 768
(30 case/round pairs, 30,000 resamples). The 1024-thread block had the
lowest aggregate median in this batch, but 512 and 768 were not
distinguishable from it; the 256-thread result was only marginally slower.
The best median varied by case, so 1024 is a reasonable aggregate default,
not a proven universal optimum. Every block-size variant passed validation
on all six cases. Raw measurements are in
[`benchmarks/opt_block_size_timings.csv`](../benchmarks/opt_block_size_timings.csv).

These are screening results, not proof that every remaining kernel-level
optimization is necessary. Differences near 1% should be treated as ties
given the observed run-to-run variation. Shared-memory channel caching,
TX-distance caching, row-base hoisting, and explicit FMA were not individually
disabled in this first screen; the follow-up ablations below test them.

### Additional single-feature kernel ablations

A second five-run, interleaved experiment kept Opt at 8 streams and 1024
threads, then disabled or reverted one kernel change at a time. The table
reports each variant's six-case sum of per-case median times relative to the
Opt reference from this same batch (5.6408 s). The paired confidence interval
is for the mean time ratio over the 30 case/round pairs, using a percentile
bootstrap with 30,000 resamples; every interval includes 1.0.

| Change from Opt | Change in sum of medians | Paired 95% CI for time ratio |
|---|---:|---:|
| Read channel positions from global memory (no shared cache) | +0.9% | 0.991–1.063 |
| Recompute TX distance in the TX loop (no distance array) | -1.3% | 0.964–1.017 |
| Use division/modulo for sample mapping | +1.3% | 0.994–1.089 |
| Recompute RF row base at interpolation taps | +1.7% | 0.997–1.085 |
| Replace explicit FMA with ordinary multiply-add expressions | -0.7% | 0.962–1.017 |
| Restore unfactored sample-time arithmetic | +1.3% | 0.984–1.071 |

All six variants passed validation on all six cases. The timing differences
are small relative to run-to-run variation, and the paired intervals do not
establish a measurable effect for any one of these changes. This does not
prove that the changes have no value in combination; it means their
individual contribution is not resolved by these measurements. Raw results
are in
[`benchmarks/per_kernel_ablation_timings.csv`](../benchmarks/per_kernel_ablation_timings.csv).

### Why these optimization directions

The directions came from inspecting the Base execution path and testing
hypotheses about its repeated work:

- **Beam scheduling:** Base launches, synchronizes, and copies each beam
  before starting the next. Since beams are independent, queuing them on
  multiple streams was a testable way to reduce serialized scheduling and
  synchronization.
- **Inner-loop work:** Every output sample traverses TX/RX pairs and performs
  9-tap interpolation. Caching reusable channel data, splitting interior and
  boundary interpolation paths, and hoisting RF address calculations were
  hypotheses for reducing repeated work in that hot path.
- **Index and arithmetic cost:** Replacing division/modulo for an upsample
  factor of eight with shift/mask operations, and testing fast math and fused
  multiply-add, targeted arithmetic repeated across the TX/RX loop.

Changes were screened with timing experiments, and candidate mainline
changes were checked for output correctness rather than assumed to be
beneficial. The matched NCU comparison below shows that Opt executes fewer
instructions, but also has more load/store-pipeline stalls and fewer eligible
warps. Occupancy and stall counters describe bottlenecks; neither alone is a
speedup measurement.

### Earlier Opt profile analysis

The earlier Case 01 Nsight Compute profile measured a 12.33 ms kernel
duration and 65.87% achieved occupancy. It averaged 7.91 active warps and
1.08 eligible warps per scheduler. The L1/TEX hit rate was 96.72%, and DRAM
throughput was 3.85%.

Compared with the earlier Base profile, this profile shows higher occupancy
and more eligible warps per scheduler, while cache hit rates are similar and
measured DRAM throughput is lower. The warp-cycles-per-issued-instruction
counter was 19.13, compared with 7.53 for Base. These counters describe
different execution characteristics; none alone establishes overall
performance.

## Profile Comparison

The paired profiles used the same Case 01 input, RTX 3070, and eight Nsight
Compute sections. Each report used 18 replay passes.

- [Base profile](./nsight/baseline_ver1_case01.ncu-repz)
- [Opt profile](./nsight/optimized_ver33_case01.ncu-repz)

| Metric | Base | Opt |
|---|---:|---:|
| Block / grid size | 256 / 64 | 1024 / 16 |
| Registers per thread | 38 (40 allocated) | 40 |
| Kernel duration | 10.25 ms | 12.33 ms |
| Memory throughput | 39.73% | 32.90% |
| DRAM throughput | 4.12% | 3.85% |
| L1/TEX hit rate | 96.81% | 96.72% |
| L2 hit rate | 30.74% | 26.68% |
| Achieved occupancy | 22.81% | 65.87% |
| Active warps per scheduler | 2.74 | 7.91 |
| Eligible warps per scheduler | 0.48 | 1.08 |
| Warp cycles per issued instruction | 7.53 | 19.13 |

This earlier pair did not match launch geometry: Base launched 64 blocks of
256 threads, while Opt launched 16 blocks of 1024 threads. On the RTX 3070's
46 SMs, the Opt grid exposes only 16 CTAs to an isolated replay; NCU reports
0.35 waves per SM and warns that the grid is too small to fill the device.
This explains why the isolated profile can make Base appear faster: its
64-block grid offers more parallel CTAs when no other stream's kernel is
running. It does not represent the live multi-stream stage.

### Matched 1024-thread NCU comparison

To control for that launch-shape difference, the Base kernel body was kept
unchanged and its block size was set to 1024, matching Opt's 16-block grid.
Both current implementations were profiled with the same eight NCU sections,
Case 01, and one selected kernel launch.

| Metric | Base, 1024 threads | Opt, 1024 threads |
|---|---:|---:|
| Kernel duration | 14.62 ms | 12.41 ms |
| Executed instructions | 1.106 billion | 0.530 billion |
| SM throughput | 28.95% | 32.93% |
| L1/TEX throughput | 84.81% | 97.15% |
| L1/TEX hit rate | 97.35% | 96.72% |
| DRAM throughput | 3.19% | 3.70% |
| Eligible warps per scheduler | 2.63 | 1.08 |
| LG throttle stall cycles per issued instruction | 0.39 | 6.33 |
| MIO throttle stall cycles per issued instruction | 0.01 | 2.51 |

With the same launch shape, Opt's isolated launch is about 15% faster and
executes about 52% fewer instructions. Its leading sampled stalls shift to
LG and MIO throttling, while DRAM throughput remains below 4% for both
versions and L1/TEX hit rates remain above 96%. This points to load/store
instruction-queue pressure and low warp eligibility in Opt, not saturation
of external DRAM bandwidth. The reduced instruction count more than
compensates in this isolated launch, but NCU replay still does not reproduce
the concurrency of the full 8-stream workload.

- [Matched Base NCU profile](./nsight/base_stream8_1024_matched_case01.ncu-repz)
- [Matched Opt NCU profile](./nsight/opt_stream8_1024_matched_case01.ncu-repz)

### Why the single-kernel profile can differ from beamforming runtime

The NCU profile replays one kernel launch in isolation. It does not represent
the live durations and resource contention of 188 queued beam kernels. The
Nsight Systems trace shows both implementations using the same 8-stream,
188-kernel schedule, while the five-run Case 01 timing confirms that Opt
remains faster when Base is also configured with 1024 threads per block.
Higher occupancy or a faster isolated launch alone therefore cannot predict
the complete multi-beam stage time.

## Performance and Correctness Evidence

Both checked-in implementations were validated against all six ground-truth
images using the project validator. The RF inputs and truth images are not
included in this portfolio repository; the measurements used the local
project datasets.

| Case | Base accuracy | Opt accuracy |
|---|---:|---:|
| 01 | 100% | 100% |
| 02 | 99.9998% | 99.9992% |
| 03 | 100% | 100% |
| 04 | 99.9999% | 99.9985% |
| 05 | 100% | 99.9999% |
| 06 | 100% | 100% |

Every tested ablation variant was also accepted on all six cases.

Both builds used `-lineinfo`, but the Nsight Compute Source page reports
SASS-level instructions; C++ source-line correlation has not been verified.
Matched Nsight Systems traces for Case 01 are included above. They profile
the CUDA activity for the beamforming workload; they do not establish which
individual source-level optimization accounts for the remaining Opt speedup.
