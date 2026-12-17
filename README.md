# CUDA Ultrasound Beamforming

CUDA implementation of an ultrasound RF beamforming and image reconstruction pipeline.

## Highlights

- Accelerates beamforming with CUDA streams and a 1024-thread default block.
- Applies shared-memory channel-position caching, TX-distance caching, unrolled 9-tap interpolation, explicit FMA, and RF row-address hoisting.
- Measures the checked-in Base and Opt implementations across all six test cases.
- Includes a controlled ablation of stream count, block size, interpolation boundary splitting, and fast-math settings.
- Includes matched Nsight Compute profiles for the original baseline and current optimized build.

## Repository layout

```text
src/
  baseline/       Original GPU baseline
  optimized/      Optimized CUDA implementation
benchmarks/       Five-run timing and ablation results
docs/             Optimization and profiling reports
scripts/          Optional RF test-data download helper
```

## Requirements

- NVIDIA GPU and CUDA Toolkit
- GNU Make and a C++17 compiler
- Nsight Compute to open the archived profiling reports

## Build

Run either implementation from its directory:

```bash
make -C src/baseline
make -C src/optimized
```

The optimized Makefile defaults to 1024 threads per block. Override it with
`make -C src/optimized THREADS=...` when testing another block size.

## Test data and run

Large RF data, parameter text files, and ground-truth images are not committed.
The optional [`scripts/download_testdata.sh`](scripts/download_testdata.sh)
helper downloads and extracts RF data for Cases 01-03 only; it does not obtain
the parameter files or truth images. Install `gdown` with
`python3 -m pip install --user gdown`, then run the helper from any directory
and place the required files under `testcase/` and `truth/` at the repository
root:

```text
testcase/01.DAT
testcase/01.txt
truth/01.png
```

Generate and validate an image:

```bash
make -C src/optimized run CASE=01 OUT=image01.png
make -C src/optimized check CASE=01 OUT=image01.png
```

The same commands work for Cases 02-06 when their input and truth files are
available. The baseline uses the same Make targets under `src/baseline/`.

## Current benchmark results

The table below compares the checked-in Base and Opt sources using five
interleaved runs per case on an NVIDIA GeForce RTX 3070. Values are median
beamforming-stage times; the geometric-mean speedup is 1.82x. See
[`benchmarks/case_results.csv`](benchmarks/case_results.csv) for the per-case
results and [`benchmarks/ablation_timings.csv`](benchmarks/ablation_timings.csv)
for raw Opt ablations. The scheduling-only test that retains the Base kernel
is in [`benchmarks/base_kernel_streaming_timings.csv`](benchmarks/base_kernel_streaming_timings.csv).
Additional per-feature measurements are in
[`benchmarks/per_kernel_ablation_timings.csv`](benchmarks/per_kernel_ablation_timings.csv).

| Case | Base median | Opt median | Speedup |
|---|---:|---:|---:|
| 01 | 2.25964 s | 1.04776 s | 2.157x |
| 02 | 2.12250 s | 1.00564 s | 2.111x |
| 03 | 2.05812 s | 0.98183 s | 2.096x |
| 04 | 0.47678 s | 0.34999 s | 1.362x |
| 05 | 2.64425 s | 1.76842 s | 1.495x |
| 06 | 1.16714 s | 0.62046 s | 1.881x |

These are beamforming-stage timings, not full reconstruction-pipeline
timings. GPU results depend on hardware, driver, and system load.

The scheduling-only test kept the Base kernel unchanged: 8 streams achieved a
1.58x geometric-mean speedup, but current Opt was still 1.15x faster
(geometric mean) than Base with 8 streams. In the separate Opt ablation,
reducing Opt to one CUDA stream more than doubled the summed six-case median
time. Four, eight, and twelve streams were close in aggregate but varied by
case. Removing `-use_fast_math` or changing the block size from 1024 to 768
made no measurable aggregate difference in that screen; removing the
interpolation boundary split was about 1.9% slower. A controlled Case 01
comparison found that changing Base + 8 streams from 256 to 1024 threads per
block reduced the median stage time by about 4%, while Opt at the same block
size remained about 13% faster. Matched Nsight Systems traces show that the
advantage is not due to Opt having more streams or more kernel overlap. See
the optimization report for trace details, raw timings, and limitations.
The matched 1024-thread NCU replay measured Opt at 12.41 ms versus Base at
14.62 ms and counted about 52% fewer executed instructions. Opt's sampled
stalls are concentrated in LG/MIO throttling rather than DRAM bandwidth;
individual source-feature ablations did not show a statistically resolved
stage-time change. A fresh five-run block-size sweep found 1024 threads
nominally fastest in the six-case aggregate; 512 and 768 were within
measurement uncertainty, while 256 was about 2.2% slower. See
[`benchmarks/opt_block_size_timings.csv`](benchmarks/opt_block_size_timings.csv).

## Accuracy and verification

The current Base and Opt outputs were validated against all six truth images
using the project validator. RF inputs and truth images are not committed to
this repository; they were available locally for this benchmark.

| Case | Base accuracy | Opt accuracy |
|---|---:|---:|
| 01 | 100% | 100% |
| 02 | 99.9998% | 99.9992% |
| 03 | 100% | 100% |
| 04 | 99.9999% | 99.9985% |
| 05 | 100% | 99.9999% |
| 06 | 100% | 100% |

Every tested ablation variant was also accepted on all six cases.
`-use_fast_math` can change floating-point beam data. Both targets built with
GNU Make and CUDA Toolkit 12.0 in the benchmark environment.

## Nsight reports

Matched Nsight Compute profiles for Base and the checked-in Opt source are in
[`docs/nsight/`](docs/nsight/). Both profiles use Case 01 and the same NCU
sections. NCU reports one kernel launch, so its per-kernel duration does not
include the multi-beam stream overlap reflected in the stage-level benchmark.
Additional matched NCU profiles use 1024 threads and a 16-block grid for both
Base and Opt, controlling for the earlier profile's launch-shape difference.
Matched Nsight Systems traces for Base + 8 streams at 256 and 1024 threads
per block, and Opt at 1024 threads, are also in [`docs/nsight/`](docs/nsight/).
They show that Opt does not win by overlapping more kernels; the controlled
stage timings, per-feature ablations, and NCU interpretation are in the
optimization report.

## License

No project-wide license is included. Public visibility does not grant reuse
rights; confirm with the project contributors before adding one. Third-party
headers retain their own license notices.
