# CUDA Ultrasound Beamforming

CUDA implementation of an ultrasound RF beamforming and image reconstruction pipeline.

## Highlights

- Accelerates beamforming with CUDA streams and a 1024-thread default block.
- Applies shared-memory channel-position caching, TX-distance caching, unrolled 9-tap interpolation, explicit FMA, and RF row-address hoisting.
- Compares the original GPU baseline with the optimized implementation across six test cases.
- Includes Nsight Compute profiles for the original baseline and the best available optimized build.

## Repository layout

```text
src/
  baseline/       Original GPU baseline
  optimized/      Optimized CUDA implementation
benchmarks/       Archived timing and validation results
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

## Archived benchmark results

The table below is the archived five-run, interleaved comparison of ver1
against the ver4 implementation before the ver33 sample-mapping change. The
checked-in optimized source includes that later ver33 change, so these numbers
are historical results, not a benchmark of the exact source snapshot in this
repository. See [`benchmarks/case_results.csv`](benchmarks/case_results.csv)
and [`docs/OPTIMIZATION_REPORT.md`](docs/OPTIMIZATION_REPORT.md) for details.

| Case | ver1 median | ver4 (pre-ver33) median | Speedup |
|---|---:|---:|---:|
| 01 | 2.18590 s | 1.05240 s | 2.077x |
| 02 | 2.11660 s | 1.02872 s | 2.058x |
| 03 | 1.96349 s | 0.96856 s | 2.027x |
| 04 | 0.44397 s | 0.33729 s | 1.316x |
| 05 | 2.48593 s | 1.76486 s | 1.409x |
| 06 | 1.12026 s | 0.59790 s | 1.874x |

These are beamforming timings from an NVIDIA GeForce RTX 3070 system. GPU
timings depend on hardware, driver, and system load.

## Accuracy and verification

The original project recorded the following truth-validation accuracy for the
optimized implementation. Those results were not rerun from this repository
because the input and truth datasets are not included.

| Case | Recorded accuracy |
|---|---:|
| 01 | 100% |
| 02 | 99.9991% |
| 03 | 100% |
| 04 | 99.9952% |
| 05 | 100% |
| 06 | 100% |

`-use_fast_math` can change floating-point beam data; the recorded PNG outputs
passed the project validator. Both baseline and optimized targets were
successfully built with CUDA Toolkit 12.0 and GNU Make in the environment used
to prepare this repository. Runtime validation requires the omitted datasets.

## Nsight reports

Selected Nsight Compute reports for the original ver1 baseline and the best
available ver4 optimized build are in [`docs/nsight/`](docs/nsight/). The ver4
profiles predate the ver33 sample-mapping change, so they do not profile the
exact optimized source currently checked in. No comparable Nsight Systems
trace is included.

## License

No project-wide license is included. Public visibility does not grant reuse
rights; confirm with the project contributors before adding one. Third-party
headers retain their own license notices.
