# Ultrasound Image Reconstruction GPU Acceleration

CUDA implementation of an ultrasound RF beamforming and image reconstruction pipeline.

## Summary

- Accelerates beamforming with CUDA streams and 1024 threads/block.
- Uses shared-memory channel positions, TX distance caching, unrolled interpolation, explicit FMA, and RF row-address hoisting.
- Benchmarks the original GPU baseline against the optimized implementation on Case 01-06.
- Uses Nsight Systems and Nsight Compute for scheduling and kernel profiling.
- Achieves approximately 1.32x to 2.08x speedup over the original ver1 implementation.

## Repository Structure

```text
src/
  baseline/       Original GPU baseline
  optimized/      Final optimized CUDA implementation
benchmarks/       Timing and validation results
docs/nsight/      Nsight Compute and Systems reports
docs/            Optimization analysis
scripts/          Test-data setup
```

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit
- GNU Make
- NVIDIA Nsight Systems and Nsight Compute for profiling

## Build

```bash
cd src/baseline
make

cd ../optimized
make
```

## Run

Place test data outside Git at the repository root:

```text
testcase/01.DAT
testcase/01.txt
truth/01.png
```

```bash
cd src/optimized
make run CASE=01 OUT=image01.png
./validate ../../result/image01.png ../../truth/01.png
```

Case 02-06 use the same pattern.

## Benchmark Results

| Case | ver1 median | Optimized ver4 median | Speedup |
|---|---:|---:|---:|
| 01 | 2.18590 s | 1.05240 s | 2.077x |
| 02 | 2.11660 s | 1.02872 s | 2.058x |
| 03 | 1.96349 s | 0.96856 s | 2.027x |
| 04 | 0.44397 s | 0.33729 s | 1.316x |
| 05 | 2.48593 s | 1.76486 s | 1.409x |
| 06 | 1.12026 s | 0.59790 s | 1.874x |

Full data is documented in [docs/OPTIMIZATION_REPORT.md](docs/OPTIMIZATION_REPORT.md).

## Accuracy

| Case | Accuracy |
|---|---:|
| 01 | 100% |
| 02 | 99.9991% |
| 03 | 100% |
| 04 | 99.9952% |
| 05 | 100% |
| 06 | 100% |

`-use_fast_math` may change raw floating-point beam data, but every generated PNG passes the project validator.

## Profiling

Representative Nsight Compute and Nsight Systems reports are stored in `docs/nsight/`.
