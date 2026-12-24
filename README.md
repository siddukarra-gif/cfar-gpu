# GPU-Accelerated CFAR Target Detection

CA-CFAR and OS-CFAR radar detection on synthetic range-Doppler maps, written in C++20 with OpenMP and CUDA.
The test suite compares OpenMP and CUDA detection masks against a sequential C++ reference. Shared-memory tiling applies to CA-CFAR.

Graduate project for *Parallel and Heterogeneous Computing*, University of Houston, Fall 2026. Author: Karra Sai Siddartha.

![Masking result](results/figures/fig14_masking_vs_distance.png)

## What it does

A radar produces a 2D map of received power over range and Doppler. CFAR (constant false alarm rate) detection gives every cell its own threshold, based on the cells around it:

```
detection  if   CUT  >  alpha * noise_estimate(training cells)
```

The window is 11 x 11 cells with a 3 x 3 guard block, which leaves 112 training cells. Two estimators are implemented:

- **CA-CFAR** uses the mean of the training cells. It is cheap, but a strong nearby target inflates the mean and hides weak targets (masking).
- **OS-CFAR** uses the 84th smallest of the 112 values. It is robust to masking, but every cell needs a selection step.

Alpha is calibrated analytically for exponential noise, so the measured false-alarm rate matches the design value. The program generates its own maps (noise, clutter regions, and targets at known positions), so every run has a ground truth to score against.

## Results (RTX 5070 Laptop GPU, Intel Core Ultra 9 285H CPU)

| 2048 x 2048 map, copies included | CA-CFAR | OS-CFAR |
|---|---|---|
| Sequential C++ | 192.5 ms | 4404 ms |
| OpenMP, 16 threads | 49.2 ms (3.9x) | 500.1 ms (8.8x) |
| CUDA | 2.25 ms (86x) | 40.8 ms (108x) |
| CUDA, shared-memory tiled | 2.12 ms (91x) | n/a |

- **GPU vs CPU:** CUDA was faster than OpenMP in the recorded scaling runs. At 8192², the sequential baseline was omitted and `mismatches = -1` means the reference comparison was skipped. At 2048², transfers account for roughly 65% of tiled32 CA time. The OS kernel accounts for about 95% of OS time.
- **Timing scope:** GPU timings cover input transfer, kernel and mask transfer. CPU timings use a host clock. Neither measures the full radar pipeline. The table uses five timed repetitions after warm-up. See [E1 measurements](results/raw/e1_scaling.csv).
- **Two different tiling measurements:** In the separate [Nsight Systems trace](results/raw/nsys_stats_2048.txt), mean CA kernel time fell from 0.7603 to 0.5564 ms (~27%, four launches each). In the 2048² E1 run, median kernel time fell from 0.8920 to 0.7271 ms (~18.5%, tiled32). Including transfers, E1 median time fell from 2.2506 to 2.1153 ms (~6%).
- **Tiling:** shared memory makes the CA kernel 8-33% faster. Nsight Compute shows why the gain is modest: the naive kernel already hits 97.7% in L1.
- **OS bottleneck:** the OS kernel is limited by L2 traffic (95% of peak), caused by a 512-byte per-thread scratch array.
- **Quality:** the measured false-alarm rate is within about 2% of the design value. With a strong target 2-5 cells away, CA finds 0.16% of the weak targets and OS finds 100%.

![Runtime](results/figures/fig03_runtime_vs_map_size.png)

The full write-up is in [`docs/report`](docs/report). All raw data is in [`results/raw`](results/raw), including the Nsight Compute and Nsight Systems output; screenshots of the test runs and profilers are in [`results/evidence`](results/evidence).

## Repository layout

```
include/cfar/     headers: map type, RNG, generator, CFAR, CUDA interface, evaluation, I/O
src/
  generator.cpp   noise, clutter and target generation (OpenMP), map checksum
  cfar.cpp        alpha calibration; sequential and OpenMP CA/OS detectors
  cuda_cfar.cu    CUDA kernels: CA naive, CA tiled (16x16, 32x8), OS
  evaluate.cpp    scores a mask against ground truth; overlay images
  io.cpp          .bin maps, BMP images, truth.csv
  main.cpp        command-line program, timing and quality CSVs
  hello_cuda.cu   toolchain check (vector add)
tests/            test_main.cpp (87 CPU checks), test_gpu.cpp (57 GPU checks)
scripts/          run_experiments.bat, plot_results.py, make_diagrams.py, profile_nsys.bat, open_outputs.bat
results/raw/      experiment CSVs, profiler output, experiment log
results/summary/  tables computed from the raw CSVs (speedups, confidence intervals, Pd)
results/figures/  report figures, numbered as in the report (fig01 ... fig16)
results/evidence/ screenshots: benchmark, tests passing, ptxas, Nsight Systems, VS profiler
docs/proposal/    project proposal
docs/report/      final report (.docx) and the script that generates it
```

## Building

Requirements: CMake 3.28+, a C++20 compiler with OpenMP, and CUDA Toolkit 12.8+ (developed with CUDA 13.5 and MSVC 19.51 / Visual Studio 2026 on Windows 11).

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\cfar_tests.exe
build\cfar_gpu_tests.exe
```

The default GPU target is compute capability 12.0 (RTX 50 series). For another GPU, pass its architecture, for example `-DCMAKE_CUDA_ARCHITECTURES=86` for an RTX 30 series card. To see the per-kernel register and local-memory report, add `-DCFAR_PTXAS_VERBOSE=ON`.

On Linux, the same commands work with GCC and `./build/cfar_tests`. The generated maps have identical checksums on MSVC and GCC.

## Running

```bat
:: one scenario, all backends, with timing and a detection summary
build\cfar.exe --scenario masking --rows 2048 --cols 2048 --seed 42 ^
     --backends seq,omp,cuda,tiled16,tiled32 --repeat 10 --out runs\masking

:: pictures: map_db.bmp, overlay_ca.bmp, overlay_os.bmp in the --out folder
build\cfar.exe --scenario clutter --rows 512 --cols 512 --seed 42 --out runs\clutter
```

| Option | Meaning |
|---|---|
| `--scenario` | `noise`, `isolated`, `masking` or `clutter` |
| `--rows`, `--cols`, `--seed` | map size and random seed |
| `--cfar` | `ca`, `os`, `both` (default) or `none` |
| `--backends` | any of `seq,omp,cuda,tiled16,tiled32` |
| `--pfa` | design false-alarm probability (default 1e-3) |
| `--repeat N` | timed repetitions after one warm-up; the median is reported |
| `--snr`, `--cnr`, `--mask-offset` | target, clutter and masking parameters |
| `--no-images`, `--no-verify` | skip pictures, or skip the comparison against the sequential reference |
| `--csv`, `--quality-csv` | append timing and quality rows to these files |

The overlay images mark detected targets in green, missed targets in yellow and false alarms in red.

## Reproducing the experiments

```bat
scripts\run_experiments.bat                          :: about 15 minutes, writes results CSVs
python scripts\plot_results.py results\raw results\figures
python scripts\make_diagrams.py results\figures
scripts\profile_nsys.bat                             :: Nsight Systems (administrator prompt)
```

The report itself is generated from `docs/report/build_report.js` (Node.js with the `docx` package). `docs/report/make_report.sh` builds it twice so the table of contents gets real page numbers (needs LibreOffice and poppler).

The experiments cover map-size scaling, OpenMP thread scaling, false-alarm calibration, detection vs SNR, masking distance and clutter strength. Fixed seeds reproduce the inputs. Timings depend on hardware, software and system load.

Profiling used three tools: Nsight Compute for kernel metrics (`results/raw/ncu_report_2048.txt`), Nsight Systems for the CPU/GPU timeline (`fig08_nsys_timeline.png`), and the Visual Studio CPU Usage profiler on a RelWithDebInfo build for the CPU hot paths, flame graph and hottest source line (`fig09_vs_cpu_usage_summary.png`, `fig10_vs_flame_graph.png`, `fig11_vs_hot_path_source_line.png`). On the CPU, about 63% of samples are inside `std::nth_element`, the OS-CFAR selection step.

## How correctness is checked

Every backend must return exactly the same mask as the sequential reference. To make that possible:

- the CA sum is accumulated in one fixed order on every backend;
- alpha is computed once in double precision and passed to every backend as the same float;
- the GPU multiplies use `__fmul_rn`, and fast-math is not used anywhere.

The original test runs passed 87 CPU and 57 GPU checks. These checks are separate from the scaling benchmarks. The suite covers the following cases:

- calibration against independently computed values, and its 95% confidence intervals contain the design Pfa in all six cases;
- a hand-worked 3 x 3 example;
- borders and the strict `>` rule, ties, the rank extremes k = 1 and k = N, and rejection of NaN, infinite or negative input;
- OpenMP with 1, 3 and 16 threads;
- every CUDA kernel on all scenarios, odd map sizes (257 x 131, 37 x 1000, 1 x 1) and other window shapes.

## References

1. H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans. Aerospace and Electronic Systems*, vol. AES-19, no. 4, pp. 608-621, 1983.
2. M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
3. NVIDIA, *CUDA C++ Best Practices Guide* and *Nsight Compute Profiling Guide*.
