# Benchmarks

Reference performance measurements for `datacube-compute` `0.2.0` (`3dde606`) compared against `0.1.0` (`main` baseline) and `geomad 1.0.0`.

## Environment

- **Hardware**: Apple M4 Pro (14 cores), macOS (`arm64`)
- **Toolchain**: `rustc 1.96.0` (release build, `lto = "thin"`, `codegen-units = 1`), `Python 3.12.12`
- **Test suite**: Saved in [`benchmarks/v0.1.0_darwin_m4pro.json`](https://github.com/opendatacube/datacube-compute/blob/main/benchmarks/v0.1.0_darwin_m4pro.json) and [`benchmarks/v0.2.0_darwin_m4pro.json`](https://github.com/opendatacube/datacube-compute/blob/main/benchmarks/v0.2.0_darwin_m4pro.json)

## Running Locally

```bash
pip install --group dev .
pytest --benchmark-only --benchmark-save=baseline
# after changes:
pytest --benchmark-only --benchmark-compare=baseline --benchmark-columns=mean,min,max
# or compare directly against the committed 0.2.0 Apple M4 Pro snapshot:
pytest --benchmark-only --benchmark-compare=benchmarks/v0.2.0_darwin_m4pro.json
```

To skip benchmarks during regular unit testing:

```bash
pytest --benchmark-disable
```

## Continuous Benchmarks (CI)

Every push to `main` runs `pytest --benchmark-only` on `ubuntu-latest` and publishes the trend chart to GitHub Pages at [https://opendatacube.github.io/datacube-compute/dev/bench/](https://opendatacube.github.io/datacube-compute/dev/bench/) with an advisory 130% regression alert (`fail-on-alert: false`).

## Synthetic GeoMAD Benchmarks (`0.1.0` vs `0.2.0`)

Measured with `maxiters=1000`, `eps=1e-5`:

| Benchmark | Shape `(y, x, band, time)` | Threads | `0.1.0` mean (ms) | `0.2.0` mean (ms) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `test_benchmark` (`f32`) | `(100, 100, 10, 50)` | 1 | 36.96 | 18.73 | **1.97x** |
| `test_benchmark_int16` (`i16`) | `(100, 100, 10, 50)` | 1 | 36.75 | 19.18 | **1.92x** |
| `test_benchmark_uint16` (`u16`) | `(100, 100, 10, 50)` | 1 | 37.25 | 18.79 | **1.98x** |
| `test_benchmark_parallel` (`f32`) | `(100, 100, 10, 50)` | 4 | 11.18 | 5.52 | **2.03x** |
| `test_benchmark_parallel_int16` (`i16`) | `(100, 100, 10, 50)` | 4 | 12.92 | 5.54 | **2.33x** |
| `test_benchmark_parallel_uint16` (`u16`) | `(100, 100, 10, 50)` | 4 | 12.94 | 5.39 | **2.40x** |
| `test_benchmark_realistic_f32` (~40% NaN, ~10% clouds) | `(100, 100, 10, 150)` | 1 | 71.56 | 42.48 | **1.68x** |
| `test_benchmark_realistic_u16` (~40% nodata, ~10% clouds) | `(100, 100, 10, 150)` | 1 | 70.77 | 42.35 | **1.67x** |
| `test_benchmark_realistic_f32_parallel` | `(100, 100, 10, 150)` | 4 | 19.79 | 11.56 | **1.71x** |
| `test_benchmark_realistic_u16_parallel` | `(100, 100, 10, 150)` | 4 | 22.67 | 11.54 | **1.96x** |
| `test_benchmark_large_f32` | `(512, 512, 10, 50)` | 1 | 963.48 | 527.61 | **1.83x** |
| `test_benchmark_large_u16` | `(512, 512, 10, 50)` | 1 | 960.95 | 490.00 | **1.96x** |
| `test_benchmark_large_f32_parallel` | `(512, 512, 10, 50)` | 4 | 248.51 | 145.75 | **1.71x** |
| `test_benchmark_large_u16_parallel` | `(512, 512, 10, 50)` | 4 | 301.96 | 142.81 | **2.11x** |

### Percentile (`(50, 500, 500)`)

- Integer inputs (`uint8`, `int8`, `uint16`, `int16`): **9.51–9.85 ms** (`0.1.0`: `9.59–10.41 ms`)
- Float inputs (`float32`, `float64`): **17.97–18.31 ms** (`0.1.0`: `19.63–19.66 ms`)

## Real Sentinel-2 Fiji Benchmarks

Tested on the Fiji Sentinel-2 L2A 12-band `uint16` stack (71 timesteps, ~22–25 valid observations/pixel after cloud masking, ~10 Weiszfeld iterations on average, `scale=0.0001`, `eps=1e-4`, `maxiters=100`).

### `128x128` Zarr v3 fixture (`tests/data/fiji_s2_128x128.zarr`)

| Benchmark | Threads | `0.1.0` mean (ms) | `0.2.0` mean (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `test_benchmark_fiji_block_processor` | 1 | 44.15 | 37.34 | **1.18x** |
| `test_benchmark_fiji_block_processor_parallel` | 4 | 17.83 | 13.47 | **1.32x** |
| `test_benchmark_fiji_contiguous` | 1 | 36.06 | 28.27 | **1.28x** |
| `test_benchmark_fiji_contiguous_parallel` | 4 | 12.35 | 8.28 | **1.49x** |

`geomedian_block_processor` has been removed. The two `fiji_block_processor` benchmarks keep their names, but now time `_geomedian_block`, the per-chunk function that `geomedian_with_mads` runs on each Dask chunk. It skips the nodata resolution and dtype checks, which now run once per Dataset, but these take about 50 µs, so results remain comparable with the numbers above.

### `1001x1001` full Fiji stack & memory impact

In `0.2.0`, `geomedian_block_processor` passes per-band `(time, y, x)` views straight into Rust in 64-pixel cache-line tiles (`_geomedian_bands`) instead of copying into `input.to_array().transpose("y", "x", "band", "time")` and allocating a temporary `count_good` array. This eliminates **~7.5 GB** of temporary allocations per active `1600x1600x10x100` chunk.

Measured prior to the final `5600da4` Rust readability cleanup (output check vs `0.1.0`: 99.967% exact `uint16` match, 100.0% within ±1):

| Case | Threads | `0.1.0` mean (ms) | Optimized mean (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `geomedian_block_processor` | 1 | 2788.54 | 2370.86 | **1.18x** |
| `geomedian_block_processor` | 4 | 795.47 | 752.92 | **1.06x** |
| `geomedian_block_processor` | 8 | 481.10 | 352.02 | **1.37x** |
| Contiguous `geomedian` | 1 | 2557.77 | 2043.80 | **1.25x** |
| Contiguous `geomedian` | 4 | 707.11 | 672.16 | **1.05x** |
| Contiguous `geomedian` | 8 | 350.71 | 312.94 | **1.12x** |

## Ad-hoc Comparison vs `geomad 1.0.0`

Measured (`maxiters=1000`, `eps=1e-5`, max abs diff `<= 2.98e-6`) comparing `datacube_compute.geomedian` (geomedian + all 3 MADs) against `geomad` full GeoMAD (`nangeomedian_pcm` + `smad_pcm` + `bcmad_pcm` + `emad_pcm`) and `geomad` geomedian-only, prior to adding Vardi–Zhang damping and the tiled band path:

| Dataset | Threads | `datacube_compute` (ms) | `geomad` full (ms) | `geomad` only (ms) | vs Full | vs Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard_f32` `(100, 100, 10, 50)` | 1 | 17.23 | 92.76 | 44.77 | **5.38x** | **2.60x** |
| `standard_f32` `(100, 100, 10, 50)` | 4 | 5.39 | 55.01 | 12.70 | **10.21x** | **2.36x** |
| `realistic_f32` `(100, 100, 10, 150)` | 1 | 36.17 | 281.28 | 136.48 | **7.78x** | **3.77x** |
| `realistic_f32` `(100, 100, 10, 150)` | 4 | 10.03 | 163.28 | 35.03 | **16.28x** | **3.49x** |
| `large_f32` `(512, 512, 10, 50)` | 1 | 448.59 | 2319.83 | 1144.85 | **5.17x** | **2.55x** |
| `large_f32` `(512, 512, 10, 50)` | 4 | 130.87 | 1365.93 | 330.72 | **10.44x** | **2.53x** |
