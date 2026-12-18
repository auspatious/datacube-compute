# Datacube Compute

A library with fast implementations of algorithms for processing satellite images. Algorithms implemented:
1. Geometric Median and Median Absolute Deviations.
2. Percentiles

The library has two parts. A Rust crate does the calculations. A Python package gives the interface that users call.

## Install

```bash
pip install datacube-compute
```

For Dask-backed processing with `geomedian_with_mads`, also install `dask[array]`.

## Algorithms

### Geometric median (geomedian)

A multi-band median: per pixel, the point with the smallest total distance to all observations, with bands as dimensions. Unlike a per-band median, it keeps the relationship between bands, and outliers such as clouds and shadows have little effect.

- Computed with Weiszfeld's algorithm, starting from the mean and stopping when a step changes less than `eps` or after `maxiters` steps.
- Values are transformed to `scale × value + offset` for the calculation, and the result is transformed back.

### Median absolute deviations (MADs)

How much a pixel varies over time: the median distance from each observation to the geomedian. Low means stable; high means change, such as crops or flooding.

| Output  | Distance           | Measures                      |
| ------- | ------------------ | ----------------------------- |
| `emad`  | Euclidean          | Brightness and color change   |
| `smad`  | Cosine (1 − cos θ) | Color change only             |
| `bcmad` | Bray-Curtis        | Change relative to brightness |

MADs are in the original value range. `geomedian_with_mads` also returns `count`, the number of observations valid in every band.

### Percentiles

Per pixel, nodata values are removed and the value at sorted position `p × (n − 1)` is selected, rounded to the nearest position. Here `p` is the percentile as a fraction from 0.0 to 1.0, and `n` is the number of valid values, so 0.5 is the median. Pixels with too few valid values return nodata.

## Usage

### Geometric median & MADs on an `xarray.Dataset`

Use `geomedian_with_mads` for Dask-backed datasets, or `geomedian_block_processor` to process a single in-memory `xarray.Dataset` chunk directly without Dask:

```python
import numpy as np
import xarray as xr
from datacube_compute import geomedian_with_mads

rng = np.random.default_rng(0)
ds = xr.Dataset(
    {
        band: (
            ("time", "y", "x"),
            rng.integers(100, 5000, (10, 64, 64), dtype=np.uint16),
        )
        for band in ("red", "green", "blue")
    },
    coords={"y": np.arange(64), "x": np.arange(64)},
    attrs={"nodata": 0},
)

result = geomedian_with_mads(
    ds, scale=1 / 10_000, eps=1e-4, work_chunks=(32, 32)
).compute()
```

The returned `xarray.Dataset` contains each input band's geomedian plus `emad`, `smad`, `bcmad`, and `count` (valid observation count per pixel).

### Geometric median & MADs on a NumPy array

`geomedian` operates on 4D arrays with shape `(y, x, band, time)` and returns `(geomedian, mads)`:

```python
import numpy as np
from datacube_compute import geomedian

arr = np.random.default_rng(0).random((32, 32, 3, 10), dtype=np.float32)
gm, mads = geomedian(arr, num_threads=4)
# gm shape: (32, 32, 3), mads shape: (32, 32, 3) -> [emad, smad, bcmad]
```

### Temporal percentiles

`percentile` computes quantiles in `[0.0, 1.0]` along the first axis `(time, ...)`:

```python
import numpy as np
from datacube_compute import percentile

arr = np.random.default_rng(0).integers(0, 5000, (10, 32, 32), dtype=np.uint16)
p = percentile(arr, [0.1, 0.5, 0.9], nodata=0)
# p shape: (3, 32, 32)
```

### Supported dtypes & `nodata` defaults

| Dtype | `geomedian` / `xarray` default `nodata` | Notes |
| --- | --- | --- |
| `float32` | `NaN` | `nodata` is always `NaN` |
| `int16` | `-999` | ODC/DEA ARD convention |
| `uint16` | `0` | Landsat Collection 2 / Sentinel-2 L2A convention |

For `xarray.Dataset` inputs, `nodata` is inferred from dataset or band `attrs["nodata"]` when present and falls back to the dtype default above; passing an explicit `nodata` overrides the attributes (emitting a warning if they differ). `percentile` also supports `int8`, `uint8`, and `float64`.

### Examples

- **Sentinel-2 notebook:** See [`notebooks/Test_GeoMAD.ipynb`](https://github.com/opendatacube/datacube-compute/blob/main/notebooks/Test_GeoMAD.ipynb) for a simple walkthrough loading 3 months of Sentinel-2 L2A data, masking clouds with `scl`, and computing GeoMAD with Dask.
- **Full-scale production pipeline:** See [Digital Earth Pacific's `dep-geomad`](https://github.com/digitalearthpacific/dep-geomad) for an end-to-end production workflow using `datacube-compute` across Sentinel-2, Sentinel-1, and Landsat.

## Development

Install [Rust](https://rustup.rs/) and [uv](https://docs.astral.sh/uv/), then clone and install.

```bash
curl https://sh.rustup.rs -sSf | sh -s -- --default-toolchain stable -y
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/opendatacube/datacube-compute.git
cd datacube-compute
uv sync
```

## Tests

To run the tests (including performance benchmarking):

```bash
uv run pytest
```

## Linting and formatting

Python code is linted and formatted with [ruff](https://docs.astral.sh/ruff/) (config in `pyproject.toml`), run via [prek](https://prek.j178.dev/) hooks locally and in CI.

Run this once to set it up to run on every commit:

```bash
uv run prek install
```


### Rust lint/format will come soon...


## Versioning

Create a GitHub Release with a SemVer tag (`X.Y.Z` or `vX.Y.Z`). The release workflow automatically stamps `Cargo.toml` with the tag version, builds wheels + sdist, and publishes them to both GitHub Releases and PyPI.

## References

Some references for the algorithms include:

* For the Geomedian: D. Roberts, N. Mueller and A. Mcintyre, "High-Dimensional Pixel Composites From Earth Observation Time Series," in IEEE Transactions on Geoscience and Remote Sensing, vol. 55, no. 11, pp. 6254-6264, Nov. 2017, doi: 10.1109/TGRS.2017.2723896.
* For the Median Absolute Deviations: D. Roberts, B. Dunn and N. Mueller, "Open Data Cube Products Using High-Dimensional Statistics of Time Series," IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium, Valencia, Spain, 2018, pp. 8647-8650, doi: 10.1109/IGARSS.2018.8518312.

## Documentation

Hosted at: [https://opendatacube.github.io/datacube-compute/](https://opendatacube.github.io/datacube-compute/)

To run locally: `zensical serve`
