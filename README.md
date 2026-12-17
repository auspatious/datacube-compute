# Datacube Compute

A library with fast implementations of algorithms for processing satellite images.

## Install

```bash
pip install datacube-compute
```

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
