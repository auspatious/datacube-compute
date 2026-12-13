# Datacube Compute

A library with fast implementations of algorithms for processing satellite images.

## Install

```bash
pip install datacube-compute
```

### From source

First install Rust if not already installed:

```bash
curl https://sh.rustup.rs -sSf | sh -s -- --default-toolchain stable -y
export PATH="$HOME/.cargo/bin:$PATH"
```

Then clone the repo and install locally:

```bash
git clone https://github.com/auspatious/datacube-compute.git
pip install ./datacube-compute
```

## Tests

To run the tests (including performance benchmarking):

```bash
pip install --group dev .
pytest
```



## Versioning

Create a GitHub Release with a SemVer tag (`X.Y.Z` or `vX.Y.Z`). The release workflow automatically stamps `Cargo.toml` with the tag version, builds wheels + sdist, and publishes them to both GitHub Releases and PyPI.

## References

Some references for the algorithms include:

* For the Geomedian: D. Roberts, N. Mueller and A. Mcintyre, "High-Dimensional Pixel Composites From Earth Observation Time Series," in IEEE Transactions on Geoscience and Remote Sensing, vol. 55, no. 11, pp. 6254-6264, Nov. 2017, doi: 10.1109/TGRS.2017.2723896.
* For the Median Absolute Deviations: D. Roberts, B. Dunn and N. Mueller, "Open Data Cube Products Using High-Dimensional Statistics of Time Series," IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium, Valencia, Spain, 2018, pp. 8647-8650, doi: 10.1109/IGARSS.2018.8518312.

## Documentation

Hosted at: [https://auspatious.github.io/datacube-compute/](https://auspatious.github.io/datacube-compute/)

To run locally: `zensical serve`
