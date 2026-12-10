# Datacube Compute

A library with fast implementations of algorithms for processing satellite images. Algorithms implemented:
1. Geometric Median and Median Absolute Deviation

Datacube-Compute uses Rust and Python together.


## Install

First install rust if not already installed:

``` bash
curl https://sh.rustup.rs -sSf | sh -s -- --default-toolchain stable -y
export PATH="$HOME/.cargo/bin:$PATH"
```

Then clone the repo and use pip to install the package:

``` bash
git clone https://github.com/auspatious/datacube-compute.git
pip install datacube-compute
```


## Tests

To run the tests (including performance benchmarking):

```bash
pip install --group dev .
pytest
```



## Versioning

To release a new version, update the [Cargo.toml](https://github.com/auspatious/datacube-compute/blob/main/Cargo.toml) file, and then create a release
on GitHub with the same version number.


## Algorithm Details

### Geometric Median and Median Absolute Deviation

#### Concepts

The input is a stack of satellite images of one area, taken on different dates. Each image has several bands. A band is the light measured in one wavelength range, for example red or near infrared. An observation is the values of all bands at one pixel on one date. Nodata is a value that marks a missing measurement, for example NaN (for float data types) or 0 (for integer data types). All calculations skip nodata values.

#### Geomedian

The geomedian is a median for values with more than one dimension. Each band is one dimension. For each pixel, the geomedian is the point with the smallest total distance to all observations of that pixel. A small number of unusual observations, for example clouds or shadows, move the geomedian only a small amount. The geomedian calculates all bands together, so the result keeps the relation between the bands. A separate median for each band does not keep this relation.

The code uses Weiszfeld's algorithm (an iterative method for the geomedian). It starts from the mean of the observations. Each step calculates a weighted average of the observations. An observation that is nearer to the current result gets more weight. The algorithm stops when the change between two steps is less than `eps`, or after `maxiters` steps.

Before the calculation, the code converts each value to `scale × value + offset`. After the calculation, it converts the geomedian back to the original range.

#### Median absolute deviations (MADs)

A MAD measures how much the observations of a pixel change over time. For each observation, the code calculates the distance to the geomedian. The MAD is the median of these distances. A low MAD shows that the pixel stays the same over time. A high MAD shows that the pixel changes, for example because of crops or flooding.

The code calculates three MADs. Each MAD uses a different distance:

- `emad` (Euclidean MAD) uses the straight-line distance between the two points. It measures change in brightness and in color.
- `smad` (spectral MAD) uses 1 minus the cosine of the angle between the two points. It measures change in color only.
- `bcmad` (Bray-Curtis MAD) uses the sum of the band differences divided by the sum of the band totals. It measures change relative to the brightness of the pixel.

The MADs use values in the original range, not the `scale` and `offset` range. The `count` output of `geomedian_with_mads` is the number of observations that have a valid value in every band.

#### Percentiles

A percentile is the value that is greater than a given fraction of the values. This library gives percentiles as fractions from 0.0 to 1.0. For example, the 0.5 percentile is the median, and the 0.9 percentile is greater than 90% of the values. For each pixel, `percentile` removes the nodata values and sorts the remaining values. It then selects the value at position `p × (n − 1)`, rounded to the nearest position. In this formula, `p` is the percentile and `n` is the number of valid values. If a pixel has too few valid values, the result is nodata.

### Components

The library has two parts. A Rust crate does the calculations. A Python package gives the interface that users call.

The Python package is in `datacube_compute/`. It has three public functions:

- `geomedian` takes a numpy array with the shape `(y, x, band, time)`. It returns the geomedian and the three MADs.
- `percentile` takes a numpy array with time as the first axis. It returns one array for each percentile.
- `geomedian_with_mads` takes an xarray `Dataset`. It returns a `Dataset` with the geomedian bands, the three MADs, and `count`.

The Rust crate is in `src/`. It has four files:

- `lib.rs` defines the `backend` module that Python imports. It uses PyO3, a library that connects Rust and Python.
- `geomedian.rs` contains the geomedian algorithm.
- `mad.rs` contains the three MAD calculations.
- `percentile.rs` contains the percentile algorithm.

### How the parts work together

maturin compiles the Rust crate into a native Python module, `datacube_compute/backend`. maturin is a build tool for Python packages written in Rust. The `pip install .` command runs maturin.

When you call `geomedian`, these steps occur:

1. Python makes sure that the array has four dimensions and a supported data type: float32, int16, or uint16.
2. Python calls the Rust function for that data type, for example `_geomedian_int16`.
3. Rust releases the Python global interpreter lock (GIL). The GIL lets only one thread run Python code at a time. Other Python threads can run during the calculation.
4. Rust divides the image into rows and calculates the rows in parallel on `num_threads` threads.
5. Rust returns the results to Python as numpy arrays.

`geomedian_with_mads` adds one more layer. It uses dask, a library that runs a calculation in parts, to divide the dataset into chunks of 100 × 100 pixels. You can change the chunk size with `work_chunks`. For each chunk, `geomedian_block_processor` converts the chunk to a numpy array and calls `geomedian`. It then converts the result back to a `Dataset`, calculates `count`, and sets the nodata value of each output band. The calculation starts only when you call `.compute()` on the result.


### References

Some references for the algorithms include:

* For the Geomedian: D. Roberts, N. Mueller and A. Mcintyre, "High-Dimensional Pixel Composites From Earth Observation Time Series," in IEEE Transactions on Geoscience and Remote Sensing, vol. 55, no. 11, pp. 6254-6264, Nov. 2017, doi: 10.1109/TGRS.2017.2723896.
* For the Median Absolute Deviations: D. Roberts, B. Dunn and N. Mueller, "Open Data Cube Products Using High-Dimensional Statistics of Time Series," IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium, Valencia, Spain, 2018, pp. 8647-8650, doi: 10.1109/IGARSS.2018.8518312.


## Documentation

Hosted at: [https://auspatious.github.io/datacube-compute/](https://auspatious.github.io/datacube-compute/)

To run locally: `zensical serve`
