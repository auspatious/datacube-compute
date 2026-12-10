# datacube-compute: repo review

Each bug listed under correctness was reproduced against the built package unless marked otherwise.

## Correctness bugs

1. **Float data with a nodata value that isn't NaN is treated as real data, and the output disagrees with itself.** The float32 path of `geomedian()` accepts `nodata=` but never uses it (`__init__.py:63-72`); Rust only skips NaN. `geomedian_block_processor` then counts valid pixels using the real nodata value. Repro: one valid pixel `[1, 2]` plus two pixels of -999 gives a geomedian of **-999** and **count = 1**. Fix: in Python, replace nodata with NaN before calling Rust, or raise an error when nodata isn't NaN for float input.
2. **`percentile` crashes the Python process on p > 1.** It hits a Rust index-out-of-bounds panic and raises `PanicException` (`percentile.rs:49`). Nothing checks that p is in [0, 1].
3. **`percentile` silently returns nodata when a pixel has 3 or fewer valid values** (`percentile.rs:42`, `data.len() > 3`). This rule isn't in the docstring, and returning a value like 7 for a pixel with 3 observations is a sensible thing to want.
4. **`geomedian_with_mads` can't take a `DataArray`, even though its type hint says it can.** It fails with `AttributeError: 'DataArray' object has no attribute 'dtypes'` (`__init__.py:293`). Even past that line, `.to_array()` in the block processor only exists on a `Dataset`.
5. **The `is_float` parameter of `geomedian_with_mads` does nothing.** Line 293 overwrites it. That line also compares against `"f"`, which only matches float32. A float64 input is treated as an integer type, gets `eps=0.1`, and then fails deep inside dask with "Cannot infer object returned…".
6. **Misspelled keyword arguments are silently ignored.** `geomedian(x, max_iters=1)` runs with the default 1000 iterations. The function takes `**kwargs`, so nothing catches the typo. Explicit keyword arguments would catch it and would also document themselves.
7. **An integer geomedian can come out equal to the nodata value** (not reproduced). For example, with uint16 `nodata=0`, any result that rounds to 0 looks like "no data". Values outside the type's range are also silently clamped by `as u16`. This is rare with real reflectance data, but nothing guards against it.
8. **Defaults don't match between functions.** int16 nodata defaults to `-1` in `geomedian()` but to `0` in `geomedian_block_processor`. The `count` band uses `nodata=9999`, a value a real count can reach.

## Packaging and tests

9. **README install instructions are wrong.** It says `git clone …` then `pip install datacube-compute`, which installs from PyPI, where this package doesn't exist. It should be `pip install .`.
10. **Every test file needs `geomad` and `odc-algo` installed just to import.** Without them, even the tests that don't compare against those libraries can't run. `pytest.importorskip` would let the rest of the suite run.

## Cleanup

- `geomedian()` sets `nodata` for float32 but never reads it, and `geomedian.rs` rounds a value that `from_f32` rounds again.
- `percentile` and `geomedian` both have a public wrapper plus a `_chunk`/`_column` function that adds no value. The 9 nearly identical `#[pyfunction]` wrappers in `lib.rs` could be one macro. Optional, since the code is stable.
- `.gitignore` lists `datacube_compute/_version.py`, which no longer exists. The `Cargo.toml` authors (`kieran`, `alex`) are out of date.
- There's no `[profile.release] lto = true / codegen-units = 1`. That's a cheap speed-up for a crate where performance is the point.
