import numpy as np
import pytest
import xarray as xr

from datacube_compute import (
    geomedian_mads,
    geomedian_mads_numpy,
    geomedian_with_mads,
)

NODATA = 0
BANDS = ("red", "green", "blue")


@pytest.fixture
def ds():
    """Small uint16 Dataset (time, y, x) with ~10% nodata per band."""
    rng = np.random.default_rng(0)
    shape = (20, 10, 12)
    data_vars = {}
    for band in BANDS:
        data = rng.integers(1, 10_000, size=shape, dtype=np.uint16)
        data[rng.random(shape) < 0.1] = NODATA
        data[:, 0, 0] = NODATA  # A pixel with no observations
        data_vars[band] = (("time", "y", "x"), data)
    return xr.Dataset(data_vars, coords={"y": range(10), "x": range(12)})


def _run(ds):
    # Small work_chunks so the result is stitched from several dask chunks
    return geomedian_mads(ds, work_chunks=(4, 5), nodata=NODATA, eps=1e-4).compute()


def test_matches_numpy(ds):
    out = _run(ds)
    arr = ds.to_dataarray(dim="band").transpose("y", "x", "band", "time").values
    gm, mads = geomedian_mads_numpy(arr, nodata=NODATA, eps=1e-4)

    for i, band in enumerate(BANDS):
        np.testing.assert_array_equal(out[band].values, gm[:, :, i])
        assert out[band].dtype == np.uint16
    for i, name in enumerate(("emad", "smad", "bcmad")):
        np.testing.assert_array_equal(out[name].values, mads[:, :, i])


def test_count(ds):
    out = _run(ds)
    expected = (ds.to_dataarray(dim="band") != NODATA).all("band").sum("time")
    np.testing.assert_array_equal(out["count"].values, expected.values)
    assert out["count"][0, 0] == 0  # The pixel with no observations
    assert (out[["red", "green", "blue"]].isel(y=0, x=0) == NODATA).all()


def test_returns_lazy_dask(ds):
    out = geomedian_mads(ds, work_chunks=(4, 5), nodata=NODATA)
    assert out.chunks  # Not computed until .compute()
    assert set(out.data_vars) == {*BANDS, "emad", "smad", "bcmad", "count"}


def test_spec_dimension(ds):
    out = _run(ds.rename({"time": "spec"}))
    xr.testing.assert_identical(out, _run(ds))


def test_missing_time_dimension_raises(ds):
    with pytest.raises(ValueError, match="'time' or 'spec'"):
        geomedian_mads(ds.rename({"time": "t"}))


def test_keyword_only(ds):
    with pytest.raises(TypeError):
        geomedian_mads(ds, 1.0)  # pyright: ignore[reportCallIssue]


def test_geomedian_with_mads_deprecated(ds):
    with pytest.warns(DeprecationWarning, match="geomedian_with_mads"):
        out = geomedian_with_mads(
            ds, work_chunks=(4, 5), nodata=NODATA, eps=1e-4
        ).compute()
    xr.testing.assert_identical(out, _run(ds))
