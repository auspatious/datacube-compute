import numpy as np
import pytest
import xarray as xr

from datacube_compute import geomedian_with_mads


def make_ds(dtype):
    data = np.random.random((3, 4, 4)).astype(dtype)
    coords = {"time": range(3), "y": range(4), "x": range(4)}
    return xr.Dataset(
        {b: (("time", "y", "x"), data.copy()) for b in ("red", "green")}, coords=coords
    )


def test_float32():
    out = geomedian_with_mads(make_ds(np.float32)).compute()
    assert out["red"].dtype == np.float32
    assert (out["count"] == 3).all()


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_unsupported_dtype_raises(dtype):
    with pytest.raises(TypeError):
        geomedian_with_mads(make_ds(dtype))


def test_mixed_dtypes_raise():
    ds = make_ds(np.float32)
    ds["green"] = ds["green"].astype(np.int16)
    with pytest.raises(TypeError):
        geomedian_with_mads(ds)


@pytest.mark.parametrize(
    "dtype, nodata", [(np.float32, np.nan), (np.int16, -9999), (np.uint16, 0)]
)
def test_default_nodata(dtype, nodata):
    ds = (make_ds(np.float32) * 100).astype(dtype)
    ds["red"][:, 0, 0] = nodata
    ds["green"][:, 0, 0] = nodata
    out = geomedian_with_mads(ds).compute()
    np.testing.assert_array_equal(out["red"][0, 0], nodata)
    np.testing.assert_equal(out["red"].attrs["nodata"], nodata)


def test_count_no_observations_vs_no_good_observations():
    ds = make_ds(np.float32)
    ds["red"][:, 0, 0] = np.nan  # no observations at all
    ds["green"][:, 0, 0] = np.nan
    ds["red"][:, 0, 1] = np.nan  # observed, but no time step has all bands
    out = geomedian_with_mads(ds).compute()
    assert out["count"][0, 0] == 9999 == out["count"].attrs["nodata"]
    assert out["count"][0, 1] == 0
    assert out["count"][1, 1] == 3
