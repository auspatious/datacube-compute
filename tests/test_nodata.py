import warnings

import numpy as np
import pytest
import xarray as xr

from datacube_compute import geomedian, geomedian_block_processor, geomedian_with_mads


def _ds(dtype, ds_attrs=None, band_attrs=({}, {})):
    data = np.ones((3, 4, 4), dtype=dtype)
    ds = xr.Dataset(
        {
            f"b{i}": (("time", "y", "x"), data, attrs)
            for i, attrs in enumerate(band_attrs)
        },
        coords={"y": range(4), "x": range(4)},
    )
    ds.attrs = ds_attrs or {}
    return ds


# --- Defaults & attrs ---


@pytest.mark.parametrize(
    ("dtype", "expected"), [(np.int16, -999), (np.uint16, 0), (np.float32, np.nan)]
)
def test_default_nodata_per_dtype(dtype, expected):
    nodata = geomedian_block_processor(_ds(dtype))["b0"].attrs["nodata"]
    np.testing.assert_equal(nodata, expected)


@pytest.mark.parametrize(("dtype", "nodata"), [(np.int16, -999), (np.uint16, 0)])
def test_numpy_default_nodata(dtype, nodata):
    arr = np.ones((2, 2, 2, 3), dtype=dtype)
    arr[0, 0] = nodata  # One pixel with no valid observations
    gm, _ = geomedian(arr)
    assert (gm[0, 0] == nodata).all()
    assert (gm[1, 1] == 1).all()


@pytest.mark.parametrize(
    "ds",
    [
        _ds(np.int16, ds_attrs={"nodata": -1}),
        _ds(np.int16, band_attrs=({"nodata": -1}, {"nodata": -1})),
    ],
    ids=["dataset_attrs", "band_attrs"],
)
def test_nodata_from_attrs(ds):
    assert geomedian_block_processor(ds)["b0"].attrs["nodata"] == -1


# --- Explicit overrides & warnings ---


def test_warns_on_mismatched_nodata():
    ds = _ds(np.int16, ds_attrs={"nodata": -1})
    with pytest.warns(UserWarning, match="differs"):
        result = geomedian_block_processor(ds, nodata=5)
    assert result["b0"].attrs["nodata"] == 5
    assert result.attrs["nodata"] == 5
    assert ds.attrs["nodata"] == -1


@pytest.mark.parametrize(
    ("ds", "nodata"),
    [
        (_ds(np.int16, ds_attrs={"nodata": -1}), -1),
        (_ds(np.float32, ds_attrs={"nodata": np.nan}), np.nan),
    ],
    ids=["int", "nan"],
)
def test_no_warning_on_matching_nodata(ds, nodata):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        geomedian_block_processor(ds, nodata=nodata)


@pytest.mark.parametrize(
    "band_attrs",
    [({"nodata": -1}, {"nodata": 0}), ({"nodata": 0}, {})],
    ids=["conflicting", "partial"],
)
def test_disagreeing_band_nodata_raises(band_attrs):
    ds = _ds(np.int16, band_attrs=band_attrs)
    with pytest.raises(ValueError, match="more than 1 nodata"):
        geomedian_block_processor(ds)


def test_unsupported_dtype_raises():
    with pytest.raises(TypeError, match="found float64"):
        geomedian_block_processor(_ds(np.float64))


def test_explicit_nodata_with_disagreeing_band_attrs():
    ds = _ds(np.int16, band_attrs=({"nodata": -1}, {"nodata": 0}))
    with pytest.warns(UserWarning, match="differs"):
        result = geomedian_block_processor(ds, nodata=0)
    assert result["b0"].attrs["nodata"] == 0


def test_explicit_nodata_with_partial_band_attrs():
    ds = _ds(np.int16, band_attrs=({"nodata": 0}, {}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = geomedian_block_processor(ds, nodata=0)
    assert result["b0"].attrs["nodata"] == 0


# --- String & float32 edge cases ---


@pytest.mark.parametrize(
    ("dtype", "attr_val", "nodata", "expected"),
    [
        (np.float32, "nan", np.nan, np.nan),
        (np.int16, "-1", -1, -1),
    ],
    ids=["nan-str", "int-str"],
)
def test_string_nodata_attr_matching(dtype, attr_val, nodata, expected):
    ds = _ds(dtype, ds_attrs={"nodata": attr_val})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = geomedian_block_processor(ds, nodata=nodata)
    np.testing.assert_equal(result["b0"].attrs["nodata"], expected)


def test_string_nodata_attr_bogus_warns():
    ds = _ds(np.int16, ds_attrs={"nodata": "bogus"})
    with pytest.warns(UserWarning, match="differs"):
        result = geomedian_block_processor(ds, nodata=-1)
    assert result["b0"].attrs["nodata"] == -1


def test_mixed_nan_string_and_float_band_attrs():
    ds = _ds(np.float32, band_attrs=({"nodata": "nan"}, {"nodata": np.nan}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = geomedian_block_processor(ds)
    assert np.isnan(result["b0"].attrs["nodata"])


def test_float32_ignores_non_nan_nodata_param():
    ds = _ds(np.float32, ds_attrs={"nodata": np.nan})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = geomedian_block_processor(ds, nodata=-999)
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "float32" in msg
    assert "using the input parameter" not in msg
    assert np.isnan(result["b0"].attrs["nodata"])


def test_float32_ignores_non_nan_nodata_attr():
    ds = _ds(np.float32, ds_attrs={"nodata": -999})
    with pytest.warns(UserWarning, match="float32"):
        result = geomedian_block_processor(ds)
    assert np.isnan(result["b0"].attrs["nodata"])


# --- Deprecation & Dask ---


def test_is_float_deprecated_block_processor():
    ds = _ds(np.int16)
    with pytest.warns(DeprecationWarning, match="is_float"):
        result = geomedian_block_processor(ds, is_float=True)
    assert result["b0"].attrs["nodata"] == -999


def test_is_float_deprecated_geomedian_with_mads():
    ds = _ds(np.int16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = geomedian_with_mads(ds, work_chunks=(2, 2), is_float=True).compute()
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    assert "is_float" in str(dep_warnings[0].message)
    assert result["b0"].attrs["nodata"] == -999


def test_geomedian_with_mads_positional_nodata_after_is_float():
    ds = _ds(np.int16)
    with pytest.warns(DeprecationWarning, match="is_float"):
        result = geomedian_with_mads(
            ds, 1.0, 0.0, None, 1000, 1, (2, 2), False, -1
        ).compute()
    assert result["b0"].attrs["nodata"] == -1


def test_geomedian_with_mads_no_warning_by_default():
    ds = _ds(np.int16)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = geomedian_with_mads(ds, work_chunks=(2, 2)).compute()
    assert result["b0"].attrs["nodata"] == -999


def test_geomedian_with_mads_warns_once_on_mismatch():
    ds = _ds(np.int16, ds_attrs={"nodata": -1})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = geomedian_with_mads(ds, work_chunks=(2, 2), nodata=5).compute()
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 1
    assert "differs" in str(user_warnings[0].message)
    assert result["b0"].attrs["nodata"] == 5


@pytest.mark.parametrize(("dtype", "nodata"), [(np.int16, -999), (np.uint16, 0)])
def test_numpy_nodata_none_uses_default(dtype, nodata):
    arr = np.ones((2, 2, 2, 3), dtype=dtype)
    arr[0, 0] = nodata
    gm, _ = geomedian(arr, nodata=None)
    assert (gm[0, 0] == nodata).all()
    assert (gm[1, 1] == 1).all()


def test_numpy_float32_warns_on_non_nan_nodata():
    arr = np.ones((2, 2, 2, 3), dtype=np.float32)
    with pytest.warns(UserWarning, match="float32"):
        geomedian(arr, nodata=-999)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        geomedian(arr, nodata=np.nan)
        geomedian(arr, nodata=None)


def test_numpy_int16_accepts_float_nodata():
    arr = np.ones((2, 2, 2, 3), dtype=np.int16)
    arr[0, 0] = -999
    gm, _ = geomedian(arr, nodata=-999.0)
    assert (gm[0, 0] == -999).all()
    assert (gm[1, 1] == 1).all()
