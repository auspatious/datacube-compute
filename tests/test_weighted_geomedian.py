import numpy as np
import pytest
import xarray as xr

from datacube_compute import geomedian, geomedian_with_mads


def _make_array(dtype, shape=(8, 7, 4, 15), nodata=None):
    if dtype == np.float32:
        arr = np.random.uniform(0.05, 1.0, size=shape).astype(np.float32)
        mask = np.random.random(shape) < 0.05
        arr[mask] = np.nan
        return arr, np.nan
    elif dtype == np.int16:
        nodata = -999 if nodata is None else nodata
        arr = np.random.randint(100, 5000, size=shape, dtype=np.int16)
        mask = np.random.random(shape) < 0.05
        arr[mask] = nodata
        return arr, nodata
    elif dtype == np.uint16:
        nodata = 0 if nodata is None else nodata
        arr = np.random.randint(100, 5000, size=shape, dtype=np.uint16)
        mask = np.random.random(shape) < 0.05
        arr[mask] = nodata
        return arr, nodata
    raise ValueError(f"Unsupported dtype: {dtype}")


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16])
@pytest.mark.parametrize("weight_val", [1.0, 5.0])
def test_uniform_weights_matches_unweighted(dtype, weight_val):
    arr, nodata = _make_array(dtype, shape=(10, 10, 4, 20))
    scale = 1.0 if dtype == np.float32 else 1.0 / 10_000.0
    kwargs = {"maxiters": 1000, "eps": 1e-6, "num_threads": 1, "scale": scale}
    if dtype != np.float32:
        kwargs["nodata"] = nodata

    gm_unw, mads_unw = geomedian(arr, **kwargs)
    weights = np.full((arr.shape[0], arr.shape[1], arr.shape[3]), weight_val, dtype=np.float32)
    gm_w, mads_w = geomedian(arr, weights=weights, **kwargs)

    if dtype == np.float32:
        np.testing.assert_allclose(gm_w, gm_unw, rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        assert np.all(np.abs(gm_w.astype(np.int32) - gm_unw.astype(np.int32)) <= 1)

    np.testing.assert_allclose(mads_w, mads_unw, rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16])
def test_integer_weight_replication_equivalence(dtype):
    """Integer weights w_t must match unweighted geomedian on data with each timestep repeated w_t times."""
    arr, nodata = _make_array(dtype, shape=(5, 6, 3, 8))
    scale = 1.0 if dtype == np.float32 else 1.0 / 10_000.0
    kwargs = {"maxiters": 1000, "eps": 1e-6, "num_threads": 1, "scale": scale}
    if dtype != np.float32:
        kwargs["nodata"] = nodata

    int_weights = np.random.randint(0, 5, size=(arr.shape[0], arr.shape[1], arr.shape[3]))
    # Ensure at least some pixels have >1 non-zero weight and test both 0-weight and positive-weight pixels
    int_weights[0, 0, :] = [2, 0, 3, 1, 0, 4, 1, 2]

    gm_w, mads_w = geomedian(arr, weights=int_weights.astype(np.float32), **kwargs)

    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            rep_slices = []
            for t in range(arr.shape[3]):
                w = int_weights[y, x, t]
                if w > 0:
                    rep_slices.extend([arr[y : y + 1, x : x + 1, :, t : t + 1]] * w)
            if not rep_slices:
                if dtype == np.float32:
                    assert np.isnan(gm_w[y, x, :]).all()
                else:
                    assert (gm_w[y, x, :] == nodata).all()
                assert np.isnan(mads_w[y, x, :]).all()
                continue

            expanded = np.concatenate(rep_slices, axis=3)
            gm_ref, mads_ref = geomedian(expanded, **kwargs)
            if dtype == np.float32:
                np.testing.assert_allclose(
                    gm_w[y, x, :], gm_ref[0, 0, :], rtol=1e-4, atol=1e-4, equal_nan=True
                )
                np.testing.assert_allclose(
                    mads_w[y, x, :], mads_ref[0, 0, :], rtol=1e-3, atol=1e-3, equal_nan=True
                )
            else:
                assert np.all(
                    np.abs(gm_w[y, x, :].astype(np.int32) - gm_ref[0, 0, :].astype(np.int32)) <= 1
                )
                # Unweighted reference iterates in f32 with scaled eps=1e-6 (~1e-2 unscaled)
                # and lacks Vardi-Zhang handling when approaching a repeated point.
                np.testing.assert_allclose(
                    mads_w[y, x, :], mads_ref[0, 0, :], rtol=1e-3, atol=2e-2, equal_nan=True
                )


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16])
def test_dominant_weight_returns_exact_observation(dtype):
    """When a single observation has > 50% of total weight, it is returned identically."""
    arr = np.zeros((2, 2, 3, 5), dtype=dtype)
    if dtype == np.float32:
        clear_obs = np.array([0.12, 0.34, 0.56], dtype=np.float32)
        cloud_obs = np.array([0.95, 0.96, 0.97], dtype=np.float32)
        scale = 1.0
        nodata = np.nan
    else:
        clear_obs = np.array([1200, 3400, 5600], dtype=dtype)
        cloud_obs = np.array([9500, 9600, 9700], dtype=dtype)
        scale = 1.0 / 10_000.0
        nodata = -999 if dtype == np.int16 else 0

    arr[:, :, :, :] = cloud_obs[None, None, :, None]
    arr[:, :, :, 2] = clear_obs[None, None, :]

    # t=2 has weight 0.6 > 0.5 * (0.1 + 0.1 + 0.6 + 0.1 + 0.1) = 0.5
    weights = np.full((2, 2, 5), 0.1, dtype=np.float32)
    weights[:, :, 2] = 0.6

    kwargs = {"scale": scale}
    if dtype != np.float32:
        kwargs["nodata"] = nodata

    gm, _ = geomedian(arr, weights=weights, **kwargs)
    for y in range(2):
        for x in range(2):
            np.testing.assert_allclose(gm[y, x, :], clear_obs, rtol=1e-6, atol=1e-6)


def test_equal_weight_two_observations_midpoint():
    """Two equal-weight observations must return their midpoint (strict > in dominant check)."""
    arr = np.zeros((1, 1, 2, 2), dtype=np.float32)
    arr[0, 0, :, 0] = [1.0, 2.0]
    arr[0, 0, :, 1] = [5.0, 6.0]
    weights = np.array([[[1.0, 1.0]]], dtype=np.float32)

    gm, mads = geomedian(arr, weights=weights, eps=1e-7)
    np.testing.assert_allclose(gm[0, 0, :], [3.0, 4.0], rtol=1e-6, atol=1e-6)
    assert np.isfinite(mads[0, 0, :]).all()


def test_collinear_coinciding_point_convergence():
    """Three collinear points where the middle point is the exact weighted geomedian (no >50% weight)."""
    arr = np.zeros((1, 1, 2, 3), dtype=np.float32)
    arr[0, 0, :, 0] = [0.0, 0.0]
    arr[0, 0, :, 1] = [1.0, 0.0]
    arr[0, 0, :, 2] = [10.0, 0.0]
    # Total weight = 2.7; max weight 1.2 < 1.35.
    # Directional derivative at [1, 0]: left weight 1.0, self 0.5, right 1.2 => |1.2 - 1.0| = 0.2 <= 0.5.
    weights = np.array([[[1.0, 0.5, 1.2]]], dtype=np.float32)

    gm, _ = geomedian(arr, weights=weights, maxiters=1000, eps=1e-7)
    np.testing.assert_allclose(gm[0, 0, :], [1.0, 0.0], rtol=1e-5, atol=1e-5)


def test_cloud_outlier_suppression():
    """2 clear high-weight scenes + 3 bright low-weight clouds recover clear surface and low MADs."""
    arr = np.zeros((1, 1, 3, 5), dtype=np.float32)
    arr[0, 0, :, 0] = [0.10, 0.20, 0.15]
    arr[0, 0, :, 1] = [0.12, 0.22, 0.17]
    arr[0, 0, :, 2] = [0.90, 0.92, 0.94]
    arr[0, 0, :, 3] = [0.95, 0.93, 0.96]
    arr[0, 0, :, 4] = [0.92, 0.95, 0.91]

    # Neither clear observation alone is > 50% of total weight (1.0 < 0.5 * 2.15 = 1.075)
    weights = np.array([[[1.0, 1.0, 0.05, 0.05, 0.05]]], dtype=np.float32)

    gm_unw, mads_unw = geomedian(arr, eps=1e-6)
    gm_w, mads_w = geomedian(arr, weights=weights, eps=1e-6)

    # Unweighted is pulled to the 3 cloud observations
    assert gm_unw[0, 0, 0] > 0.8
    # Weighted recovers the clear observations and yields low emad
    assert np.all((gm_w[0, 0, :] >= 0.09) & (gm_w[0, 0, :] <= 0.23))
    assert mads_w[0, 0, 0] < 0.04
    assert mads_w[0, 0, 0] < mads_unw[0, 0, 0]


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16])
def test_zero_and_nan_weights_and_edge_cases(dtype):
    arr, nodata = _make_array(dtype, shape=(4, 4, 3, 6))
    scale = 1.0 if dtype == np.float32 else 1.0 / 10_000.0
    kwargs = {"scale": scale}
    if dtype != np.float32:
        kwargs["nodata"] = nodata

    # Zero & NaN weights should behave identically to masking those timesteps to nodata
    weights = np.ones((4, 4, 6), dtype=np.float32)
    weights[0, 0, [1, 3]] = 0.0
    weights[0, 1, [2, 4]] = np.nan

    arr_masked = arr.copy()
    arr_masked[0, 0, :, [1, 3]] = nodata
    arr_masked[0, 1, :, [2, 4]] = nodata

    gm_w, mads_w = geomedian(arr, weights=weights, **kwargs)
    gm_ref, mads_ref = geomedian(arr_masked, **kwargs)
    np.testing.assert_allclose(
        gm_w[0, 0, :], gm_ref[0, 0, :], rtol=1e-5, atol=1e-5, equal_nan=True
    )
    np.testing.assert_allclose(
        gm_w[0, 1, :], gm_ref[0, 1, :], rtol=1e-5, atol=1e-5, equal_nan=True
    )
    np.testing.assert_allclose(mads_w[0, 0, :], mads_ref[0, 0, :], rtol=1e-4, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(mads_w[0, 1, :], mads_ref[0, 1, :], rtol=1e-4, atol=1e-4, equal_nan=True)

    # All zero / all NaN weights -> nodata + NaN MADs
    weights_none = weights.copy()
    weights_none[1, 0, :] = 0.0
    weights_none[1, 1, :] = np.nan
    weights_none[1, 1, 0] = 0.0
    gm_none, mads_none = geomedian(arr, weights=weights_none, **kwargs)
    if dtype == np.float32:
        assert np.isnan(gm_none[1, 0, :]).all()
        assert np.isnan(gm_none[1, 1, :]).all()
    else:
        assert (gm_none[1, 0, :] == nodata).all()
        assert (gm_none[1, 1, :] == nodata).all()
    assert np.isnan(mads_none[1, 0, :]).all()
    assert np.isnan(mads_none[1, 1, :]).all()

    # Single positive-weight observation -> exact observation + NaN MADs
    single_obs = np.array([0.2, 0.4, 0.6], dtype=np.float32) if dtype == np.float32 else np.array([200, 400, 600], dtype=dtype)
    arr_single = arr.copy()
    arr_single[2, 2, :, 4] = single_obs
    weights_single = np.zeros((4, 4, 6), dtype=np.float32)
    weights_single[2, 2, 4] = 0.75
    gm_single, mads_single = geomedian(arr_single, weights=weights_single, **kwargs)
    np.testing.assert_allclose(gm_single[2, 2, :], single_obs, rtol=1e-6, atol=1e-6)
    assert np.isnan(mads_single[2, 2, :]).all()


def test_1d_weights_matches_3d_broadcast():
    arr, _ = _make_array(np.float32, shape=(6, 5, 4, 10))
    w_1d = np.linspace(0.1, 1.0, 10, dtype=np.float32)
    w_1d[3] = 0.0
    w_3d = np.broadcast_to(w_1d[None, None, :], (6, 5, 10)).copy()

    gm_1d, mads_1d = geomedian(arr, weights=w_1d)
    gm_3d, mads_3d = geomedian(arr, weights=w_3d)

    np.testing.assert_array_equal(gm_1d, gm_3d)
    np.testing.assert_array_equal(mads_1d, mads_3d)


def test_scale_and_offset_invariance_with_weights():
    arr, _ = _make_array(np.float32, shape=(6, 6, 3, 12))
    weights = np.random.uniform(0.05, 1.0, size=(6, 6, 12)).astype(np.float32)

    scale = np.float32(11.0)
    offset = np.float32(3.0)
    arr_scaled = scale * arr + offset

    gm_1, mads_1 = geomedian(arr, weights=weights, scale=scale, offset=offset, eps=1e-6)
    gm_2, mads_2 = geomedian(arr_scaled, weights=weights, eps=1e-6)
    gm_2 = (np.float32(1.0) / scale) * (gm_2 - offset)

    np.testing.assert_allclose(gm_1, gm_2, rtol=1e-5, atol=1e-5, equal_nan=True)
    # emad is in output space so mads_2's emad is scaled by `scale`
    np.testing.assert_allclose(
        mads_1[:, :, 0] * scale, mads_2[:, :, 0], rtol=1e-4, atol=1e-4, equal_nan=True
    )


def test_parallel_matches_single_thread():
    arr, _ = _make_array(np.float32, shape=(20, 20, 4, 12))
    weights = np.random.uniform(0.0, 1.0, size=(20, 20, 12)).astype(np.float32)

    gm_1, mads_1 = geomedian(arr, weights=weights, num_threads=1)
    gm_4, mads_4 = geomedian(arr, weights=weights, num_threads=4)

    np.testing.assert_array_equal(gm_1, gm_4)
    np.testing.assert_array_equal(mads_1, mads_4)


def test_weight_validation_errors():
    arr, _ = _make_array(np.float32, shape=(3, 4, 2, 5))

    with pytest.raises(ValueError, match="non-negative"):
        geomedian(arr, weights=np.full((3, 4, 5), -0.1, dtype=np.float32))

    w_inf = np.ones((3, 4, 5), dtype=np.float32)
    w_inf[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        geomedian(arr, weights=w_inf)

    with pytest.raises(ValueError, match="shape"):
        geomedian(arr, weights=np.ones((3, 5, 5), dtype=np.float32))

    with pytest.raises(ValueError, match="shape"):
        geomedian(arr, weights=np.ones((4,), dtype=np.float32))

    with pytest.raises(ValueError, match="dimensions"):
        geomedian(arr, weights=np.ones((3, 4), dtype=np.float32))


def test_geomedian_with_mads_xarray_weights():
    ny, nx, nt = 6, 5, 8
    coords = {"y": np.arange(ny), "x": np.arange(nx), "time": np.arange(nt)}

    red = np.random.randint(100, 3000, size=(nt, ny, nx), dtype=np.uint16)
    green = np.random.randint(100, 3000, size=(nt, ny, nx), dtype=np.uint16)
    # Put bright outliers on t=0,1 and clear values on t=2..7
    red[:2, 0, 0] = 9000
    green[:2, 0, 0] = 9000

    w_vals = np.random.uniform(0.2, 1.0, size=(nt, ny, nx)).astype(np.float32)
    w_vals[0, 0, 0] = 0.0
    w_vals[1, 0, 0] = np.nan

    ds = xr.Dataset(
        {
            "red": (("time", "y", "x"), red, {"nodata": 0}),
            "green": (("time", "y", "x"), green, {"nodata": 0}),
        },
        coords=coords,
    )
    w_da = xr.DataArray(w_vals, dims=("time", "y", "x"), coords=coords)

    # 1) External DataArray weights with transposed dims (time, y, x) and chunking
    res_da = geomedian_with_mads(
        ds, scale=1.0 / 10_000.0, work_chunks=(3, 3), weights=w_da
    ).compute()

    assert set(res_da.data_vars) == {"red", "green", "emad", "smad", "bcmad", "count"}
    assert res_da["red"].dtype == np.uint16
    # Pixel (0, 0) had 2 observations zero/NaN weighted -> count must be 6
    assert int(res_da["count"].isel(y=0, x=0)) == 6
    assert int(res_da["count"].isel(y=1, x=1)) == 8

    # 2) Weight band embedded in Dataset and passed by name
    ds_with_w = ds.assign(clear_weight=w_da)
    res_str = geomedian_with_mads(
        ds_with_w, scale=1.0 / 10_000.0, work_chunks=(3, 3), weights="clear_weight"
    ).compute()
    assert "clear_weight" not in res_str.data_vars
    xr.testing.assert_identical(res_da, res_str)

    # 3) 1D (time,) DataArray weights
    w_1d = xr.DataArray(
        np.array([0.0, 1.0, 1.0, 0.5, 1.0, 0.2, 1.0, 1.0], dtype=np.float32),
        dims=("time",),
        coords={"time": coords["time"]},
    )
    res_1d = geomedian_with_mads(
        ds, scale=1.0 / 10_000.0, work_chunks=(3, 3), weights=w_1d
    ).compute()
    assert int(res_1d["count"].isel(y=2, x=2)) == 7

    # 4) float32 Dataset with embedded weight variable and NaNs
    red_f = red.astype(np.float32) / 10_000.0
    green_f = green.astype(np.float32) / 10_000.0
    red_f[2, 1, 1] = np.nan
    ds_f = xr.Dataset(
        {
            "red": (("time", "y", "x"), red_f, {"nodata": np.nan}),
            "green": (("time", "y", "x"), green_f, {"nodata": np.nan}),
            "clear_weight": w_da,
        },
        coords=coords,
    )
    res_f = geomedian_with_mads(ds_f, work_chunks=(3, 3), weights="clear_weight").compute()
    assert res_f["red"].dtype == np.float32
    assert "clear_weight" not in res_f.data_vars
    assert int(res_f["count"].isel(y=0, x=0)) == 6
    assert int(res_f["count"].isel(y=1, x=1)) == 7

