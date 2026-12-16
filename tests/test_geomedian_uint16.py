import numpy as np
import pytest

from datacube_compute import geomedian_with_mads_numpy


@pytest.fixture
def arr(kwargs):
    xx = np.random.randint(0, 10_000, size=(100, 100, 10, 50), dtype=np.uint16)
    mask = np.random.random((100, 100, 10, 50)) < 0.01
    xx[mask] = kwargs["nodata"]
    return xx


@pytest.fixture
def kwargs():
    return {
        "maxiters": 1000,
        "eps": 1e-5,
        "num_threads": 1,
        "nodata": 11_111,
        "scale": 1 / 10_000,
    }


@pytest.fixture
def kwargs_parallel():
    return {
        "maxiters": 1000,
        "eps": 1e-5,
        "num_threads": 4,
        "nodata": 11_111,
        "scale": 1 / 10_000,
    }


def test_benchmark_uint16(benchmark, arr, kwargs):
    benchmark(geomedian_with_mads_numpy, arr, **kwargs)


def test_benchmark_parallel_uint16(benchmark, arr, kwargs_parallel):
    benchmark(geomedian_with_mads_numpy, arr, **kwargs_parallel)


def test_accuracy(arr, kwargs):
    arr_f32 = arr.astype(np.float32)
    arr_f32[arr == kwargs["nodata"]] = np.nan
    gm_1, mads_1 = geomedian_with_mads_numpy(arr, **kwargs)
    gm_2, mads_2 = geomedian_with_mads_numpy(arr_f32, **kwargs)

    assert (np.abs(gm_1 - gm_2) <= 0.5).all()
    assert (mads_1 == mads_2).all()


def test_novalid_measurements(arr, kwargs):
    arr_bad = arr.copy()
    arr_bad[1, 2, :, :] = kwargs["nodata"]

    gm_1, mads_1 = geomedian_with_mads_numpy(arr, **kwargs)
    gm_2, mads_2 = geomedian_with_mads_numpy(arr_bad, **kwargs)

    assert (gm_1[:1, :2, :] == gm_2[:1, :2, :]).all()
    assert (gm_1[2:, 3:, :] == gm_2[2:, 3:, :]).all()
    assert (gm_1[1, :2, :] == gm_2[1, :2, :]).all()
    assert (gm_1[1, 3:, :] == gm_2[1, 3:, :]).all()
    assert (gm_1[1, :2, :] == gm_2[1, :2, :]).all()
    assert (gm_1[:1, 2, :] == gm_2[:1, 2, :]).all()
    assert (gm_1[2:, 2, :] == gm_2[2:, 2, :]).all()
    assert (gm_2[1, 2, :] == kwargs["nodata"]).all()

    assert (mads_1[:1, :2, :] == mads_2[:1, :2, :]).all()
    assert (mads_1[2:, 3:, :] == mads_2[2:, 3:, :]).all()
    assert (mads_1[1, :2, :] == mads_2[1, :2, :]).all()
    assert (mads_1[1, 3:, :] == mads_2[1, 3:, :]).all()
    assert (mads_1[1, :2, :] == mads_2[1, :2, :]).all()
    assert (mads_1[:1, 2, :] == mads_2[:1, 2, :]).all()
    assert (mads_1[2:, 2, :] == mads_2[2:, 2, :]).all()
    assert np.isnan(mads_2[1, 2, :]).all()


def test_offset(arr, kwargs):
    arr_f32 = arr.astype(np.float32)
    arr_f32[arr == kwargs["nodata"]] = np.nan

    args_1 = kwargs.copy()
    args_1["offset"] = np.float32(100.0)

    gm_1, mads_1 = geomedian_with_mads_numpy(arr, **args_1)
    gm_2, mads_2 = geomedian_with_mads_numpy(arr_f32, **args_1)

    assert (np.abs(gm_1 - gm_2) <= 0.5).all()
    assert (mads_1 == mads_2).all()


# See test_single_observation in test_geomedian.py for explanation
def test_single_observation(arr, kwargs):
    obs = np.arange(100, 100 + arr.shape[2], dtype=arr.dtype)
    arr_single = arr.copy()
    arr_single[1, 2, :, :] = kwargs["nodata"]
    arr_single[1, 2, :, 7] = obs

    gm_1, mads_1 = geomedian_with_mads_numpy(arr, **kwargs)
    gm_2, mads_2 = geomedian_with_mads_numpy(arr_single, **kwargs)

    assert (gm_2[1, 2, :] == obs).all()
    assert np.isnan(mads_2[1, 2, :]).all()

    gm_2[1, 2, :] = gm_1[1, 2, :]
    mads_2[1, 2, :] = mads_1[1, 2, :]
    assert (gm_1 == gm_2).all()
    np.testing.assert_array_equal(mads_1, mads_2)
