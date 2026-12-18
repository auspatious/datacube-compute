from functools import partial

import numpy as np
import pytest

from datacube_compute import geomedian_mads_numpy

NODATA = 11_111
run = partial(
    geomedian_mads_numpy,
    maxiters=1000,
    eps=1e-5,
    num_threads=1,
    nodata=NODATA,
    scale=1 / 10_000,
)


@pytest.fixture
def arr():
    xx = np.random.randint(0, 10_000, size=(100, 100, 10, 50), dtype=np.uint16)
    mask = np.random.random((100, 100, 10, 50)) < 0.01
    xx[mask] = NODATA
    return xx


def test_benchmark_uint16(benchmark, arr):
    benchmark(run, arr)


def test_benchmark_parallel_uint16(benchmark, arr):
    benchmark(run, arr, num_threads=4)


def test_accuracy(arr):
    arr_f32 = arr.astype(np.float32)
    arr_f32[arr == NODATA] = np.nan
    gm_1, mads_1 = run(arr)
    gm_2, mads_2 = run(arr_f32, nodata=None)

    assert (np.abs(gm_1 - gm_2) <= 0.5).all()
    assert (mads_1 == mads_2).all()


def test_novalid_measurements(arr):
    arr_bad = arr.copy()
    arr_bad[1, 2, :, :] = NODATA

    gm_1, mads_1 = run(arr)
    gm_2, mads_2 = run(arr_bad)

    assert (gm_1[:1, :2, :] == gm_2[:1, :2, :]).all()
    assert (gm_1[2:, 3:, :] == gm_2[2:, 3:, :]).all()
    assert (gm_1[1, :2, :] == gm_2[1, :2, :]).all()
    assert (gm_1[1, 3:, :] == gm_2[1, 3:, :]).all()
    assert (gm_1[1, :2, :] == gm_2[1, :2, :]).all()
    assert (gm_1[:1, 2, :] == gm_2[:1, 2, :]).all()
    assert (gm_1[2:, 2, :] == gm_2[2:, 2, :]).all()
    assert (gm_2[1, 2, :] == NODATA).all()

    assert (mads_1[:1, :2, :] == mads_2[:1, :2, :]).all()
    assert (mads_1[2:, 3:, :] == mads_2[2:, 3:, :]).all()
    assert (mads_1[1, :2, :] == mads_2[1, :2, :]).all()
    assert (mads_1[1, 3:, :] == mads_2[1, 3:, :]).all()
    assert (mads_1[1, :2, :] == mads_2[1, :2, :]).all()
    assert (mads_1[:1, 2, :] == mads_2[:1, 2, :]).all()
    assert (mads_1[2:, 2, :] == mads_2[2:, 2, :]).all()
    assert np.isnan(mads_2[1, 2, :]).all()


def test_offset(arr):
    arr_f32 = arr.astype(np.float32)
    arr_f32[arr == NODATA] = np.nan

    gm_1, mads_1 = run(arr, offset=np.float32(100.0))
    gm_2, mads_2 = run(arr_f32, nodata=None, offset=np.float32(100.0))

    assert (np.abs(gm_1 - gm_2) <= 0.5).all()
    assert (mads_1 == mads_2).all()


# See test_single_observation in test_geomedian.py for explanation
def test_single_observation(arr):
    obs = np.arange(100, 100 + arr.shape[2], dtype=arr.dtype)
    arr_single = arr.copy()
    arr_single[1, 2, :, :] = NODATA
    arr_single[1, 2, :, 7] = obs

    gm_1, mads_1 = run(arr)
    gm_2, mads_2 = run(arr_single)

    assert (gm_2[1, 2, :] == obs).all()
    assert np.isnan(mads_2[1, 2, :]).all()

    gm_2[1, 2, :] = gm_1[1, 2, :]
    mads_2[1, 2, :] = mads_1[1, 2, :]
    assert (gm_1 == gm_2).all()
    np.testing.assert_array_equal(mads_1, mads_2)
