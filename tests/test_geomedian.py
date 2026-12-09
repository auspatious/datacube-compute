import numpy as np
import pytest
from datacube_compute import geomedian

try:
    import geomad
except ImportError:  # reference implementation, only needed for comparisons
    geomad = None

needs_geomad = pytest.mark.skipif(geomad is None, reason="geomad not installed")


@pytest.fixture
def arr():
    xx = np.random.random((100, 100, 10, 50)).astype(np.float32)
    mask = np.random.random((100, 100, 10, 50)) < 0.01
    xx[mask] = np.nan
    return xx


@pytest.fixture
def kwargs():
    return {"maxiters": 1000, "eps": 1e-5, "num_threads": 1}


@pytest.fixture
def kwargs_parallel():
    return {"maxiters": 1000, "eps": 1e-5, "num_threads": 4}


def test_benchmark(benchmark, arr, kwargs):
    benchmark(geomedian, arr, **kwargs)


@needs_geomad
def test_benchmark_geomad(benchmark, arr, kwargs):
    def func():
        gm = geomad.nangeomedian_pcm(arr, nocheck=True, **kwargs)
        smad = geomad.smad_pcm(arr, gm, **kwargs)
        bcmad = geomad.bcmad_pcm(arr, gm, **kwargs)
        emad = geomad.emad_pcm(arr, gm, **kwargs)
        return gm, smad, bcmad, emad
    benchmark(func)


def test_benchmark_parallel(benchmark, arr, kwargs_parallel):
    benchmark(geomedian, arr, **kwargs_parallel)


@needs_geomad
def test_benchmark_geomad_parallel(benchmark, arr, kwargs_parallel):
    def func():
        gm = geomad.nangeomedian_pcm(arr, nocheck=True, **kwargs_parallel)
        smad = geomad.smad_pcm(arr, gm, **kwargs_parallel)
        bcmad = geomad.bcmad_pcm(arr, gm, **kwargs_parallel)
        emad = geomad.emad_pcm(arr, gm, **kwargs_parallel)
        return gm, smad, bcmad, emad
    benchmark(func)


@needs_geomad
def test_accuracy(arr, kwargs):
    gm_rust, mads_rust = geomedian(arr, **kwargs)
    gm_geomad = geomad.nangeomedian_pcm(arr, nocheck=True, **kwargs)
    smad = geomad.smad_pcm(arr, gm_geomad, **kwargs)
    bcmad = geomad.bcmad_pcm(arr, gm_geomad, **kwargs)
    emad = geomad.emad_pcm(arr, gm_geomad, **kwargs)
    mads_geomad = np.stack([emad, smad, bcmad], axis=-1)
    tolerance_geomedian = 1e-5 # 0.001%
    np.testing.assert_allclose(gm_rust, gm_geomad, rtol=tolerance_geomedian, atol=tolerance_geomedian)
    tolerance_mads = 1e-4 # 0.01%
    np.testing.assert_allclose(mads_rust, mads_geomad, rtol=tolerance_mads, atol=tolerance_mads)


def test_novalid_measurements(arr, kwargs):
    arr_bad = arr.copy()
    arr_bad[1, 2, :, :] = np.nan

    gm_1, mads_1 = geomedian(arr, **kwargs)
    gm_2, mads_2 = geomedian(arr_bad, **kwargs)

    for arr_1, arr_2 in [(gm_1, gm_2), (mads_1, mads_2)]:
        assert (arr_1[:1, :2, :] == arr_2[:1, :2, :]).all()
        assert (arr_1[2:, 3:, :] == arr_2[2:, 3:, :]).all()
        assert (arr_1[1, :2, :] == arr_2[1, :2, :]).all()
        assert (arr_1[1, 3:, :] == arr_2[1, 3:, :]).all()
        assert (arr_1[1, :2, :] == arr_2[1, :2, :]).all()
        assert (arr_1[:1, 2, :] == arr_2[:1, 2, :]).all()
        assert (arr_1[2:, 2, :] == arr_2[2:, 2, :]).all()
        assert np.isnan(arr_2[1, 2, :]).all()


def test_transform(arr, kwargs):
    args_1 = kwargs.copy()

    args_1["scale"] = np.float32(11.0)
    args_1["offset"] = np.float32(3.0)

    arr_1 = args_1["scale"] * arr + args_1["offset"]

    # passing the transform params should have the same result
    gm_1, _ = geomedian(arr, **args_1)
    gm_2, _ = geomedian(arr_1, **kwargs)

    inv_scale = np.float32(1.0) / args_1["scale"]
    gm_2 = inv_scale * (gm_2 - args_1["offset"])

    assert (gm_1 == gm_2).all()


def test_unknown_kwarg_raises(arr):
    with pytest.raises(TypeError):
        geomedian(arr[:1, :1], max_iters=1)


def test_float_nodata(arr, kwargs):
    arr_nodata = np.where(np.isnan(arr), np.float32(-999), arr)
    arr_nodata[1, 2] = -999

    gm_1, mads_1 = geomedian(arr, **kwargs)
    gm_2, mads_2 = geomedian(arr_nodata, nodata=-999, **kwargs)

    assert (gm_2[1, 2] == -999).all()
    assert np.isnan(mads_2[1, 2]).all()
    gm_1[1, 2] = gm_2[1, 2]
    mads_1[1, 2] = mads_2[1, 2]
    np.testing.assert_array_equal(gm_1, gm_2)
    np.testing.assert_array_equal(mads_1, mads_2)
