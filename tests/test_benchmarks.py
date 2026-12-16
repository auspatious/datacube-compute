from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from datacube_compute import geomedian_with_mads_numpy
from datacube_compute._geomedian import _geomedian_chunk_processor

FIJI_ZARR_PATH = Path(__file__).parent / "data" / "fiji_s2_128x128.zarr"


@pytest.fixture(scope="module")
def large_f32():
    """Large spatial chunk (512, 512, 10, 50) float32 (~524 MB) exceeding CPU caches."""
    rng = np.random.default_rng(0)
    arr = rng.random((512, 512, 10, 50), dtype=np.float32)
    mask = rng.random((512, 512, 10, 50), dtype=np.float32) < 0.01
    arr[mask] = np.nan
    return arr


@pytest.fixture(scope="module")
def large_u16():
    """Large spatial chunk (512, 512, 10, 50) uint16 (~262 MB) exceeding CPU caches."""
    rng = np.random.default_rng(1)
    arr = rng.integers(1, 10_000, size=(512, 512, 10, 50), dtype=np.uint16)
    mask = rng.random((512, 512, 10, 50), dtype=np.float32) < 0.01
    arr[mask] = 0
    return arr


@pytest.fixture(scope="module")
def realistic_f32():
    """Sparse EO-like float32 stack (100, 100, 10, 150), ~40% nodata, ~10% clouds."""
    rng = np.random.default_rng(2)
    shape = (100, 100, 10, 150)
    base = rng.uniform(0.05, 0.35, size=(100, 100, 10, 1)).astype(np.float32)
    noise = rng.uniform(-0.03, 0.03, size=shape).astype(np.float32)
    arr = np.clip(base + noise, 0.01, 1.0)

    cloud_mask = rng.random((100, 100, 150)) < 0.10
    clouds = rng.uniform(0.80, 0.99, size=shape).astype(np.float32)
    arr = np.where(cloud_mask[:, :, None, :], clouds, arr)

    nodata_mask = rng.random((100, 100, 150)) < 0.40
    arr[np.broadcast_to(nodata_mask[:, :, None, :], shape)] = np.nan
    return arr


@pytest.fixture(scope="module")
def realistic_u16():
    """Sparse EO-like uint16 stack (100, 100, 10, 150), ~40% nodata, ~10% clouds."""
    rng = np.random.default_rng(3)
    shape = (100, 100, 10, 150)
    base = rng.integers(500, 3500, size=(100, 100, 10, 1), dtype=np.int32)
    noise = rng.integers(-300, 301, size=shape, dtype=np.int32)
    arr = np.clip(base + noise, 100, 10_000).astype(np.uint16)

    cloud_mask = rng.random((100, 100, 150)) < 0.10
    clouds = rng.integers(8000, 9901, size=shape, dtype=np.uint16)
    arr = np.where(cloud_mask[:, :, None, :], clouds, arr)

    nodata_mask = rng.random((100, 100, 150)) < 0.40
    arr[np.broadcast_to(nodata_mask[:, :, None, :], shape)] = 0
    return arr


def test_benchmark_large_f32(benchmark, large_f32):
    benchmark(
        geomedian_with_mads_numpy, large_f32, maxiters=1000, eps=1e-5, num_threads=1
    )


def test_benchmark_large_f32_parallel(benchmark, large_f32):
    benchmark(
        geomedian_with_mads_numpy, large_f32, maxiters=1000, eps=1e-5, num_threads=4
    )


def test_benchmark_large_u16(benchmark, large_u16):
    benchmark(
        geomedian_with_mads_numpy,
        large_u16,
        maxiters=1000,
        eps=1e-5,
        num_threads=1,
        nodata=0,
        scale=1.0 / 10_000.0,
    )


def test_benchmark_large_u16_parallel(benchmark, large_u16):
    benchmark(
        geomedian_with_mads_numpy,
        large_u16,
        maxiters=1000,
        eps=1e-5,
        num_threads=4,
        nodata=0,
        scale=1.0 / 10_000.0,
    )


def test_benchmark_realistic_f32(benchmark, realistic_f32):
    benchmark(
        geomedian_with_mads_numpy, realistic_f32, maxiters=1000, eps=1e-5, num_threads=1
    )


def test_benchmark_realistic_f32_parallel(benchmark, realistic_f32):
    benchmark(
        geomedian_with_mads_numpy, realistic_f32, maxiters=1000, eps=1e-5, num_threads=4
    )


def test_benchmark_realistic_u16(benchmark, realistic_u16):
    benchmark(
        geomedian_with_mads_numpy,
        realistic_u16,
        maxiters=1000,
        eps=1e-5,
        num_threads=1,
        nodata=0,
        scale=1.0 / 10_000.0,
    )


def test_benchmark_realistic_u16_parallel(benchmark, realistic_u16):
    benchmark(
        geomedian_with_mads_numpy,
        realistic_u16,
        maxiters=1000,
        eps=1e-5,
        num_threads=4,
        nodata=0,
        scale=1.0 / 10_000.0,
    )


@pytest.fixture(scope="module")
def fiji_ds():
    """Real Sentinel-2 12-band uint16 Fiji 128x128x71 Zarr v3 fixture."""
    return xr.open_zarr(
        FIJI_ZARR_PATH, chunks=None, consolidated=False, mask_and_scale=False
    ).load()


@pytest.fixture(scope="module")
def fiji_arr(fiji_ds):
    return np.ascontiguousarray(
        fiji_ds.to_array(dim="band").transpose("y", "x", "band", "time").data
    )


def test_benchmark_fiji_block_processor(benchmark, fiji_ds):
    benchmark(
        _geomedian_chunk_processor,
        fiji_ds,
        nodata=0,
        scale=0.0001,
        offset=0.0,
        eps=1e-4,
        maxiters=100,
        num_threads=1,
    )


def test_benchmark_fiji_block_processor_parallel(benchmark, fiji_ds):
    benchmark(
        _geomedian_chunk_processor,
        fiji_ds,
        nodata=0,
        scale=0.0001,
        offset=0.0,
        eps=1e-4,
        maxiters=100,
        num_threads=4,
    )


def test_benchmark_fiji_contiguous(benchmark, fiji_arr):
    benchmark(
        geomedian_with_mads_numpy,
        fiji_arr,
        nodata=0,
        scale=0.0001,
        offset=0.0,
        eps=1e-4,
        maxiters=100,
        num_threads=1,
    )


def test_benchmark_fiji_contiguous_parallel(benchmark, fiji_arr):
    benchmark(
        geomedian_with_mads_numpy,
        fiji_arr,
        nodata=0,
        scale=0.0001,
        offset=0.0,
        eps=1e-4,
        maxiters=100,
        num_threads=4,
    )


def test_fiji_block_processor_matches_geomedian(fiji_ds, fiji_arr):
    kw = {
        "nodata": 0,
        "scale": 0.0001,
        "offset": 0.0,
        "eps": 1e-4,
        "maxiters": 100,
        "num_threads": 4,
    }
    res_ds = _geomedian_chunk_processor(fiji_ds, **kw)
    gm, mads = geomedian_with_mads_numpy(fiji_arr, **kw)

    for i, name in enumerate(fiji_ds.data_vars):
        np.testing.assert_array_equal(res_ds[name].data, gm[:, :, i])
        assert res_ds[name].attrs["nodata"] == 0

    np.testing.assert_array_equal(res_ds["emad"].data, mads[:, :, 0])
    np.testing.assert_array_equal(res_ds["smad"].data, mads[:, :, 1])
    np.testing.assert_array_equal(res_ds["bcmad"].data, mads[:, :, 2])
    expected_count = np.all(fiji_arr != 0, axis=2).sum(axis=2).astype(np.uint16)
    np.testing.assert_array_equal(res_ds["count"].data, expected_count)
