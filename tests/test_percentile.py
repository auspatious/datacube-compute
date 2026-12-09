import numpy as np
import pytest

try:
    from odc.algo._percentile import np_percentile
except ImportError:  # reference implementation, only needed for comparisons
    np_percentile = None

needs_odc = pytest.mark.skipif(np_percentile is None, reason="odc-algo not installed")
from datacube_compute import percentile


SIZE = (50, 50_000)
NODATA = 101
PECRENTILES = [0.1234567, 0.58274658, 0.6379728]  # make sure there's no tie breaking


@needs_odc
@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_benchmark_np_percentile(benchmark, dtype):
    arr = 100 * np.random.random(SIZE).astype(dtype)
    mask = np.random.random(SIZE) < 0.5
    arr[mask] = NODATA

    def func():
        for p in PECRENTILES:
            _ = np_percentile(arr, p, NODATA)

    benchmark(func)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_benchmark_percentile(benchmark, dtype):
    arr = 100 * np.random.random(SIZE).astype(dtype)
    mask = np.random.random(SIZE) < 0.5
    arr[mask] = NODATA

    benchmark(percentile, arr, np.array(PECRENTILES), NODATA)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_percentile(dtype):
    if dtype in (np.float32, np.float64):
        nodata = np.nan
    else:
        nodata = NODATA

    arr = np.array(
        [
            [0, 1, 4, 6, 8, nodata, nodata, nodata, nodata, nodata],
            [3, 5, 6, 8, 9, 11, 15, 28, 31, 50],
        ]
    )

    arr = arr.astype(dtype)

    np.random.shuffle(arr[0, :])
    np.random.shuffle(arr[1, :])
    arr = arr.transpose()

    out = percentile(arr, np.array([0.5, 0.7, 1.0, 0.0]), nodata)
    assert (out[0, :] == np.array([4, 11])).all()
    assert (out[1, :] == np.array([6, 15])).all()
    assert (out[2, :] == np.array([8, 50])).all()
    assert (out[3, :] == np.array([0, 3])).all()


@needs_odc
@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_accuracy(dtype):
    arr = 100 * np.random.random((50, 10, 10)).astype(dtype)
    mask = np.random.random(arr.shape) < 0.5

    if dtype in (np.float32, np.float64):
        nodata = np.nan
    else:
        nodata = NODATA

    arr[mask] = nodata

    out = percentile(arr, np.array(PECRENTILES), nodata)

    for i, p in enumerate(PECRENTILES):
        np.testing.assert_array_equal(out[i, :], np_percentile(arr, p, nodata))


@needs_odc
@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_bad_data(dtype):
    arr = 100 * np.random.random((50, 10, 10)).astype(dtype)
    mask = np.random.random(arr.shape) < 0.9999

    if dtype in (np.float32, np.float64):
        nodata = np.nan
    else:
        nodata = NODATA

    arr[mask] = nodata

    out = percentile(arr, np.array(PECRENTILES), nodata)

    for i, p in enumerate(PECRENTILES):
        np.testing.assert_array_equal(out[i, :], np_percentile(arr, p, nodata))


@pytest.mark.parametrize("p", [-0.1, 1.2])
def test_percentile_out_of_range(p):
    with pytest.raises(ValueError):
        percentile(np.zeros((10, 1), dtype=np.int16), [p], NODATA)


def test_integer_percentiles():
    arr = np.arange(10, dtype=np.int16).reshape(10, 1)
    assert percentile(arr, [0, 1], NODATA).ravel().tolist() == [0, 9]


@needs_odc
@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_min_valid_count(dtype):
    nodata = np.nan if dtype in (np.float32, np.float64) else NODATA
    # 3 valid values -> a result (matches odc-algo); 2 -> nodata
    arr = np.array([[1, 1], [2, 2], [3, nodata], [nodata, nodata]]).astype(dtype)
    out = percentile(arr, [0.5], nodata)
    assert out[0, 0] == 2
    np.testing.assert_array_equal(out[0, 1], nodata)
    np.testing.assert_array_equal(out[0], np_percentile(arr, 0.5, nodata))
