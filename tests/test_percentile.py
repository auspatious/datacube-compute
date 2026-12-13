import numpy as np
import pytest

from datacube_compute import percentile


def _np_percentile(arr, p, nodata):
    """Pure-NumPy reference matching datacube_compute.percentile."""
    shape = arr.shape
    flat = arr.reshape((shape[0], -1))
    out = np.empty(flat.shape[1], dtype=arr.dtype)
    is_float = np.issubdtype(arr.dtype, np.floating)

    for col_idx in range(flat.shape[1]):
        col = flat[:, col_idx]
        valid = col[~np.isnan(col)] if is_float else col[col != nodata]
        if len(valid) > 3:
            valid_sorted = np.sort(valid)
            idx = int(np.floor(p * (len(valid_sorted) - 1) + 0.5))
            out[col_idx] = valid_sorted[idx]
        else:
            out[col_idx] = nodata

    return out.reshape(shape[1:])


SIZE = (50, 50_000)
NODATA = 101
PECRENTILES = [0.1234567, 0.58274658, 0.6379728]  # make sure there's no tie breaking


@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.int16, np.uint16, np.float32, np.float64]
)
def test_benchmark_percentile(benchmark, dtype):
    nodata = np.nan if dtype in (np.float32, np.float64) else NODATA
    arr = 100 * np.random.random(SIZE).astype(dtype)
    mask = np.random.random(SIZE) < 0.5
    arr[mask] = nodata

    benchmark(percentile, arr, np.array(PECRENTILES), nodata)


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
        np.testing.assert_array_equal(out[i, :], _np_percentile(arr, p, nodata))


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
        np.testing.assert_array_equal(out[i, :], _np_percentile(arr, p, nodata))
