import numpy as np
import pytest
from datacube_compute import geomedian


def _np_geomedian_with_mads(arr, maxiters=1000, eps=1e-5):
    """Pure-NumPy reference implementation of Weiszfeld geomedian and MADs."""
    ny, nx, nb, _ = arr.shape
    gm_out = np.full((ny, nx, nb), np.nan, dtype=np.float32)
    mads_out = np.full((ny, nx, 3), np.nan, dtype=np.float32)

    for y in range(ny):
        for x in range(nx):
            px = arr[y, x]
            valid = ~np.any(np.isnan(px), axis=0)
            X = px[:, valid].T.astype(np.float64)
            if len(X) == 0:
                continue

            gm = X.mean(axis=0)
            for _ in range(maxiters):
                dists = np.linalg.norm(X - gm, axis=1)
                mask = dists > 0
                if not mask.any():
                    break
                inv = 1.0 / dists[mask]
                gm_new = (X[mask] * inv[:, None]).sum(axis=0) / inv.sum()
                change = np.linalg.norm(gm_new - gm)
                gm = gm_new
                if change < eps:
                    break

            gm_out[y, x] = gm.astype(np.float32)
            if len(X) == 1:
                continue

            emad = np.nanmedian(np.linalg.norm(X - gm, axis=1))
            smad = np.nanmedian(
                1.0 - (X @ gm) / (np.linalg.norm(X, axis=1) * np.linalg.norm(gm))
            )
            bcmad = np.nanmedian(
                np.abs(X - gm).sum(axis=1) / np.abs(X + gm).sum(axis=1)
            )
            mads_out[y, x] = [emad, smad, bcmad]

    return gm_out, mads_out


@pytest.fixture
def arr():
    """Generate a random 4D array (y, x, band, time) with ~1% NaN values."""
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


def test_benchmark_parallel(benchmark, arr, kwargs_parallel):
    benchmark(geomedian, arr, **kwargs_parallel)


def test_accuracy(arr, kwargs):
    sub = arr[:10, :10]
    gm_rust, mads_rust = geomedian(sub, **kwargs)
    gm_ref, mads_ref = _np_geomedian_with_mads(
        sub, maxiters=kwargs["maxiters"], eps=kwargs["eps"]
    )
    tolerance_geomedian = 1e-5  # 0.001%
    np.testing.assert_allclose(
        gm_rust, gm_ref, rtol=tolerance_geomedian, atol=tolerance_geomedian
    )
    tolerance_mads = 1e-4  # 0.01%
    np.testing.assert_allclose(
        mads_rust, mads_ref, rtol=tolerance_mads, atol=tolerance_mads
    )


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


def test_single_observation(arr, kwargs):
    """A single observation is returned for geometric median bands, and NaN for MAD bands, and no other pixel changes"""
    num_bands = arr.shape[2] # 10 bands
    # 10 band values linearly spaced between 0.1 and 1.0 for the single observation
    single_observation = np.linspace(0.1, 1.0, num=num_bands, dtype=np.float32)
    arr_single = arr.copy()
    arr_single[1, 2, :, :] = np.nan # At pixel (y=1, x=2) set all bands and time steps to NaN. Means this pixel has no data.
    arr_single[1, 2, :, 7] = single_observation # Known single observation for a single time step (arbitrarily 7), so now this pixel has exactly one valid observation

    # Run geomedian on original data as a reference for comparison and on the modified data with a single observation
    gm_1, mads_1 = geomedian(arr, **kwargs) # Returns gm (shape=(y=100, x=100, bands=10)) and mads (shape=(y=100, x=100, bands=3))
    gm_2, mads_2 = geomedian(arr_single, **kwargs)

    # Assert the gm of a single observation is equal to the known single observation
    np.testing.assert_allclose(gm_2[1, 2, :], single_observation)
    assert np.isnan(mads_2[1, 2, :]).all() # Assert MADs are NaN for a single observation

    # Copy the reference values for the single observation pixel back to the modified arrays to ensure the rest of the array matches the original results
    gm_2[1, 2, :] = gm_1[1, 2, :]
    mads_2[1, 2, :] = mads_1[1, 2, :]
    assert (gm_1 == gm_2).all() # Assert all other pixels' gm match the original results. Ensuring that pixels with >1 observation remain unchanged
    np.testing.assert_array_equal(mads_1, mads_2) # Assert all other MAD values match the original results too


def test_coinciding_observations():
    """Vardi-Zhang damping handles iterates landing on repeated or non-optimal observations."""
    # Case 1a: repeated majority in float32 ([0.1, 0.1, 0.9] -> 0.1)
    arr_f32 = np.broadcast_to(
        np.array([0.1, 0.1, 0.9], dtype=np.float32)[None, None, None, :],
        (1, 1, 3, 3),
    ).copy()
    gm_f32, _ = geomedian(arr_f32, maxiters=1000, eps=1e-6)
    np.testing.assert_allclose(gm_f32[0, 0, :], [0.1, 0.1, 0.1], rtol=1e-6, atol=1e-6)

    # Case 1b: repeated majority in uint16 ([100, 100, 9000] -> 100)
    arr_u16 = np.broadcast_to(
        np.array([100, 100, 9000], dtype=np.uint16)[None, None, None, :],
        (1, 1, 3, 3),
    ).copy()
    gm_u16, _ = geomedian(arr_u16, maxiters=1000, eps=1e-6, nodata=0, scale=1.0 / 10_000.0)
    assert (gm_u16[0, 0, :] == 100).all()

    # Case 2: mean (0.4) lands directly on a non-optimal observation (true geomedian is 0.1)
    arr_mean_hit = np.broadcast_to(
        np.array([0.0, 0.1, 0.1, 0.4, 1.4], dtype=np.float32)[None, None, None, :],
        (1, 1, 3, 5),
    ).copy()
    gm_hit, _ = geomedian(arr_mean_hit, maxiters=1000, eps=1e-6)
    np.testing.assert_allclose(gm_hit[0, 0, :], [0.1, 0.1, 0.1], rtol=1e-5, atol=1e-5)
