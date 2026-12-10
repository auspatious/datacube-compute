"""Fast geomedian, MADs and percentiles for satellite image time series."""

from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import xarray as xr

try:
    __version__ = version("datacube-compute")
except PackageNotFoundError:
    __version__ = "unknown"

from .backend import (
    _geomedian,
    _geomedian_int16,
    _geomedian_uint16,
    _percentile_f32,
    _percentile_f64,
    _percentile_int8,
    _percentile_int16,
    _percentile_uint8,
    _percentile_uint16,
)


def geomedian(in_array: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401
    """Compute the geomedian of a 4D array (y, x, band, time).

    Args:
        in_array (np.ndarray): Input array with shape (y, x, band, time).
        **kwargs: Additional keyword arguments for geomedian computation.
            - num_threads (int, optional): Number of threads to use. Default is 1.
            - eps (float, optional): Convergence threshold. Default is 1e-6.
            - maxiters (int, optional): Maximum number of iterations.
              Default is 1000.
            - scale (float, optional): Scaling factor for integer arrays.
              Default is 1.0.
            - offset (float, optional): Offset for integer arrays. Default is 0.0.
            - nodata (int or float, optional): Nodata value for the array.
              Default depends on dtype.

    Returns:
        tuple[np.ndarray, np.ndarray]: Geomedian array with shape (y, x, band)
        and MADs array with shape (y, x, 3).

    Raises:
        ValueError: If input array does not have 4 dimensions.
        TypeError: If input dtype is not supported.
    """
    kwargs.setdefault("num_threads", 1)
    kwargs.setdefault("eps", 1e-6)
    kwargs.setdefault("maxiters", 1000)
    kwargs.setdefault("scale", 1.0)
    kwargs.setdefault("offset", 0.0)

    if in_array.ndim != 4:  # noqa: PLR2004
        msg = (
            "in_array: expected array to have 4 dimensions in format"
            f"(y, x, band, time), found {in_array.ndim} dimensions."
        )
        raise ValueError(msg)

    if in_array.dtype == np.float32:
        kwargs.setdefault("nodata", np.nan)
        return _geomedian(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["scale"],
            kwargs["offset"],
        )
    if in_array.dtype == np.int16:
        kwargs.setdefault("nodata", -1)
        return _geomedian_int16(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["nodata"],
            kwargs["scale"],
            kwargs["offset"],
        )
    if in_array.dtype == np.uint16:
        kwargs.setdefault("nodata", 0)
        return _geomedian_uint16(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["nodata"],
            kwargs["scale"],
            kwargs["offset"],
        )
    msg = (
        "in_array: expected dtype to be one of "
        f"{np.float32}, {np.int16}, {np.uint16}, found {in_array.dtype}."
    )
    raise TypeError(msg)


def percentile(
    in_array: np.ndarray,
    percentiles: float | Iterable[float],
    nodata: float | None = None,
) -> np.ndarray:
    """Calculate the percentiles of the input data along the first axis.

    Args:
        in_array (np.ndarray): Input array with shape (t, *other dims).
        percentiles (sequence of float or float): Sequence of percentiles or a
            single percentile in the [0.0, 1.0] range.
        nodata (same dtype as in_array, optional): The nodata value. Must be
            provided for integer datatypes. For float types, this value is
            ignored and nodata is assumed to be NaN.

    Returns:
        np.ndarray: Array with shape (len(percentiles), *other dims), where the
        first index corresponds to the percentiles.
    """
    if isinstance(percentiles, Iterable):
        percentiles = np.array(list(percentiles))
    else:
        percentiles = np.array([percentiles])

    shape = in_array.shape
    in_array = in_array.reshape((shape[0], -1))

    if in_array.dtype == np.uint16:
        out_array = _percentile_uint16(in_array, percentiles, nodata)
    elif in_array.dtype == np.int16:
        out_array = _percentile_int16(in_array, percentiles, nodata)
    elif in_array.dtype == np.uint8:
        out_array = _percentile_uint8(in_array, percentiles, nodata)
    elif in_array.dtype == np.int8:
        out_array = _percentile_int8(in_array, percentiles, nodata)
    elif in_array.dtype == np.float32:
        out_array = _percentile_f32(in_array, percentiles)
    elif in_array.dtype == np.float64:
        out_array = _percentile_f64(in_array, percentiles)
    else:
        raise NotImplementedError

    return out_array.reshape((len(percentiles), *shape[1:]))


__all__ = ("geomedian", "percentile")


def _find_nodata(ds: xr.Dataset, *, is_float: bool) -> float:
    """Read the nodata value from the attributes, or use the dtype default."""
    nodata = ds.attrs.get("nodata")
    if nodata is not None:
        return nodata

    nodata_vals = {dv.attrs.get("nodata") for dv in ds.data_vars.values()}
    if len(nodata_vals) > 1:
        # Check for the nan case... nans are not equal to themselves
        string_vals = {str(v) for v in nodata_vals}
        if len(string_vals) == 1 and string_vals.pop() == "nan":
            return np.nan
        msg = "Data arrays have more than 1 nodata value across them"
        raise ValueError(msg, nodata_vals)
    if len(nodata_vals) == 1:
        nodata = nodata_vals.pop()

    if nodata is None:
        return np.nan if is_float else 0
    return nodata


# From here: https://github.com/opendatacube/odc-algo/blob/add-rust-geomedian-impl/odc/algo/_geomedian.py
def geomedian_block_processor(  # noqa: PLR0913
    ds: xr.Dataset,
    *,
    nodata: float | None = None,
    scale: float = 1,
    offset: float = 0,
    eps: float = 1e-6,
    maxiters: int = 1000,
    num_threads: int = 1,
    dim: str = "time",
    is_float: bool = True,
) -> xr.Dataset:
    """Compute the geomedian and MADs statistics for one chunk of a Dataset.

    Args:
        ds (xr.Dataset): Input dataset chunk.
        nodata (int or float, optional): Nodata value. If None, will be inferred
            from input attributes.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.
        offset (float, optional): Offset for integer arrays. Default is 0.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        num_threads (int, optional): Number of threads to use. Default is 1.
        dim (str, optional): Name of the time/spec dimension. Default is "time".
        is_float (bool, optional): If True, input is assumed to be float32, else
            integer. Default is True.

    Returns:
        xr.Dataset: Dataset containing geomedian, emad, smad, bcmad, and count
        arrays.

    Raises:
        ValueError: If multiple nodata values are found in input data variables.
    """
    array = ds.to_array(dim="band").transpose("y", "x", "band", dim)

    if nodata is None:
        nodata = _find_nodata(ds, is_float=is_float)

    gm_data, mads = geomedian(
        array.data,
        nodata=nodata,
        num_threads=num_threads,
        eps=eps,
        maxiters=maxiters,
        scale=scale,
        offset=offset,
    )

    dims = ("y", "x", "band")
    coords = {k: array.coords[k] for k in dims}
    result = xr.DataArray(
        data=gm_data, dims=dims, coords=coords, attrs=array.attrs
    ).to_dataset("band")

    emad = mads[:, :, 0]
    smad = mads[:, :, 1]
    bcmad = mads[:, :, 2]

    result["emad"] = xr.DataArray(data=emad, dims=dims[:2], coords=result.coords)
    result["smad"] = xr.DataArray(data=smad, dims=dims[:2], coords=result.coords)
    result["bcmad"] = xr.DataArray(data=bcmad, dims=dims[:2], coords=result.coords)

    if np.isnan(nodata):
        count_good = np.all(~np.isnan(array.data), axis=2).sum(axis=2)
    else:
        count_good = np.all(array.data != nodata, axis=2).sum(axis=2)

    result["count"] = xr.DataArray(
        data=count_good, dims=dims[:2], coords=result.coords
    ).astype("uint16")

    # This is required to ensure that nodata is set per-band
    for band_name in result.data_vars:
        band = result[band_name]
        # Don't think these should all be nan
        if band_name in ["emad", "smad", "bcmad"]:
            band.attrs = {"nodata": np.nan}
        elif band_name == "count":
            band.attrs = {"nodata": 9999}
        else:
            band.attrs = {"nodata": nodata}

    return result


# Public signature kept as is: keyword-only args would break positional callers.
def geomedian_with_mads(  # noqa: PLR0913, PLR0917
    src: xr.Dataset | xr.DataArray,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float | None = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: tuple[int, int] = (100, 100),
    is_float: bool = True,  # noqa: FBT001, FBT002
    nodata: float | None = None,
) -> xr.Dataset:
    """Compute Geomedian on Dask backed Dataset.

    Args:
        src (xr.Dataset or xr.DataArray): Input data, bands can be either float
            or integer with nodata values to indicate gaps in data.
        scale (float, optional): Only used when input contains integer values.
            Geomedian will run on scaled values `scale*X+offset`. Only affects
            internal computation, final result is scaled back to the original
            value range. Default is 1.0.
        offset (float, optional): See scale param above. Default is 0.0.
        eps (float, optional): Termination criteria passed on to geomedian
            algorithm. Default is None.
        maxiters (int, optional): Maximum number of iterations done per output
            pixel. Default is 1000.
        num_threads (int, optional): Configure internal concurrency of the
            Geomedian computation. Default is 1.
        work_chunks (tuple of int, optional): Default is (100, 100), only
            applicable when input is Dataset.
        is_float (bool, optional): If True, input is assumed to be float32, if
            False, input is integer. Default is True.
        nodata (int or float, optional): Nodata value to use, if not provided it
            will be taken from input attributes.

    Returns:
        xr.Dataset: Geomedian and associated statistics as a Dataset.
    """
    ny, nx = work_chunks

    dim = "time"
    if dim not in src.dims:
        if "spec" in src.dims:
            dim = "spec"
        else:
            msg = "Input dataset must have a 'time' or 'spec' dimension"
            raise ValueError(msg)

    chunked = src.chunk({"y": ny, "x": nx, dim: -1})

    # Check the dtype of the first data variable
    is_float = next(iter(src.dtypes.values())) == "f"

    if eps is None:
        # Is it sensible having a float for an int array?
        eps = 1e-4 if is_float else 0.1

    return chunked.map_blocks(
        geomedian_block_processor,
        kwargs={
            "scale": scale,
            "offset": offset,
            "eps": eps,
            "maxiters": maxiters,
            "num_threads": num_threads,
            "dim": dim,
            "is_float": is_float,
            "nodata": nodata,
        },
    )
