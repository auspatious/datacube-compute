from collections.abc import Iterable
from typing import Optional, Union, Tuple

import numpy as np
import xarray as xr

from importlib.metadata import version, PackageNotFoundError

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

# used when nodata isn't given or found in attrs
_DEFAULT_NODATA = {
    np.dtype(np.float32): np.nan,
    np.dtype(np.int16): -9999,
    np.dtype(np.uint16): 0,
}


def geomedian(
    in_array,
    *,
    num_threads=1,
    eps=1e-6,
    maxiters=1000,
    scale=1.0,
    offset=0.0,
    nodata=None,
) -> np.ndarray:
    """
    Compute the geomedian of a 4D array (y, x, band, time).

    Args:
        in_array (np.ndarray): Input array with shape (y, x, band, time).
        num_threads (int, optional): Number of threads to use. Default is 1.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.0.
        offset (float, optional): Offset for integer arrays. Default is 0.0.
        nodata (int or float, optional): Nodata value for the array. Default is NaN for float32, -9999 for int16 and 0 for uint16.

    Returns:
        np.ndarray: Geomedian array with shape (y, x, band).

    Raises:
        ValueError: If input array does not have 4 dimensions.
        TypeError: If input dtype is not supported.
    """
    if len(in_array.shape) != 4:
        raise ValueError(
            (
                "in_array: expected array to have 4 dimensions in format"
                f"(y, x, band, time), found {len(in_array.shape)} dimensions."
            )
        )

    if nodata is None:
        nodata = _DEFAULT_NODATA.get(in_array.dtype)

    if in_array.dtype == np.float32:
        if np.isnan(nodata):
            return _geomedian(in_array, maxiters, eps, num_threads, scale, offset)
        # the backend only skips NaN, so map nodata to NaN and back
        in_array = np.where(in_array == nodata, np.float32(np.nan), in_array)
        gm, mads = _geomedian(in_array, maxiters, eps, num_threads, scale, offset)
        gm[np.isnan(gm)] = nodata
        return gm, mads
    elif in_array.dtype == np.int16:
        return _geomedian_int16(
            in_array, maxiters, eps, num_threads, nodata, scale, offset
        )
    elif in_array.dtype == np.uint16:
        return _geomedian_uint16(
            in_array, maxiters, eps, num_threads, nodata, scale, offset
        )
    else:
        raise TypeError(
            (
                "in_array: expected dtype to be one of "
                "{np.float32}, {np.int16}, {np.uint16}, found {in_array.dtype}."
            )
        )


def percentile(in_array, percentiles, nodata=None) -> np.ndarray:
    """
    Calculates the percentiles of the input data along the first axis.

    Args:
        in_array (np.ndarray): Input array with shape (t, *other dims).
        percentiles (sequence of float or float): Sequence of percentiles or a single percentile in the [0.0, 1.0] range.
        nodata (same dtype as in_array, optional): The nodata value. Must be provided for integer datatypes. For float types, this value is ignored and nodata is assumed to be NaN.

    Returns:
        np.ndarray: Array with shape (len(percentiles), *other dims), where the first index corresponds to the percentiles.
            Pixels with fewer than 3 valid values are set to nodata.
    """

    if isinstance(percentiles, Iterable):
        percentiles = np.array(list(percentiles), dtype=np.float64)
    else:
        percentiles = np.array([percentiles], dtype=np.float64)

    if ((percentiles < 0) | (percentiles > 1)).any():
        raise ValueError(f"percentiles must be in the [0.0, 1.0] range, got {percentiles}")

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

    return out_array.reshape((len(percentiles),) + shape[1:])


__all__ = ("geomedian", "percentile")


# From here: https://github.com/opendatacube/odc-algo/blob/add-rust-geomedian-impl/odc/algo/_geomedian.py
def geomedian_block_processor(
    input: xr.Dataset,
    nodata=None,
    scale=1,
    offset=0,
    eps=1e-6,
    maxiters=1000,
    num_threads=1,
    dim="time",
) -> xr.Dataset:
    """
    Process a chunk of an xarray Dataset to compute the geomedian and MADS statistics.

    Args:
        input (xr.Dataset): Input dataset chunk.
        nodata (int or float, optional): Nodata value. If None, will be inferred from input attributes, then from the dtype (see `geomedian`).
        scale (float, optional): Scaling factor for integer arrays. Default is 1.
        offset (float, optional): Offset for integer arrays. Default is 0.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        num_threads (int, optional): Number of threads to use. Default is 1.
        dim (str, optional): Name of the time/spec dimension. Default is "time".

    Returns:
        xr.Dataset: Dataset containing geomedian, emad, smad, bcmad, and count arrays.

    Raises:
        ValueError: If multiple nodata values are found in input data variables.
    """
    array = input.to_dataarray(dim="band").transpose("y", "x", "band", dim)

    if nodata is None:
        nodata = input.attrs.get("nodata", None)

    if nodata is None:
        # Grab the nodata value from our input array
        nodata_vals = set(
            dv.attrs.get("nodata", None) for dv in input.data_vars.values()
        )
        if len(nodata_vals) > 1:
            # Check for the nan case... nans are not equal to themselves
            string_vals = set(str(v) for v in nodata_vals)
            if len(string_vals) == 1 and string_vals.pop() == "nan":
                nodata = np.nan
            else:
                raise ValueError(
                    "Data arrays have more than 1 nodata value across them", nodata_vals
                )
        elif len(nodata_vals) == 1:
            nodata = nodata_vals.pop()

    if nodata is None:
        nodata = _DEFAULT_NODATA[array.dtype]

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

    # count of good observations (all bands valid); count_nodata if there were
    # no observations at all (no band valid at any time step)
    count_nodata = 9999
    valid = ~np.isnan(array.data) if np.isnan(nodata) else array.data != nodata
    count = np.where(
        valid.any(axis=(2, 3)), np.all(valid, axis=2).sum(axis=2), count_nodata
    )

    result["count"] = xr.DataArray(
        data=count, dims=dims[:2], coords=result.coords
    ).astype("uint16")

    # This is required to ensure that nodata is set per-band
    for band_name in result.data_vars:
        band = result[band_name]
        # Don't think these should all be nan
        if band_name in ["emad", "smad", "bcmad"]:
            band.attrs = dict(nodata=np.nan)
        elif band_name == "count":
            band.attrs = dict(nodata=count_nodata)
        else:
            band.attrs = dict(nodata=nodata)

    return result


def geomedian_with_mads(
    src: xr.Dataset,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: Optional[float] = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: Tuple[int, int] = (100, 100),
    is_float: Optional[bool] = None,
    nodata: Optional[Union[int, float]] = None,
) -> xr.Dataset:
    """
    Compute Geomedian on Dask backed Dataset.

    Args:
        src (xr.Dataset): Input data, bands can be either float or integer with nodata values to indicate gaps in data.
        scale (float, optional): Only used when input contains integer values. Geomedian will run on scaled values `scale*X+offset`. Only affects internal computation, final result is scaled back to the original value range. Default is 1.0.
        offset (float, optional): See scale param above. Default is 0.0.
        eps (float, optional): Termination criteria passed on to geomedian algorithm. Default is None.
        maxiters (int, optional): Maximum number of iterations done per output pixel. Default is 1000.
        num_threads (int, optional): Configure internal concurrency of the Geomedian computation. Default is 1.
        work_chunks (tuple of int, optional): Chunk size in (y, x). Default is (100, 100).
        is_float (bool, optional): If True, input is treated as float, if False, as integer. Only affects the default eps. Default is None, which detects it from the dtype.
        nodata (int or float, optional): Nodata value to use, if not provided it will be taken from input attributes.

    Returns:
        xr.Dataset: Geomedian and associated statistics as a Dataset.
    """
    ny, nx = work_chunks

    dim = "time"
    if dim not in src.dims:
        if "spec" in src.dims:
            dim = "spec"
        else:
            raise ValueError("Input dataset must have a 'time' or 'spec' dimension")

    chunked = src.chunk({"y": ny, "x": nx, dim: -1})

    dtypes = set(src.dtypes.values())
    if len(dtypes) != 1 or not dtypes <= {np.dtype(t) for t in ("float32", "int16", "uint16")}:
        raise TypeError(
            f"src: expected all data variables to share one dtype of float32, int16 or uint16, found {dtypes}."
        )
    if is_float is None:
        is_float = dtypes.pop() == np.float32

    if eps is None:
        # Is it sensible having a float for an int array?
        eps = 1e-4 if is_float else 0.1

    _gm_with_mads = chunked.map_blocks(
        geomedian_block_processor,
        kwargs=dict(
            scale=scale,
            offset=offset,
            eps=eps,
            maxiters=maxiters,
            num_threads=num_threads,
            dim=dim,
            nodata=nodata,
        ),
    )

    return _gm_with_mads
