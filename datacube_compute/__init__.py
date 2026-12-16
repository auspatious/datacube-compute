"""Fast Rust-backed algorithms for processing satellite imagery."""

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
    _geomedian_bands,
    _geomedian_bands_int16,
    _geomedian_bands_uint16,
    _geomedian_int16,
    _geomedian_uint16,
    _percentile_f32,
    _percentile_f64,
    _percentile_int8,
    _percentile_int16,
    _percentile_uint8,
    _percentile_uint16,
)


# TODO: remove kwargs: Any if possible. Be explicit.
def geomedian(in_array: np.ndarray, **kwargs: Any) -> np.ndarray:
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
        np.ndarray: Geomedian array with shape (y, x, band).

    Raises:
        ValueError: If input array does not have 4 dimensions.
        TypeError: If input dtype is not supported.

    """
    kwargs.setdefault("num_threads", 1)
    kwargs.setdefault("eps", 1e-6)
    kwargs.setdefault("maxiters", 1000)
    kwargs.setdefault("scale", 1.0)
    kwargs.setdefault("offset", 0.0)

    if len(in_array.shape) != 4:
        raise ValueError(
            "in_array: expected array to have 4 dimensions in format"
            f"(y, x, band, time), found {len(in_array.shape)} dimensions."
        )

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
    raise TypeError(
        "in_array: expected dtype to be one of "
        f"{{np.float32}}, {{np.int16}}, {{np.uint16}}, found {in_array.dtype}."
    )


def percentile(
    in_array: np.ndarray,
    percentiles: Iterable[float] | float,
    nodata: float | None = None,
) -> np.ndarray:
    """Calculate the percentiles of the input data along the first axis.

    Args:
        in_array (np.ndarray): Input array with shape (t, *other dims).
        percentiles (sequence of float or float): Sequence of percentiles or a
            single percentile in the [0.0, 1.0] range.
        nodata (same dtype as in_array, optional): The nodata value. Must be
            provided for integer datatypes. For float types, this value is ignored
            and nodata is assumed to be NaN.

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


# From here: https://github.com/opendatacube/odc-algo/blob/add-rust-geomedian-impl/odc/algo/_geomedian.py
def geomedian_block_processor(
    input: xr.Dataset,
    nodata: float | None = None,
    scale: float = 1,
    offset: float = 0,
    eps: float = 1e-6,
    maxiters: int = 1000,
    num_threads: int = 1,
    dim: str = "time",
    is_float: bool = True,  # TODO: Infer if possible. Would simplify logic and API
) -> xr.Dataset:
    """Process an xarray Dataset chunk to compute geomedian and MADS statistics.

    Args:
        input (xr.Dataset): Input dataset chunk.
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
    band_names = list(input.data_vars)
    if not band_names:
        raise ValueError("Input dataset must contain at least one data variable.")

    if nodata is None:
        nodata = input.attrs.get("nodata", None)

    if nodata is None:
        # Grab the nodata value from our input array
        nodata_vals = {dv.attrs.get("nodata", None) for dv in input.data_vars.values()}
        if len(nodata_vals) > 1:
            # Check for the nan case... nans are not equal to themselves
            string_vals = {str(v) for v in nodata_vals}
            if len(string_vals) == 1 and string_vals.pop() == "nan":
                nodata = np.nan
            else:
                raise ValueError(
                    "Data arrays have more than 1 nodata value across them", nodata_vals
                )
        elif len(nodata_vals) == 1:
            nodata = nodata_vals.pop()

    if nodata is None:
        # TODO: What about float nodata values that are not np.nan?
        nodata = np.nan if is_float else 0

    band_arrays = [input[name].transpose(dim, "y", "x").data for name in band_names]
    dtype = band_arrays[0].dtype

    if dtype == np.float32:
        gm_data, mads, count_good = _geomedian_bands(
            band_arrays, maxiters, eps, num_threads, scale, offset
        )
    elif dtype == np.int16:
        gm_data, mads, count_good = _geomedian_bands_int16(
            band_arrays, maxiters, eps, num_threads, int(nodata), scale, offset
        )
    elif dtype == np.uint16:
        gm_data, mads, count_good = _geomedian_bands_uint16(
            band_arrays, maxiters, eps, num_threads, int(nodata), scale, offset
        )
    else:
        raise TypeError(
            "input: expected dtype to be one of "
            f"{{np.float32}}, {{np.int16}}, {{np.uint16}}, found {dtype}."
        )

    dims_2d = ("y", "x")
    coords = {"y": input.coords["y"], "x": input.coords["x"]}
    result = xr.Dataset(
        {
            name: xr.DataArray(data=gm_data[:, :, i], dims=dims_2d, coords=coords)
            for i, name in enumerate(band_names)
        },
        coords=coords,
        attrs=input.attrs,
    )

    result["emad"] = xr.DataArray(
        data=mads[:, :, 0], dims=dims_2d, coords=result.coords
    )
    result["smad"] = xr.DataArray(
        data=mads[:, :, 1], dims=dims_2d, coords=result.coords
    )
    result["bcmad"] = xr.DataArray(
        data=mads[:, :, 2], dims=dims_2d, coords=result.coords
    )
    result["count"] = xr.DataArray(data=count_good, dims=dims_2d, coords=result.coords)

    # This is required to ensure that nodata is set per-band
    for band_name in result.data_vars:
        band = result[band_name]
        if band_name in ["emad", "smad", "bcmad"]:
            band.attrs = {"nodata": np.nan}
        elif band_name == "count":
            band.attrs = {"nodata": 9999}
        else:
            band.attrs = {"nodata": nodata}

    return result


def geomedian_with_mads(
    src: xr.Dataset | xr.DataArray,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float | None = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: tuple[int, int] = (100, 100),
    is_float: bool = True,  # TODO: Infer if possible
    nodata: float | None = None,
) -> xr.Dataset:
    """Compute Geomedian on Dask backed Dataset.

    Args:
        src (xr.Dataset or xr.DataArray): Input data, bands can be either float or
            integer with nodata values to indicate gaps in data.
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
            raise ValueError("Input dataset must have a 'time' or 'spec' dimension")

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
