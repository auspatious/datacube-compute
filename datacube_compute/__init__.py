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



def _prepare_weights(
    weights, in_shape: Tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """Validate and normalize optional geomedian weights to a 3D float32 array."""
    if weights is None:
        return None

    w = np.asarray(weights, dtype=np.float32)

    if np.any(w < 0):
        raise ValueError("weights must be non-negative.")
    if np.any(np.isinf(w)):
        raise ValueError("weights must be finite (or NaN to exclude).")

    ny, nx, _, nt = in_shape
    if w.ndim == 1:
        if w.shape != (nt,):
            raise ValueError(
                f"weights: expected 1D shape ({nt},) matching time axis, found {w.shape}."
            )
        w = np.ascontiguousarray(np.broadcast_to(w[None, None, :], (ny, nx, nt)))
    elif w.ndim == 3:
        if w.shape != (ny, nx, nt):
            raise ValueError(
                f"weights: expected 3D shape ({ny}, {nx}, {nt}) matching (y, x, time), found {w.shape}."
            )
        w = np.ascontiguousarray(w, dtype=np.float32)
    else:
        raise ValueError(
            f"weights: expected 1D (time,) or 3D (y, x, time) array, found {w.ndim} dimensions."
        )

    return w


def geomedian(in_array, weights=None, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the geomedian of a 4D array (y, x, band, time).

    Args:
        in_array (np.ndarray): Input array with shape (y, x, band, time).
        weights (np.ndarray, optional): Optional non-negative float32 weights with shape
            (y, x, time) or (time,). Observations with weight <= 0 or NaN are excluded.
            Default is None (unweighted).
        **kwargs: Additional keyword arguments for geomedian computation.
            - num_threads (int, optional): Number of threads to use. Default is 1.
            - eps (float, optional): Convergence threshold. Default is 1e-6.
            - maxiters (int, optional): Maximum number of iterations. Default is 1000.
            - scale (float, optional): Scaling factor for integer arrays. Default is 1.0.
            - offset (float, optional): Offset for integer arrays. Default is 0.0.
            - nodata (int or float, optional): Nodata value for the array. Default depends on dtype.

    Returns:
        tuple[np.ndarray, np.ndarray]: Geomedian array with shape (y, x, band) and
            MADs array (emad, smad, bcmad) with shape (y, x, 3).

    Raises:
        ValueError: If input array does not have 4 dimensions, or weights are invalid.
        TypeError: If input dtype is not supported.
    """
    kwargs.setdefault("num_threads", 1)
    kwargs.setdefault("eps", 1e-6)
    kwargs.setdefault("maxiters", 1000)
    kwargs.setdefault("scale", 1.0)
    kwargs.setdefault("offset", 0.0)

    if len(in_array.shape) != 4:
        raise ValueError(
            (
                "in_array: expected array to have 4 dimensions in format"
                f"(y, x, band, time), found {len(in_array.shape)} dimensions."
            )
        )

    prepared_weights = _prepare_weights(weights, in_array.shape)

    if in_array.dtype == np.float32:
        kwargs.setdefault("nodata", np.nan)
        return _geomedian(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["scale"],
            kwargs["offset"],
            prepared_weights,
        )
    elif in_array.dtype == np.int16:
        kwargs.setdefault("nodata", -1)
        return _geomedian_int16(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["nodata"],
            kwargs["scale"],
            kwargs["offset"],
            prepared_weights,
        )
    elif in_array.dtype == np.uint16:
        kwargs.setdefault("nodata", 0)
        return _geomedian_uint16(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["nodata"],
            kwargs["scale"],
            kwargs["offset"],
            prepared_weights,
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
    is_float=True,
    weights=None,
) -> xr.Dataset:
    """
    Process a chunk of an xarray Dataset to compute the geomedian and MADS statistics.

    Args:
        input (xr.Dataset): Input dataset chunk.
        nodata (int or float, optional): Nodata value. If None, will be inferred from input attributes.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.
        offset (float, optional): Offset for integer arrays. Default is 0.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        num_threads (int, optional): Number of threads to use. Default is 1.
        dim (str, optional): Name of the time/spec dimension. Default is "time".
        is_float (bool, optional): If True, input is assumed to be float32, else integer. Default is True.
        weights (xr.DataArray, np.ndarray, or str, optional): Optional weights for each observation.
            May be an `xr.DataArray` with dims `(y, x, dim)` or `(dim,)`, a NumPy array, or the
            name of a data variable in `input`. Default is None.

    Returns:
        xr.Dataset: Dataset containing geomedian, emad, smad, bcmad, and count arrays.

    Raises:
        ValueError: If multiple nodata values are found in input data variables or weight dimensions are invalid.
    """
    if isinstance(weights, str):
        if weights not in input.data_vars:
            raise ValueError(f"Weight variable '{weights}' not found in dataset.")
        weights_da = input[weights]
        input = input.drop_vars(weights)
    else:
        weights_da = weights

    w_arr = None
    if weights_da is not None:
        if isinstance(weights_da, xr.DataArray):
            if weights_da.ndim == 1 and weights_da.dims == (dim,):
                w_arr = weights_da.data
            elif set(weights_da.dims) == {"y", "x", dim}:
                w_arr = weights_da.transpose("y", "x", dim).data
            else:
                raise ValueError(
                    f"weights DataArray must have dims ({dim},) or {{'y', 'x', {dim!r}}}, "
                    f"found {weights_da.dims}."
                )
        else:
            w_arr = np.asarray(weights_da)

    array = input.to_array(dim="band").transpose("y", "x", "band", dim)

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
        if is_float:
            nodata = np.nan
        else:
            nodata = 0

    gm_data, mads = geomedian(
        array.data,
        weights=w_arr,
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
        valid_mask = np.all(~np.isnan(array.data), axis=2)
    else:
        valid_mask = np.all(array.data != nodata, axis=2)

    if w_arr is not None:
        w_np = np.asarray(w_arr, dtype=np.float32)
        valid_mask = valid_mask & np.isfinite(w_np) & (w_np > 0)

    count_good = valid_mask.sum(axis=2)

    result["count"] = xr.DataArray(
        data=count_good, dims=dims[:2], coords=result.coords
    ).astype("uint16")

    # This is required to ensure that nodata is set per-band
    for band_name in result.data_vars:
        band = result[band_name]
        # Don't think these should all be nan
        if band_name in ["emad", "smad", "bcmad"]:
            band.attrs = dict(nodata=np.nan)
        elif band_name == "count":
            band.attrs = dict(nodata=9999)
        else:
            band.attrs = dict(nodata=nodata)

    return result


def _geomedian_block_processor_weighted(
    input: xr.Dataset,
    weights: xr.DataArray,
    **kwargs,
) -> xr.Dataset:
    """Block processor helper accepting chunked weights as a positional argument for xr.map_blocks."""
    return geomedian_block_processor(input, weights=weights, **kwargs)


def geomedian_with_mads(
    src: Union[xr.Dataset, xr.DataArray],
    scale: float = 1.0,
    offset: float = 0.0,
    eps: Optional[float] = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: Tuple[int, int] = (100, 100),
    is_float: bool = True,
    nodata: Optional[Union[int, float]] = None,
    weights: Optional[Union[xr.DataArray, str]] = None,
) -> xr.Dataset:
    """
    Compute Geomedian on Dask backed Dataset.

    Args:
        src (xr.Dataset or xr.DataArray): Input data, bands can be either float or integer with nodata values to indicate gaps in data.
        scale (float, optional): Only used when input contains integer values. Geomedian will run on scaled values `scale*X+offset`. Only affects internal computation, final result is scaled back to the original value range. Default is 1.0.
        offset (float, optional): See scale param above. Default is 0.0.
        eps (float, optional): Termination criteria passed on to geomedian algorithm. Default is None.
        maxiters (int, optional): Maximum number of iterations done per output pixel. Default is 1000.
        num_threads (int, optional): Configure internal concurrency of the Geomedian computation. Default is 1.
        work_chunks (tuple of int, optional): Default is (100, 100), only applicable when input is Dataset.
        is_float (bool, optional): If True, input is assumed to be float32, if False, input is integer. Default is True.
        nodata (int or float, optional): Nodata value to use, if not provided it will be taken from input attributes.
        weights (xr.DataArray or str, optional): Optional non-negative observation weights. May be an
            `xr.DataArray` with dims `(y, x, dim)` or `(dim,)`, or the name of a data variable in `src`
            (which will be removed from the output dataset). Observations with weight <= 0 or NaN are
            excluded from both the geomedian and weighted MADs. Default is None.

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

    if isinstance(weights, str):
        if not isinstance(src, xr.Dataset):
            raise ValueError("String weight name requires `src` to be an xr.Dataset.")
        if weights not in src.data_vars:
            raise ValueError(f"Weight variable '{weights}' not found in dataset.")
        weights_da = src[weights]
        src = src.drop_vars(weights)
        if not src.data_vars:
            raise ValueError(
                "Input dataset must contain at least one data variable besides weights."
            )
    else:
        weights_da = weights

    chunked = src.chunk({"y": ny, "x": nx, dim: -1})

    # Check the dtype of the first data variable
    is_float = next(iter(src.dtypes.values())) == "f"

    if eps is None:
        # Is it sensible having a float for an int array?
        eps = 1e-4 if is_float else 0.1

    block_kwargs = dict(
        scale=scale,
        offset=offset,
        eps=eps,
        maxiters=maxiters,
        num_threads=num_threads,
        dim=dim,
        is_float=is_float,
        nodata=nodata,
    )

    if weights_da is not None:
        if not isinstance(weights_da, xr.DataArray):
            raise ValueError(
                "weights must be an xr.DataArray or the name of a variable in src."
            )
        if weights_da.dims == (dim,):
            weights_chunked = weights_da.chunk({dim: -1})
        elif set(weights_da.dims) == {"y", "x", dim}:
            weights_chunked = weights_da.transpose("y", "x", dim).chunk(
                {"y": ny, "x": nx, dim: -1}
            )
        else:
            raise ValueError(
                f"weights DataArray must have dims ({dim},) or {{'y', 'x', {dim!r}}}, "
                f"found {weights_da.dims}."
            )
        _gm_with_mads = chunked.map_blocks(
            _geomedian_block_processor_weighted,
            args=(weights_chunked,),
            kwargs=block_kwargs,
        )
    else:
        _gm_with_mads = chunked.map_blocks(
            geomedian_block_processor,
            kwargs=block_kwargs,
        )

    return _gm_with_mads
