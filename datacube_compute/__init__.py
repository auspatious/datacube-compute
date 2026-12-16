"""Fast Rust-backed algorithms for processing satellite imagery."""

import warnings
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version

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

# Default nodata per dtype, following common remote sensing conventions.
_DEFAULT_NODATA = {
    np.dtype("float32"): np.nan,
    np.dtype("int16"): -999,  # ODC/DEA ARD
    np.dtype("uint16"): 0,  # Landsat Collection 2, Sentinel-2 L2A
}


def geomedian(
    in_array: np.ndarray,
    *,  # All following arguments must be specified as keyword arguments
    maxiters: int = 1000,
    eps: float = 1e-6,
    num_threads: int = 1,
    scale: float = 1.0,
    offset: float = 0.0,
    nodata: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the geomedian of a 4D array (y, x, band, time).

    Args:
        in_array (np.ndarray): Input array with shape (y, x, band, time).
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        num_threads (int, optional): Number of threads to use. Default is 1.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.0.
        offset (float, optional): Offset for integer arrays. Default is 0.0.
        nodata (int, optional): Nodata value for integer arrays. Default is -999
            for int16 and 0 for uint16. Ignored for float32, where nodata is NaN.

    Returns:
        tuple[np.ndarray, np.ndarray]: Geomedian with shape (y, x, band) and
            MADs (emad, smad, bcmad) with shape (y, x, 3).

    Raises:
        ValueError: If input array does not have 4 dimensions.
        TypeError: If input dtype is not supported.

    """
    if len(in_array.shape) != 4:
        raise ValueError(
            "in_array: expected array to have 4 dimensions in format"
            f"(y, x, band, time), found {len(in_array.shape)} dimensions."
        )

    if in_array.dtype == np.float32:
        # TODO: Handle non-NaN nodata
        return _geomedian(in_array, maxiters, eps, num_threads, scale, offset)
    if nodata is None:
        nodata = _DEFAULT_NODATA.get(in_array.dtype)

    if in_array.dtype == np.int16:
        return _geomedian_int16(
            in_array, maxiters, eps, num_threads, nodata, scale, offset
        )
    if in_array.dtype == np.uint16:
        return _geomedian_uint16(
            in_array, maxiters, eps, num_threads, nodata, scale, offset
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
) -> xr.Dataset:
    """Process an xarray Dataset chunk to compute geomedian and MADS statistics.

    Args:
        input (xr.Dataset): Input dataset chunk.
        nodata (int or float, optional): Nodata value. If None, will be inferred
            from input attributes, else the dtype default (NaN for float32, -999
            for int16, 0 for uint16). Warns if it differs from the attributes.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.
        offset (float, optional): Offset for integer arrays. Default is 0.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        num_threads (int, optional): Number of threads to use. Default is 1.
        dim (str, optional): Name of the time/spec dimension. Default is "time".

    Returns:
        xr.Dataset: Dataset containing geomedian, emad, smad, bcmad, and count
            arrays.

    Raises:
        ValueError: If multiple nodata values are found in input data variables.

    """
    band_names = list(input.data_vars)
    if not band_names:
        raise ValueError("Input dataset must contain at least one data variable.")

    band_arrays = [input[name].transpose(dim, "y", "x").data for name in band_names]
    dtype = band_arrays[0].dtype

    if dtype not in _DEFAULT_NODATA:
        raise TypeError(
            "input: expected dtype to be one of "
            f"{{np.float32}}, {{np.int16}}, {{np.uint16}}, found {dtype}."
        )

    data_nodata = input.attrs.get("nodata")  # From dataset attributes
    if data_nodata is None:  # Try (agreeing) band attributes
        nodata_vals = {dv.attrs.get("nodata") for dv in input.data_vars.values()}
        if len({str(v) for v in nodata_vals}) > 1:  # str() because NaN != NaN
            raise ValueError(
                "Data arrays have more than 1 nodata value across them", nodata_vals
            )
        data_nodata = nodata_vals.pop()

    if nodata is None:  # No input parameter, use the data's
        nodata = data_nodata
    elif data_nodata is not None and not np.array_equal(
        nodata, data_nodata, equal_nan=True
    ):
        warnings.warn(
            f"nodata={nodata!r} differs from the data's nodata={data_nodata!r}; "
            "using the input parameter.",
            stacklevel=2,
        )

    if nodata is None:  # Still None, fallback to the dtype default
        nodata = _DEFAULT_NODATA[dtype]

    if dtype == np.float32:
        gm_data, mads, count_good = _geomedian_bands(
            band_arrays, maxiters, eps, num_threads, scale, offset
        )
    elif dtype == np.int16:
        gm_data, mads, count_good = _geomedian_bands_int16(
            band_arrays, maxiters, eps, num_threads, int(nodata), scale, offset
        )
    else:  # uint16
        gm_data, mads, count_good = _geomedian_bands_uint16(
            band_arrays, maxiters, eps, num_threads, int(nodata), scale, offset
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
            algorithm. Default is 1e-4 for float data and 0.1 for integer data.
        maxiters (int, optional): Maximum number of iterations done per output
            pixel. Default is 1000.
        num_threads (int, optional): Configure internal concurrency of the
            Geomedian computation. Default is 1.
        work_chunks (tuple of int, optional): Default is (100, 100), only
            applicable when input is Dataset.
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

    if eps is None:
        # Check the dtype of the first data variable
        is_float = np.issubdtype(next(iter(src.dtypes.values())), np.floating)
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
            "nodata": nodata,
        },
    )
