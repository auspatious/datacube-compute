"""Fast Rust-backed algorithms for processing satellite imagery."""

import warnings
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

# Default nodata per dtype, following common remote sensing conventions.
_DEFAULT_NODATA = {
    np.dtype("float32"): np.nan,
    np.dtype("int16"): -999,  # ODC/DEA ARD
    np.dtype("uint16"): 0,  # Landsat Collection 2, Sentinel-2 L2A
}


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
              Default is NaN for float32, -999 for int16 and 0 for uint16
              (for float32, nodata is always NaN).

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

    if in_array.dtype not in _DEFAULT_NODATA:
        raise TypeError(
            "in_array: expected dtype to be one of "
            f"{{np.float32}}, {{np.int16}}, {{np.uint16}}, found {in_array.dtype}."
        )

    nodata = (
        _DEFAULT_NODATA[in_array.dtype]
        if kwargs.get("nodata") is None
        else kwargs["nodata"]
    )

    if in_array.dtype == np.float32:
        return _geomedian(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            kwargs["scale"],
            kwargs["offset"],
        )
    if in_array.dtype == np.int16:
        return _geomedian_int16(
            in_array,
            kwargs["maxiters"],
            kwargs["eps"],
            kwargs["num_threads"],
            nodata,
            kwargs["scale"],
            kwargs["offset"],
        )
    return _geomedian_uint16(
        in_array,
        kwargs["maxiters"],
        kwargs["eps"],
        kwargs["num_threads"],
        nodata,
        kwargs["scale"],
        kwargs["offset"],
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


def _normalize_nodata(value: Any) -> Any:
    """Coerce string nodata attributes (e.g. 'nan', '-999') to numeric values."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return value


def _is_nan(value: Any) -> bool:
    """Return True if value is a NaN scalar, False for non-numeric or non-NaN."""
    try:
        return bool(np.isnan(value))
    except TypeError:
        return False


def _nodata_equal(a: Any, b: Any) -> bool:
    """Compare two nodata values safely, treating NaN == NaN."""
    if _is_nan(a) and _is_nan(b):
        return True
    if _is_nan(a) or _is_nan(b):
        return False
    return bool(a == b)


def _unique_nodata(values: Iterable[Any]) -> list[Any]:
    """Deduplicate normalized nodata values preserving order."""
    unique: list[Any] = []
    for raw in values:
        val = _normalize_nodata(raw)
        if not any(_nodata_equal(val, existing) for existing in unique):
            unique.append(val)
    return unique


def _warn_deprecated_is_float(is_float: bool | None, *, stacklevel: int = 3) -> None:
    """Warn when the deprecated is_float parameter is supplied."""
    if is_float is not None:
        warnings.warn(
            "The 'is_float' parameter is deprecated and ignored; data type is "
            "inferred from the input. It will be removed in a future release.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


def _validate_dataset_dtype(ds: xr.Dataset) -> np.dtype:
    """Validate dataset has bands with a supported dtype and return that dtype."""
    band_names = list(ds.data_vars)
    if not band_names:
        raise ValueError("Input dataset must contain at least one data variable.")
    dtype = ds[band_names[0]].dtype
    if dtype not in _DEFAULT_NODATA:
        raise TypeError(
            "input: expected dtype to be one of "
            f"{{np.float32}}, {{np.int16}}, {{np.uint16}}, found {dtype}."
        )
    return dtype


def _resolve_nodata(
    ds: xr.Dataset,
    dtype: np.dtype,
    nodata: float | None,
    *,
    stacklevel: int = 3,
) -> Any:
    """Resolve the effective nodata value from explicit arg, attrs, or dtype default."""
    ds_nodata = _normalize_nodata(ds.attrs.get("nodata"))
    attr_values = (
        [ds_nodata]
        if ds_nodata is not None
        else _unique_nodata(dv.attrs.get("nodata") for dv in ds.data_vars.values())
    )

    if nodata is None:
        if len(attr_values) > 1:
            raise ValueError(
                "Data arrays have more than 1 nodata value across them",
                attr_values,
            )
        resolved = (
            attr_values[0] if attr_values[0] is not None else _DEFAULT_NODATA[dtype]
        )
    else:
        resolved = _normalize_nodata(nodata)
        # Skip mismatch warning if float32 will ignore this non-NaN value anyway.
        if not (dtype == np.float32 and not _is_nan(resolved)):
            non_null = [v for v in attr_values if v is not None]
            if len(non_null) > 1 or (
                len(non_null) == 1 and not _nodata_equal(resolved, non_null[0])
            ):
                existing = non_null[0] if len(non_null) == 1 else non_null
                warnings.warn(
                    f"nodata={nodata!r} differs from the data's "
                    f"nodata={existing!r}; using the input parameter.",
                    stacklevel=stacklevel,
                )

    if dtype == np.float32 and not _is_nan(resolved):
        warnings.warn(
            f"float32 inputs always use NaN as nodata; ignoring nodata={resolved!r} "
            "and using NaN.",
            stacklevel=stacklevel,
        )
        resolved = np.nan

    return resolved


def _geomedian_block(
    input: xr.Dataset,
    nodata: float,
    scale: float,
    offset: float,
    eps: float,
    maxiters: int,
    num_threads: int,
    dim: str,
) -> xr.Dataset:
    """Compute geomedian and MADS on a single chunk with resolved nodata."""
    band_names = list(input.data_vars)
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
    else:  # uint16
        gm_data, mads, count_good = _geomedian_bands_uint16(
            band_arrays, maxiters, eps, num_threads, int(nodata), scale, offset
        )

    dims_2d = ("y", "x")
    coords = {"y": input.coords["y"], "x": input.coords["x"]}
    result_attrs = dict(input.attrs)
    if "nodata" in result_attrs:
        result_attrs["nodata"] = nodata

    data_vars = {
        name: xr.DataArray(
            data=gm_data[:, :, i],
            dims=dims_2d,
            coords=coords,
            attrs={"nodata": nodata},
        )
        for i, name in enumerate(band_names)
    }
    for i, name in enumerate(("emad", "smad", "bcmad")):
        data_vars[name] = xr.DataArray(
            data=mads[:, :, i],
            dims=dims_2d,
            coords=coords,
            attrs={"nodata": np.nan},
        )
    data_vars["count"] = xr.DataArray(
        data=count_good,
        dims=dims_2d,
        coords=coords,
        attrs={"nodata": 9999},
    )

    return xr.Dataset(data_vars, coords=coords, attrs=result_attrs)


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
    is_float: bool | None = None,  # TODO(2027-12): remove deprecated is_float parameter
) -> xr.Dataset:
    """Process an xarray Dataset chunk to compute geomedian and MADS statistics.

    Args:
        input (xr.Dataset): Input dataset chunk.
        nodata (int or float, optional): Nodata value. If None, will be inferred
            from input attributes, else the dtype default (NaN for float32, -999
            for int16, 0 for uint16). Warns if it differs from the attributes.
            For float32 inputs, nodata is always NaN.
        scale (float, optional): Scaling factor for integer arrays. Default is 1.
        offset (float, optional): Offset for integer arrays. Default is 0.
        eps (float, optional): Convergence threshold. Default is 1e-6.
        maxiters (int, optional): Maximum number of iterations. Default is 1000.
        num_threads (int, optional): Number of threads to use. Default is 1.
        dim (str, optional): Name of the time/spec dimension. Default is "time".
        is_float (bool, optional): Deprecated and ignored; data type is inferred
            from the input.

    Returns:
        xr.Dataset: Dataset containing geomedian, emad, smad, bcmad, and count
            arrays.

    Raises:
        ValueError: If input has no data variables, or multiple nodata values are
            found in input data variables when nodata is None.
        TypeError: If input dtype is not float32, int16, or uint16.

    """
    _warn_deprecated_is_float(is_float, stacklevel=3)
    dtype = _validate_dataset_dtype(input)
    resolved_nodata = _resolve_nodata(input, dtype, nodata, stacklevel=3)
    return _geomedian_block(
        input, resolved_nodata, scale, offset, eps, maxiters, num_threads, dim
    )


def geomedian_with_mads(
    src: xr.Dataset | xr.DataArray,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float | None = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: tuple[int, int] = (100, 100),
    is_float: bool | None = None,  # TODO(2027-12): remove deprecated is_float parameter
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
        is_float (bool, optional): Deprecated and ignored; data type is inferred
            from the input.
        nodata (int or float, optional): Nodata value. If None, will be inferred
            from input attributes, else the dtype default (NaN for float32, -999
            for int16, 0 for uint16). Warns if it differs from the attributes.
            For float32 inputs, nodata is always NaN.

    Returns:
        xr.Dataset: Geomedian and associated statistics as a Dataset.

    """
    _warn_deprecated_is_float(is_float, stacklevel=3)

    ny, nx = work_chunks

    dim = "time"
    if dim not in src.dims:
        if "spec" in src.dims:
            dim = "spec"
        else:
            raise ValueError("Input dataset must have a 'time' or 'spec' dimension")

    dtype = _validate_dataset_dtype(src)
    resolved_nodata = _resolve_nodata(src, dtype, nodata, stacklevel=3)
    chunked = src.chunk({"y": ny, "x": nx, dim: -1})

    if eps is None:
        eps = 1e-4 if np.issubdtype(dtype, np.floating) else 0.1

    return chunked.map_blocks(
        _geomedian_block,
        kwargs={
            "nodata": resolved_nodata,
            "scale": scale,
            "offset": offset,
            "eps": eps,
            "maxiters": maxiters,
            "num_threads": num_threads,
            "dim": dim,
        },
    )
