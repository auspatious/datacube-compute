"""Fast Rust-backed algorithms for processing satellite imagery."""

from importlib.metadata import PackageNotFoundError, version

from .geomad import geomedian_mads, geomedian_mads_numpy, geomedian_with_mads
from .percentiles import percentile

try:
    __version__ = version("datacube-compute")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = (
    "geomedian_mads",  # The main xarray/dask implementation
    "geomedian_mads_numpy",  # Probably not used much. Alternative to geomedian_mads
    "geomedian_with_mads",  # Deprecated and calls geomedian_mads
    "percentile",
)
