"""Fast Rust-backed algorithms for processing satellite imagery."""

from importlib.metadata import PackageNotFoundError, version

from .geomad import geomedian, geomedian_block_processor, geomedian_with_mads
from .percentiles import percentile

try:
    __version__ = version("datacube-compute")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = (
    "geomedian",
    "geomedian_block_processor",
    "geomedian_with_mads",
    "percentile",
)
