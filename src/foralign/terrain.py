"""Linear ground interpolation and nearest-grid terrain sampling."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import QhullError

from .geometry import Points

# A single 10M-cell float64 layer takes 80 MB. Interpolation and smoothing
# need several additional buffers, especially for irregular plot boundaries.
_MAX_CELLS = 10_000_000


@dataclass(frozen=True)
class Terrain:
    """Grid nodes cover both ends of each axis. Spacing is at most resolution."""

    origin: Points
    extent: Points
    spacing: Points
    elevation: Points

    @classmethod
    def from_ground(cls, ground: Points, resolution: float, sigma: float) -> "Terrain":
        """Fit a DTM to validated XYZ points. Sigma is measured in grid cells."""
        origin = ground[:, :2].min(axis=0)
        # Center the triangulation for projected coordinates (e.g. UTM).
        xy = ground[:, :2] - origin
        extent = xy.max(axis=0)
        if len(xy) < 3 or np.any(extent == 0):
            raise ValueError("The ground scan needs at least three non-collinear XY locations")
        with np.errstate(over="ignore"):
            steps = np.maximum(1, np.ceil(extent / resolution))
            if np.prod(steps + 1) > _MAX_CELLS:
                raise ValueError(
                    "DTM grid too large. Check metre units, increase cell size or crop the plot"
                )
        nx, ny = steps.astype(int)
        x = np.linspace(0, extent[0], nx + 1)
        y = np.linspace(0, extent[1], ny + 1)

        # Duplicate XY locations can carry different elevations. Use their mean
        # so that triangulation does not arbitrarily select the first return.
        nodes, inverse, counts = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
        # Interpolate local heights to keep a flat surface exactly flat even
        # after masked smoothing at the edge of a high-elevation plot.
        datum = ground[0, 2]
        z = np.bincount(inverse.ravel(), weights=ground[:, 2] - datum) / counts
        try:
            heights = griddata(nodes, z, (x[None, :], y[:, None]), method="linear")
        except QhullError as exc:
            raise ValueError(
                "The ground scan needs at least three non-collinear XY locations"
            ) from exc

        valid = np.isfinite(heights)
        if not valid.any():
            raise ValueError(
                "No DTM nodes within the ground footprint. Use a smaller resolution"
            )
        if sigma > 0:
            # Normalize only over observations inside the ground convex hull.
            # A conventional Gaussian blur spreads boundary NaNs into the plot.
            values = gaussian_filter(np.where(valid, heights, 0.0), sigma)
            support = gaussian_filter(valid.astype(float), sigma)
            np.divide(values, support, out=heights, where=valid)
        heights += datum
        return cls(origin, extent, extent / steps, heights)

    def sample(self, xy: Points) -> Points:
        """Return nearest-node elevations, masking cells without terrain support."""
        offsets = xy - self.origin
        inside = ((offsets >= 0) & (offsets <= self.extent)).all(axis=1)
        elevation = np.full(len(xy), np.nan)
        # As in the notebook, an exact midpoint selects the lower node.
        col, row = np.ceil(offsets[inside] / self.spacing - 0.5).astype(np.intp).T
        elevation[inside] = self.elevation[row, col]
        return elevation
