"""Signed distances to perturbed pillar outlines in units of the lattice pitch.

The geometry model applies a uniform in-plane scale about the cell centre,
then a signed normal offset, then opening by a disk. Opening removes convex
corners or narrow projections. It does not fill concave recesses as closing
would. This model leaves the lattice, pillar height and orientation unchanged.
"""
from dataclasses import dataclass, field
from math import cos, isfinite, sin
from operator import index

import numpy as np
import shapely as shp


_QUAD = 48
_TOL = 1.e-12


def _valid(poly, stage):
    if (poly.geom_type != "Polygon" or poly.is_empty or not poly.is_valid
            or poly.interiors or not poly.area > 0):
        raise ValueError(f"Expected one solid, nonempty pillar without holes after {stage}")
    return poly


def _signed_distance(poly, x, y):
    """Nearest point on the entire boundary, including edge interiors.

    Consecutive edges share an STRtree entry to amortize index overhead.
    Overlap of the last group is harmless, as only the minimum is used.
    """
    coords = shp.get_coordinates(poly)
    n = len(coords)-1
    width = min(8, n)
    starts = np.minimum(np.arange(0, n, width), n-width)
    chunks = coords[starts[:, None]+np.arange(width+1)]
    tree = shp.STRtree(shp.linestrings(chunks))
    points = shp.points(x.ravel(), y.ravel())
    ids, distances = tree.query_nearest(points, return_distance=True, all_matches=False)
    out = np.full(x.size, np.nan)
    out[ids[0]] = distances
    out = out.reshape(x.shape)
    return np.where(shp.contains_xy(poly, x, y), -out, out)


@dataclass(frozen=True, eq=False)
class ProcessWall:
    """A geometry adapter for limit_wall.tile and port_operator.distances.

    Length inputs bias_um and radius_um are in micrometres. Positive bias
    adds material. Positive shrink scales each local coordinate by 1-shrink
    with pitch held fixed. The zero-error case preserves the selected source
    polygon, without an additional fit or simplification. Use samples=2880
    for the same source discretization as the 40 mm partner CAD exporter.
    """

    micro: object
    bias_um: float = 0.
    radius_um: float = 0.
    shrink: float = 0.
    pitch_um: float = 800.
    samples: int = 720
    _cache: dict = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self):
        if (not all(map(isfinite, (self.bias_um, self.radius_um, self.shrink, self.pitch_um)))
                or self.pitch_um <= 0 or self.radius_um < 0 or self.shrink >= 1
                or index(self.samples) < 8):
            raise ValueError("Invalid process dimensions or contour resolution")

    def polygon(self, kind, p):
        """Local, unrotated Shapely polygon in pitch units, interned per wall."""
        kind = index(kind)
        params = np.asarray(p, dtype=float)
        if (kind not in range(6) or params.ndim != 1 or len(params) < (3, 3, 3, 4, 4, 9)[kind]
                or not np.isfinite(params).all() or np.min(params[:2]) <= 0):
            raise ValueError("Invalid pillar type or parameters")
        key = (kind, params[:2].tobytes(), params[3:].tobytes())
        if key in self._cache:
            return self._cache[key]
        xy = self.micro.shape_local_polygon(kind, params, n_pts=self.samples)
        poly = _valid(shp.Polygon(xy*(1.-self.shrink)), "source scaling")
        b, r = self.bias_um/self.pitch_um, self.radius_um/self.pitch_um
        if b:
            poly = _valid(poly.buffer(b, quad_segs=_QUAD), "normal offset")
        if r:
            # Require a positive-area, connected core. A degenerate point
            # or line may survive exact closed-disk erosion, but lies outside
            # the process perturbations admitted for the flow calculation.
            core = _valid(poly.buffer(-r, quad_segs=_QUAD), "opening erosion")
            poly = _valid(core.buffer(r, quad_segs=_QUAD), "opening dilation")
        if len(self._cache) >= 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = poly
        return poly

    def shape_local_polygon(self, kind, p, n_pts=80):
        """Vertices without a repeated endpoint. Legacy n_pts never coarsens the CAD wall."""
        return shp.get_coordinates(self.polygon(kind, p))[:-1]

    def eval_shape_sdf_world(self, x, y, cx, cy, kind, p, poly=None):
        """Euclidean signed distance in pitch units, negative inside the pillar."""
        x, y = np.broadcast_arrays(np.asarray(x, float)-cx, np.asarray(y, float)-cy)
        c, s = cos(p[2]), sin(p[2])
        u, v = c*x+s*y, c*y-s*x
        if poly is None:
            geometry = self.polygon(kind, p)
        else:
            geometry = poly if isinstance(poly, shp.Polygon) else shp.Polygon(poly)
            _valid(geometry, "provided local profile")
        d = _signed_distance(geometry, u, v)
        return np.where(np.abs(d) <= _TOL, 0., d)
