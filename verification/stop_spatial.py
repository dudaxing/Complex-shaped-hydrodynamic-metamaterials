"""Spatial R6 discrepancy model trained only on evidence preceding Stop.

The public adjust() call is for a non-reference, unmeasured paired velocity
difference in micrometres per second. No labels from the Stop run are read.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.fft import dctn
from reproduction import geometry
from .active_mac import SPATIAL, offsets
from .active_model import DATA, EPS, MESHES, ORDER, read

RIDGE = .125
LENGTH = 1.0  # pitches
INDEX = {s: i for i, s in enumerate(SPATIAL)}
HISTORICAL = ("bridge_outside_errors", "reserve_validation", "reserve_stress_pairs", "active_errors_transfer")


@dataclass(frozen=True)
class Example:
    source: str
    key: str
    predicted: float
    error: float
    archive: str
    tag: str

    @property
    def mode(self):
        return self.source.split("_", 1)[1]


@lru_cache(None)
def history():
    # Duplicates in later studies are the same layout, mesh, source and metric.
    unique = {}
    floor = {}
    for name in HISTORICAL:
        for q in read(DATA / (name + ".csv")):
            if q["variant"] == "inc" or q.get("model", "depth") != "depth":
                continue
            s = q["scenario"] if name != "bridge_outside_errors" else "minus2_background"
            d, m, j = q["device"], int(q["mesh"]), q["metric"]
            if name == "active_errors_transfer":
                a, b = float(q["predicted"]), float(q["direct"])
            else:
                a, b = float(q["est_delta"]), float(q["delta"])
            if s not in INDEX:
                # The sign-robust scale uses only older, non-spatial Reserve data.
                if name.startswith("reserve_"):
                    floor.setdefault((d, m, j), []).append(b - a)
                continue
            point = Example(s, q["key"], a, b - a, name, q["variant"])
            key = d, m, j, s, q["key"]
            if key in unique:
                old = unique[key]
                if max(abs(old.predicted-a), abs(old.error-point.error)) > 1.e-9:
                    raise ValueError("Incompatible duplicate paired responses")
            else:
                unique[key] = point

    samples = {}
    scales = {}
    for (d, m, j, s, key), point in sorted(unique.items()):
        samples.setdefault((d, m, j), []).append(point)
    for key, errors in floor.items():
        amplitude = max(map(abs, errors)) / 2
        scales[key] = np.array([max(amplitude, -min(errors)), max(amplitude, max(errors))])
    if len(unique) != 840 or len(scales) != 24 or set(samples) != set(scales):
        raise ValueError("Changed historical spatial archive")
    return {k: tuple(v) for k, v in samples.items()}, scales


@lru_cache(None)
def map_kernel(device, model="spatial"):
    """PSD kernel from cell maps. 'white' turns off inter-cell covariance."""
    if model not in ("spatial", "white", "constant"):
        raise ValueError(model)
    if model == "constant":
        return np.ones((len(SPATIAL), len(SPATIAL)))
    u = np.stack([offsets(device, s) / 2.0 for s in SPATIAL])
    regions = geometry.device_region_masks(*geometry.unit_centroids_mm(), device)
    if not np.all(np.sum(regions, axis=0) == 1):
        raise ValueError("Invalid spatial partition")
    freq = 2 * (1 - np.cos(np.arange(50) * np.pi / 50))
    c = .5 + .5 / (1 + LENGTH**2 * np.add.outer(freq, freq))**2
    if model == "white":
        c.fill(1.)
    gram = np.zeros((len(u), len(u)))
    energy = np.zeros(len(u))
    for region in regions:
        # Region masks precede the Neumann filter. No periodic wrap at the wall.
        a = (u * region) / math.sqrt(3 * np.sum(region))
        energy += np.sum(a**2, axis=(1, 2))
        z = (dctn(a, axes=(1, 2), norm="ortho") * np.sqrt(c)).reshape(len(u), -1)
        gram += z @ z.T
    return .5 * gram + .375 * gram**2 + .125 * np.outer(energy, energy)


class Regression:
    def __init__(self, kernel, points):
        self.kernel = kernel
        self.ids = np.array([INDEX[q.source] for q in points], int)
        self.p = np.array([q.predicted for q in points], float)
        e = np.array([q.error for q in points], float)
        count = Counter(self.ids)
        # Each signed map contributes one unit of total residual weight.
        K = kernel[np.ix_(self.ids, self.ids)] / (1 + (np.subtract.outer(self.p, self.p) / EPS)**2)
        regularizer = RIDGE * np.array([count[i] for i in self.ids])
        self.precision = np.linalg.inv(K + np.diag(regularizer))
        self.alpha = self.precision @ e

    def predict(self, source, delta):
        idx = INDEX[source]
        r = self.kernel[idx, self.ids] / (1 + ((delta-self.p) / EPS)**2)
        power = self.kernel[idx, idx] - r @ self.precision @ r
        if power < -1.e-10:
            raise ArithmeticError("Invalid regularized power")
        return float(r @ self.alpha), math.sqrt(1 + max(0., power))


def fit(device, points, base, model="spatial"):
    """Envelope from folds omitting both signs of every spatial mode."""
    k = map_kernel(device, model)
    width = base.copy()
    for mode in sorted({q.mode for q in points}):
        train = [q for q in points if q.mode != mode]
        reg = Regression(k, train)
        for q in points:
            if q.mode == mode:
                shift, scale = reg.predict(q.source, q.predicted)
                r = (q.error-shift) / scale
                width = np.maximum(width, [-r, r])
    return Regression(k, points), width


@lru_cache(None)
def production(device, mesh, metric):
    samples, base = history()
    key = device, mesh, metric
    return fit(device, samples[key], base[key])


def adjust(device, mesh, scenario, metric, delta):
    """Return (paired forecast, lower radius, upper radius) in micrometres/s.

    Caller handles the incumbent identity, already measured cases and control-
    anchored predictions separately. A scalar correction is not a field update.
    """
    if (device not in ORDER or mesh not in MESHES or scenario not in INDEX
            or metric not in ("L", "F") or not math.isfinite(delta)):
        raise ValueError("Expected one finite non-reference spatial prediction")
    reg, width = production(device, mesh, metric)
    drift, amplitude = reg.predict(scenario, float(delta))
    lo, hi = width * amplitude
    return float(delta + drift), float(lo), float(hi)
