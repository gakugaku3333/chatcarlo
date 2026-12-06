"""Build the sealed diagnostic totals and elemental weights using the CPU twin."""
import ctypes
from functools import lru_cache
import tempfile

import numpy as np

from . import core

VERSION = 1
BINS = 4096


def elements(arrays, material):
    """Views of (energy grid, cross sections, weight) in the A4u photon blob."""
    data = arrays['data']
    base = arrays['offsets'][20]
    start = base + int(data[base + material])
    for i in range(int(data[start])):
        header = data[start + 2 + 17*i:start + 2 + 17*(i+1)]
        n = int(header[2])
        fields = [data[start + int(j):start + int(j) + n] for j in header[4:8]]
        yield fields[0], fields[1:], header[1]


@lru_cache(maxsize=1)
def _reference():
    with tempfile.TemporaryDirectory(prefix='chatcarlo-c3-build-') as build:
        path = core.cpu_library(build, ('-DP5_RNG_PHILOX',))
        lib = ctypes.CDLL(str(path))
    fn = lib.c3_reference_probe
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                   ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    return fn


def flag_intervals(log_energy, totals, weights):
    width = np.diff(log_energy)
    with np.errstate(divide='ignore', invalid='ignore'):
        # The spread of log increments is B*h, where B is the slope spread.
        increments = np.diff(np.log(weights), axis=0)
        spread = np.ptp(increments, axis=2)
    curvature = np.any(spread**2 / 32 > 1e-6, axis=1)
    good = (np.isfinite(totals) & (totals > 0)).all(axis=1)
    good &= (np.isfinite(weights) & (weights > 0)).all(axis=(1, 2))
    return curvature, curvature | (width < 1e-6) | ~good[:-1] | ~good[1:]


def photon_totals_table(arrays, *, diagnostics=None):
    """Return NPZ fields. Material offsets are relative to the packed table."""
    probe = _reference()
    materials = []
    for m in range(int(arrays['nm'].item())):
        elemental = list(elements(arrays, m))
        energy = np.unique(np.concatenate(([5., 150.], *(e for e, _, _ in elemental))))
        energy = energy[(energy >= 5.) & (energy <= 150.)]
        logs = np.log(energy)
        ne = len(elemental)
        values = np.empty((len(energy), 3 + 3*ne))
        probe(arrays['data'].ctypes.data, arrays['offsets'].ctypes.data, m,
              energy.ctypes.data, len(energy), values.ctypes.data)
        curvature, flags = flag_intervals(logs, values[:, :3], values[:, 3:].reshape(-1, 3, ne))
        inv_width = BINS/(logs[-1] - logs[0])
        bins = logs[0] + np.arange(BINS)/inv_width
        index = np.clip(np.searchsorted(logs, bins, side='right') - 1, 0, len(logs) - 2)
        logged = np.log(np.where(np.isfinite(values) & (values > 0), values, 1.))
        materials.append(np.concatenate(([len(logs), BINS, logs[0], inv_width],
                                         logs, energy, index, flags,
                                         1/np.log(energy[1:]/energy[:-1]), logged.T.ravel())))
        if diagnostics is not None:
            width = np.diff(logs)
            diagnostics.append(dict(intervals=len(width), curvature=int(curvature.sum()),
                                    flagged=int(flags.sum()), log_width=float(width[flags].sum()),
                                    fraction=float(width[flags].sum()/width.sum())))
    return dict(table=np.concatenate(materials),
                offsets=np.cumsum([0, *(len(row) for row in materials[:-1])], dtype=np.int64),
                version=np.array(VERSION, dtype=np.int64))
