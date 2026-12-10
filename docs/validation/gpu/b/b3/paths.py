"""Validation-only construction of a five-density free scene."""
from copy import copy

import numpy as np

from chatcarlo.gpu import free, therapy_inputs
from . import air_bundle

SEED = 20261210
METHOD = 2
THERAPY = therapy_inputs.DEFAULT_BUNDLE
AIR = 4
WATER = 0


def inputs(cache=air_bundle.CACHE, therapy=THERAPY):
    materials, arrays, _, _, _ = therapy_inputs.load(therapy, 'mohan4')
    air, d, _ = air_bundle.load(cache/'air_bundle')
    hashes = dict(therapy=air_bundle.sha(therapy/'manifest.json'),
                  air=air_bundle.sha(cache/'air_bundle/manifest.json'))
    return materials, air, d['density_g_cm3'], arrays, hashes


def five_density(scene, density, *, background=False):
    result = copy(scene)
    result.solids = scene.solids.copy()
    result.rho = np.r_[scene.rho, density]
    if background:
        result.solids[0, 8] = AIR
        result.background = AIR
    return result


def box_scene(half, source, objects=(), density=1.):
    world = free.Solid('box', (0., 0., 0.), half, 'water', density)
    return free.Scene(world, objects, 'water', density, source)


def interface(density, thickness, *, width=1., span=5.):
    water = free.Solid('box', (0., 0., -thickness/2), (span, span, thickness/2), 'water', 1.)
    scene = box_scene((span, span, span), (0., 0., -100., 1., width, width, 100.), (water,))
    grid = free.Grid((-span,)*3, span, (2, 2, 2))
    return five_density(scene, density, background=True), grid


def mono(arrays, energy):
    return {**arrays, 'edges': np.array([energy, energy]), 'cum': np.array([1.])}


def healthy(out):
    counts = out['counts']
    ledger = out['ledger']
    recomputed = ledger[:, 0]-ledger[:, 1]-ledger[:, 2]-ledger[:, 3]-ledger[:, 4]
    residual = np.maximum(abs(ledger[:, 6]), abs(recomputed))
    return dict(failures=int(np.count_nonzero(counts[:, 2])),
                overflow=int(np.count_nonzero(counts[:, 1] > free.TRACE_CAPACITY)),
                max_residual_MeV=float(residual.max()) if np.isfinite(residual).all() else None)


def passed(health):
    residual = health['max_residual_MeV']
    return not (health['failures'] or health['overflow']) and residual is not None and residual <= 1e-12
