"""Read the B1 execution pins from PREREG and describe the fixed jobs."""
from pathlib import Path
import hashlib
import json

import numpy as np

from chatcarlo.gpu import free, physics_sets, therapy_bundle
from docs.validation.gpu.b.b0.worker import load_inputs
from docs.validation.gpu.g5 import a4u_h4_gate as h4
from . import adapt, regions


PREREG = Path(__file__).with_name('PREREG.md')
BATCHES = 100
TIMING_HISTORIES = 100_000
T4_JOBS = ('p7', 'axis_60', 'mixed_60_t4', 'mixed_4000_t4')
CPU_JOBS = ('mixed_60_cpu', 'mixed_4000_cpu')
JOBS = T4_JOBS + CPU_JOBS


def read(path=PREREG):
    return json.loads(path.read_text().split('```json\n', 1)[1].split('\n```', 1)[0])


def geometry(job):
    if job == 'p7':
        return free.slab(), adapt.P7_GRID, 4000
    if job == 'axis_60':
        return free.slab(), adapt.AXIS_GRID, 60
    return free.mixed(), free.scoring_grid(), int(job.split('_')[1])


def describe_geometry(job):
    scene, grid, _ = geometry(job)
    return dict(grid=grid.pack().tolist(), solids=scene.solids.tolist(), source=scene.source.tolist(),
                density=scene.rho.tolist(), background=scene.background)


def load_bundle(bundle, reg):
    if therapy_bundle.sha(bundle / 'manifest.json') != reg['bundle_manifest_sha256']:
        raise ValueError('B1 therapy bundle manifest SHA256 mismatch')
    materials, spectra, _ = load_inputs(bundle)
    for energy, arrays in spectra.items():
        if h4.array_hash(arrays['edges'], arrays['cum']) != reg['spectra'][str(energy)]:
            raise ValueError(f'B1 spectrum SHA256 mismatch: {energy}')
    return materials, spectra


def condition(job, reg, phase):
    if job not in JOBS or phase not in ('fake', 'timing', 'main'):
        raise ValueError('invalid B1 job or phase')
    _, _, energy = geometry(job)
    geom = describe_geometry(job)
    if geom != reg['geometry'][job if job in ('p7', 'axis_60') else 'mixed']:
        raise ValueError('B1 geometry registration mismatch')
    if reg['physics_set'] != physics_sets.declaration(specialization=physics_sets.ELECTRON):
        raise ValueError('B1 physics declaration mismatch')
    backend = 'cpu' if job in CPU_JOBS else 'cuda'
    entry = 'cpu.cpp' if backend == 'cpu' else 'gpu.cu'
    source_sha = hashlib.sha256(free.source_text(entry).encode()).hexdigest()
    if source_sha != reg['native_sources'][entry]:
        raise ValueError('B1 expanded native source SHA256 mismatch')
    if phase == 'timing':
        if backend != 'cuda':
            raise ValueError('T4 timing requires a T4 job')
        n, batches, seed = TIMING_HISTORIES, 1, reg['jobs'][job]['timing_seed']
    elif phase == 'fake':
        n, batches, seed = BATCHES, BATCHES, reg['jobs'][job]['seed']
    else:
        n, batches, seed = reg['jobs'][job]['N'], BATCHES, reg['jobs'][job]['seed']
        if not isinstance(n, int) or n <= 0 or n % batches:
            raise ValueError(f'B1 production N requires a registered positive multiple of 100: {job}')
    return dict(job=job, phase=phase, backend=backend, N=n, batches=batches, seed=seed, method=2,
                geometry=geom, native_source_sha256=source_sha, spectrum_sha256=reg['spectra'][str(energy)],
                bundle_manifest_sha256=reg['bundle_manifest_sha256'], physics_set=reg['physics_set'],
                mask_registration=reg['masks'] if job.startswith('mixed_') else {})


def identities(cond):
    count = cond['N'] // cond['batches']
    fingerprint = h4.digest(cond)
    return [dict(condition_sha256=fingerprint, batch=i, start=i * count, count=count, seed=cond['seed'])
            for i in range(cond['batches'])]


def incident_energy(arrays):
    edges, cum = arrays['edges'], arrays['cum']
    return float(np.diff(cum, prepend=0) @ ((edges[:-1] + edges[1:]) * .5))


def verified_masks(reg):
    masks = regions.masks()
    if regions.mask_registration(masks) != reg['masks']:
        raise ValueError('B1 region mask SHA256 or count mismatch')
    return masks
