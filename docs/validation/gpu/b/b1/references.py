"""Start with the historical seals, then compare the execution registration."""
import json
from pathlib import Path

import numpy as np

from chatcarlo.gpu.therapy_bundle import sha
from docs.validation.gpu.g5 import a4u_h4_gate as h4, a4u_h5_gate as h5
from docs.validation.gpu.g5 import a4u_pdd_gate as pdd
from prototypes.mv_electron import analysis_p7


ROOT = Path(__file__).resolve().parents[5]
P7 = Path('docs/validation/mv/p7')
G5 = Path('docs/validation/gpu/g5')
MEMBERS = ('config.json', 'summary.json', 'result.npz')
P7_RUNS = {'main': (26_000_000, 20291823), 'pilot': (4_000_000, 20291803)}
LOCK = P7 / 'pilot_lock_C.json'


def read_json(path):
    return json.loads(path.read_text())


def read_pins(root):
    pins = {}
    for stage in P7_RUNS:
        folder = P7 / f'egs5/{stage}_egs_C'
        files = read_json(root / folder / 'p7_record.json')['files']
        pins.update({str(folder / name): files[name] for name in MEMBERS})
    a0 = read_json(root / G5 / 'a0_reference_hashes.json')['gates']
    pins[str(LOCK)], = (row['sha256'] for rows in a0.values() for row in rows
                       if row['path'] == str(LOCK))
    h5_record = read_json(root / G5 / 'a4u_h5.json')['cases']['60']['condition']['reference_files']
    folder = G5 / 'a4_run/egs5/h5_main_60kev'
    pins.update({str(folder / name): h5_record[f'main/{name}'] for name in MEMBERS})
    return pins


def verify_files(root, pins):
    for name, expected in pins.items():
        if sha(root / name) != expected:
            raise ValueError(f'sealed EGS5 reference SHA256 mismatch: {name}')


def load(registration, spectra, root=ROOT):
    pins = read_pins(root)
    verify_files(root, pins)
    if pins != registration['references']:
        raise ValueError('EGS5 execution registration SHA256 mismatch')
    source_hashes = {str(e): h4.array_hash(a['edges'], a['cum']) for e, a in spectra.items()}
    if source_hashes != registration['spectra']:
        raise ValueError('execution registration spectrum SHA256 mismatch')

    lock = read_json(root / LOCK)
    p7 = {}
    for stage, (n, seed) in P7_RUNS.items():
        folder = root / P7 / f'egs5/{stage}_egs_C'
        config = read_json(folder / 'config.json')
        if ((config['N'], config['seed']) != (n, seed)
                or config['spectrum_arrays_sha256'] != source_hashes['4000']):
            raise ValueError(f'P7 EGS5 {stage} identity or spectrum mismatch')
        with np.load(folder / 'result.npz', allow_pickle=False) as scores:
            if (int(scores['N']), int(scores['seed'])) != (n, seed):
                raise ValueError(f'P7 EGS5 {stage} result identity mismatch')
            p7[stage] = analysis_p7.dose(scores, lock['spec'])

    # H5's fixed-condition check also uses its original timing pilot.
    # Use the repository paths used by the existing H5 gate.
    h5_fixed = h5.read_reference(60)
    folder = G5 / 'a4_run/egs5/h5_main_60kev'
    for name in MEMBERS:
        if h5_fixed['files'][f'main/{name}'] != pins[str(folder / name)]:
            raise ValueError(f'H5 fixed reference SHA256 mismatch: {name}')
    if read_json(root / folder / 'config.json')['spectrum_arrays_sha256'] != source_hashes['60']:
        raise ValueError('H5 EGS5 spectrum mismatch')
    with np.load(root / folder / 'result.npz', allow_pickle=False) as scores:
        axis = scores['axis_coarse'] * h4.GY_PER_MEV_G / (h5_fixed['N'] / pdd.BATCHES)
    samples, meta = pdd.candidate_samples(axis, group=4)
    verify_files(root, pins)
    return dict(lock=lock, p7=p7, axis=dict(samples=samples, meta=meta, N=h5_fixed['N']))
