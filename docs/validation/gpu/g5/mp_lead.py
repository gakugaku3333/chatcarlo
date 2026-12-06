"""Mixed vs double on the lead-slab scene (docs/validation/gpu/g2/scene_lead_slab.yaml).

This scene used to fail the mixed applicability check: a dose-grid plane and the
lead face share z=-0.05 cm but float32 puts them 3 um apart. Since 2026-12-07 that
is a warning (user decision), so this measures what mixed precision changes there.

    python mp_lead.py prepare --out DIR   # locally: bundle + grid, copy chatcarlo
    python mp_lead.py run                 # on the T4: writes mp_lead.json
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SCENE = 'docs/validation/gpu/g2/scene_lead_slab.yaml'
RESOLUTION = 2.
N = 1_000_000          # histories per batch
SEEDS = {'double': list(range(7100, 7110)), 'mixed': list(range(7200, 7210))}
SMOKE = __import__('os').environ.get('MP_LEAD_SMOKE')   # local CPU smoke: double only, tiny n
if SMOKE:
    N, SEEDS = 2000, {'double': [1, 2], 'mixed': [3, 4]}


def prepare(out):
    root = HERE.parents[3]
    sys.path.insert(0, str(root))
    from chatcarlo.scene import load_scene
    from chatcarlo.gpu import bundle
    from chatcarlo.gpu.condition import grid_spec
    out.mkdir(parents=True)
    scene = load_scene(str(root/SCENE))
    bundle.create(scene, None, out/'bundle', g2_tally=True)
    spec = grid_spec(scene, None, RESOLUTION)
    (out/'grid.json').write_text(json.dumps(spec))
    shutil.copy2(__file__, out/'mp_lead.py')
    shutil.copytree(root/'chatcarlo', out/'chatcarlo',
                    ignore=shutil.ignore_patterns('__pycache__', '*.so', '*.dylib'))
    print(out, spec)


def run():
    from chatcarlo.gpu import bundle, core, g2_core
    from chatcarlo.gpu.source_host import sample_source_photons
    a, src, spec, settings, _ = bundle.load(HERE/'bundle')
    grid = g2_core.grid_from(json.loads((HERE/'grid.json').read_text()))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        core.mixed_precision_check(a, grid, a['detector'], src)
    report = dict(warnings=[str(w.message) for w in caught], histories_per_batch=N, seeds=SEEDS,
                  grid=dict(origin_cm=list(grid.origin_cm), shape=list(grid.shape), voxel_cm=grid.voxel_size_cm),
                  materials=list(settings['material_names']))
    rows = {}
    for p in ('double', 'mixed'):
        driver = g2_core.Core(a, 'cpu', grid=grid) if SMOKE else g2_core.Core(a, 'cuda', grid=grid, precision=p)
        rows[p] = []
        t0 = time.perf_counter()
        for seed in SEEDS[p]:
            o, d, e = sample_source_photons(src, N, np.random.default_rng(seed), spec)
            r = driver.run(o, d, e, seed=seed, fluorescence=settings['fluorescence'])
            r = r[0] if isinstance(r, tuple) else r
            k = np.asarray(r['kerma']).reshape(grid.shape).sum(axis=(0, 1))/N
            h = np.asarray(r['h10']).reshape(grid.shape).sum(axis=(0, 1))/N
            rows[p].append(dict(kerma=k.tolist(), h10=h.tolist(),
                                deposits=(np.asarray(r['deposits'])/N).tolist(),
                                endings=(np.asarray(r['endings'])/N).tolist()))
        report[p+'_seconds'] = time.perf_counter()-t0
    def compare(key):
        x = np.array([b[key] for b in rows['double']]); y = np.array([b[key] for b in rows['mixed']])
        mx, my = x.mean(0), y.mean(0)
        sem = np.hypot(x.std(0, ddof=1), y.std(0, ddof=1))/np.sqrt(len(x))
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(sem > 0, (my-mx)/sem, 0.)
            rel = np.where(mx != 0, my/mx-1, 0.)
        return dict(double=mx.tolist(), mixed=my.tolist(), sem=sem.tolist(), z=z.tolist(), relative_difference=rel.tolist())
    report['compare'] = {k: compare(k) for k in ('kerma', 'h10', 'deposits', 'endings')}
    report['max_abs_z'] = {k: float(np.max(np.abs(v['z']))) for k, v in report['compare'].items()}
    (HERE/'mp_lead.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['max_abs_z']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('prepare', 'run'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    prepare(a.out) if a.action == 'prepare' else run()
