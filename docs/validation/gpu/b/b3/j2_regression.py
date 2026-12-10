"""J2: prove the supplement leaves the four-material calculations unchanged."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import yaml

from chatcarlo.gpu import catalog, free, free_entry, therapy
from prototypes.mv_electron.materials_p8a import write
from . import air_bundle, paths

B2 = air_bundle.ROOT/'docs/validation/gpu/b/b2/a7'
SCENE = air_bundle.ROOT/'examples/therapy/free_mixed.yaml'
SCORES = ('grid', 'outside', 'ledger', 'counts')
DOSE = ('origin_cm', 'shape', 'voxel_size_cm', 'dose_per_history_Gy', 'rel_err_dose',
        'n_batches', 'n_batches_hit', 'energy_MeV', 'mass_g', 'n_histories')


def identical(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def array_check(snapshot, expanded):
    return {f'{name}.{field}': identical(snapshot[name, field], getattr(candidate, field))
            for name, candidate in zip(free.MATERIALS, expanded) for field in catalog.P8_DEFINITIONS}


def native_job(base, materials, density, hashes):
    t = base.translated
    scene = paths.five_density(t.scene, density)
    translated = free_entry.Translation(t.raw, scene, t.grid, t.spectrum, t.display_sha256, t.yaml_text)
    data, meta = therapy.pack(materials)
    specs = dict(base.condition['arrays'])
    for name, a in (('data', data), ('meta', meta), ('rho', scene.rho)):
        specs[name] = dict(sha256=free_entry.array_sha(a), shape=list(a.shape), dtype=a.dtype.str)
    cond = dict(base.condition, engine='cpu_local', rho=scene.rho.tolist(), arrays=specs,
                build=free_entry.build_spec('cpu_local'), validation_bundle_hashes=hashes)
    return free_entry.Job(translated, materials, base.arrays, cond)


def lead_scene():
    lead = free.Solid('box', (0., 0., 0.), (4., 4., 1.), 'lead', 11.35)
    scene = paths.box_scene((5.,)*3, (0., 0., -.5, 1., .05, .05, 100.), (lead,))
    return scene, free.Grid((-5.,)*3, 2., (5, 5, 5))


def run(cache):
    _, air, density, _, hashes = paths.inputs(cache)
    text = SCENE.read_text()
    translated = free_entry.translate(yaml.safe_load(text), yaml_text=text)
    base = free_entry.load_job(translated, paths.THERAPY)
    receipt = free_entry.read_record(B2/'receipt.json')
    if (receipt['sha256'] != air_bundle.sha(B2/'dose.npz')
            or receipt['condition_sha256'] != free_entry.sha256(base.condition)):
        raise ValueError('B2 saved dose or approved condition SHA256 mismatch')
    snapshot = {(name, field): getattr(m, field).copy()
                for name, m in zip(free.MATERIALS, base.materials) for field in catalog.P8_DEFINITIONS}
    expanded = [*base.materials, air]
    job = native_job(base, expanded, density, hashes)
    with tempfile.TemporaryDirectory(prefix='b3-j2-') as temp:
        work = Path(temp)
        driver = free_entry.cpu_driver(job, work)
        cpu = free.CPU(work/'four', base.materials, base.arrays)
        scene, grid = lead_scene()
        arrays = paths.mono(job.arrays, 4.)
        seed = job.condition['seed']
        a = cpu.run(scene, grid, arrays, 64, seed=seed, method=paths.METHOD)
        b = driver.engine.run(paths.five_density(scene, density), grid, arrays, 64,
                              seed=seed, method=paths.METHOD)
        lead = {key: identical(a[key], b[key]) for key in SCORES}

        mixed = dict.fromkeys(SCORES, True)

        class ComparedDriver:
            def run(self, count, start):
                candidate, observed = driver.run(count, start)
                original = cpu.run(translated.scene, translated.grid, base.arrays, count,
                                   seed=seed, start=start, method=job.condition['method'])
                for key in SCORES:
                    mixed[key] &= identical(original[key], candidate[key])
                return candidate, observed

        free_entry.run_batches(work, job, ComparedDriver)
        free_entry.collect(work, job)
        # Judgment change 3: the saved B2 dose.npz is the T4 (colab) run, so the
        # byte reference is the approved 4-table condition collected on this CPU build.
        four = work/'four_job'
        local = free_entry.Job(base.translated, base.materials, base.arrays,
                               dict(base.condition, engine='cpu_local', build=free_entry.build_spec('cpu_local')))
        free_entry.run_batches(four, local, lambda: free_entry.cpu_driver(local, four))
        free_entry.collect(four, local)
        with np.load(work/'dose.npz', allow_pickle=False) as actual, np.load(four/'dose.npz', allow_pickle=False) as expected:
            dose = {key: identical(actual[key], expected[key]) for key in DOSE}
    materials = array_check(snapshot, expanded)
    return dict(passed=all((*materials.values(), *lead.values(), *mixed.values(), *dose.values())),
                both_bundle_manifest_sha256=hashes, reference=receipt['sha256'], dose_reference='approved 4-table condition, same CPU build (judgment change 3)',
                reference_condition_sha256=receipt['condition_sha256'],
                build=driver.engine.build, seed=seed, lead_histories=64, histories=job.condition['histories'],
                materials=materials, lead=lead, mixed=mixed, dose=dose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=air_bundle.CACHE)
    args = parser.parse_args()
    try:
        report = run(args.cache)
    except (FileNotFoundError, PermissionError) as exc:
        report = dict(passed=False, status='blocked', error=str(exc))
    write(air_bundle.HERE/'j2.json', report)
    print('J2', report.get('status', 'pass' if report['passed'] else 'fail'))
    if 'error' in report:
        print(report['error'])
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
