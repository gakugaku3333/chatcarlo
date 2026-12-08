"""Registered B0 mixed-geometry masks, batch scores, and statistical comparison."""
import hashlib
from statistics import NormalDist

import numpy as np

from chatcarlo.gpu import free
from chatcarlo.gpu.free.reference import contains, locate


NAMES = tuple(f'R{i}' for i in range(1, 10))
Z_CRIT = NormalDist().inv_cdf(1 - .05 / (2 * 18))


def face_neighbour(mask):
    adjacent = np.zeros_like(mask)
    for axis in range(3):
        near = np.moveaxis(adjacent, axis, 0)
        plane = np.moveaxis(mask, axis, 0)
        near[1:] |= plane[:-1]
        near[:-1] |= plane[1:]
    return adjacent


def masks():
    grid, scene = free.scoring_grid(), free.mixed()
    axes = [low + grid.width * (np.arange(n) + .5) for low, n in zip(grid.low, grid.shape)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    _, material = locate(scene, points)
    water, bone, lung = (material == free.material_id(name) for name in ('water', 'bone', 'lung'))
    cylinder, sphere = scene.objects[:2]
    in_cylinder = contains(cylinder, points)
    beam = (np.abs(points[..., :2]).max(axis=-1) <= 5 * (140 - points[..., 2]) / 100)
    return dict(R3=bone, R4=lung & ~in_cylinder, R5=in_cylinder & contains(sphere, points),
                R6=water & beam, R7=water & ~beam, R8=water & face_neighbour(bone | lung),
                R9=(bone | lung) & face_neighbour(water))


def mask_registration(registered_masks):
    return {name: dict(cells=int(mask.sum()), sha256=hashlib.sha256(mask.tobytes(order='C')).hexdigest())
            for name, mask in registered_masks.items()}


def batch(grid, deposited, outside, histories, registered_masks):
    values = [deposited, outside, *(grid[registered_masks[name]].sum() for name in NAMES[2:])]
    return dict(regions=np.asarray(values) / histories)


def compare(cpu, t4, incident_MeV):
    cpu_mean, t4_mean = (a.mean(axis=0) for a in (cpu, t4))
    cpu_sem, t4_sem = (a.std(axis=0, ddof=1) / np.sqrt(len(a)) for a in (cpu, t4))
    sem = np.hypot(cpu_sem, t4_sem)
    delta = t4_mean - cpu_mean
    width = np.maximum(.05 * np.abs(cpu_mean), 1e-4 * incident_MeV)
    rows = {}
    for i, name in enumerate(NAMES):
        limit = Z_CRIT * sem[i]
        status = ('不合格' if abs(delta[i]) > limit else
                  '統計不足' if limit > width[i] else '合格')
        rows[name] = dict(cpu=float(cpu_mean[i]), t4=float(t4_mean[i]), difference=float(delta[i]),
                          combined_sem=float(sem[i]), interval=float(limit), width=float(width[i]), status=status)
    return rows


def verdict(rows):
    statuses = {row['status'] for row in rows.values()}
    return '不合格' if '不合格' in statuses else '判定不能' if '統計不足' in statuses else '合格'


def map_report(cpu, t4, n, cpu_total, t4_total):
    """Cell statistics are report-only. The denominators for fractions are ledger R1."""
    def moments(scores):
        total, squares = scores['sum'], scores['sum2']
        mean = total / 100
        sem = np.sqrt(np.maximum(0., squares - total * mean) / (99 * 100))
        ok = (scores['contributing'] >= 90) & (mean > 0) & (sem <= .05 * mean)
        return mean / n, sem / n, ok

    cm, cs, cok = moments(cpu)
    tm, ts, tok = moments(t4)
    eligible = cok & tok
    sem = np.hypot(cs, ts)
    delta = tm - cm
    z = np.full(cm.shape, np.nan)
    np.divide(delta, sem, out=z, where=eligible & (sem > 0))
    exact = eligible & (sem == 0)
    z[exact] = np.where(delta[exact] == 0, 0., np.copysign(np.inf, delta[exact]))
    report = dict(cells=int(eligible.sum()),
                  cpu_deposited_fraction=float(cm[eligible].sum() / cpu_total) if cpu_total else None,
                  t4_deposited_fraction=float(tm[eligible].sum() / t4_total) if t4_total else None)
    return z, report
