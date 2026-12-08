"""Call the P7 and A4U gates on B1's compact batch scores."""
import numpy as np

from docs.validation.gpu.g5 import a4u_pdd_gate as pdd
from prototypes.mv_electron import analysis_p7


def p7(candidate, reference, lock):
    comparison = analysis_p7.compare(candidate, reference, lock['Dref'], lock['spec'])
    analysis_p7.stop_on_missing(comparison)
    statuses = [row['status'] for group in comparison.values() for row in group]
    if '判定できない' in statuses:
        raise ValueError('undeterminable quantity: P7 C')
    verdict = ('統計不足' if '統計不足' in statuses else
               '合格' if all(status in ('1%以内', '0.1 cm以内') for status in statuses) else '不合格')
    return dict(status=verdict, comparison=comparison)


def axis_60(candidate, reference, *, self_check=False):
    reg = pdd.registration(reference, group=4)
    pdd.check_reference_precision(reference, reg)
    left = reference
    if self_check:
        left = {**reference, 'samples': reference['samples'][:50]}
        candidate = reference['samples'][50:]
    candidate = np.asarray(candidate)
    if candidate.shape != left['samples'].shape or not np.isfinite(candidate).all() or (candidate < 0).any():
        raise ValueError('invalid B1 1 cm PDD scores')
    result = pdd.analyse(left, candidate, reg)
    status = 'stop_cutoff' if result['cutoff_bins'] else result['pilot_D7']['status']
    bins = [{k: v for k, v in row.items() if k != 'required_histories'} for row in result['bins']]
    return dict(status=status, D7=result['pilot_D7'], registration=reg, bins=bins,
                cutoff_bins=result['cutoff_bins'], known_failure_bins=result['known_failure_bins'])
