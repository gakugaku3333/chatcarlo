import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from chatcarlo.gpu import free, therapy_inputs
from docs.validation.gpu.b.b1 import adapt, judge, launch, references, regions, registration, worker
from docs.validation.gpu.g5.a4u_h4_gate import GY_PER_MEV_G
from prototypes.mv_electron import analysis_p7


@pytest.fixture(scope='module')
def spectra():
    bundle = therapy_inputs.DEFAULT_BUNDLE
    if not (bundle / 'manifest.json').is_file():
        pytest.skip('B1 spectrum validation requires the sealed B0 therapy bundle')
    return registration.load_bundle(bundle, registration.read())[1]


def test_sealed_references_and_saved_judgements(spectra):
    refs = references.load(registration.read(), spectra)
    result = judge.p7(refs['p7']['pilot'], refs['p7']['main'], refs['lock'])
    statuses = [r['status'] for group in result['comparison'].values() for r in group]
    assert len(statuses) == 11 and statuses.count('統計不足') == 5
    result = judge.axis_60(None, refs['axis'], self_check=True)
    assert result['status'] == 'insufficient'
    assert len(result['bins']) == 15
    assert sum(row['evaluable'] for row in result['bins']) == 7
    assert result['registration']['z_critical'] == pytest.approx(2.9352, abs=1e-6)
    assert result['registration']['minimum_evaluable'] == 12
    assert result['registration']['mandatory'] == [True] + [False] * 14


@pytest.mark.parametrize('relative,key', [
    ('docs/validation/mv/p7/egs5/main_egs_C/result.npz', 'axis_coarse'),
    ('docs/validation/gpu/g5/a4_run/egs5/h5_main_60kev/result.npz', 'axis_coarse'),
])
def test_changed_reference_array_with_same_identity_is_rejected(tmp_path, relative, key):
    pins = references.read_pins(references.ROOT)
    seals = [references.P7 / f'egs5/{stage}_egs_C/p7_record.json' for stage in references.P7_RUNS]
    seals += [references.G5 / name for name in ('a0_reference_hashes.json', 'a4u_h5.json')]
    for name in [*map(Path, pins), *seals]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if str(name) != relative:
            shutil.copyfile(references.ROOT / name, target)
    with np.load(references.ROOT / relative, allow_pickle=False) as scores:
        tampered = dict(scores)
    original = int(tampered['N']), int(tampered['seed'])
    tampered[key][0, 0] += 1
    np.savez(tmp_path / relative, **tampered)
    with np.load(tmp_path / relative, allow_pickle=False) as scores:
        assert (int(scores['N']), int(scores['seed'])) == original
    with pytest.raises(ValueError, match='sealed EGS5 reference SHA256 mismatch'):
        references.load(registration.read(), {}, root=tmp_path)


def assert_sparse(actual, expected):
    keys = tuple(zip(*expected))
    np.testing.assert_allclose(actual[keys], list(expected.values()), rtol=1e-12, atol=0)
    zero = np.ones(actual.shape, dtype=bool)
    zero[keys] = False
    np.testing.assert_array_equal(actual[zero], 0.)


def test_p7_aggregation_axis_depth_mass_and_native_faces(tmp_path):
    scorer = free.CPU(tmp_path)
    # Point on three voxel faces, x only, y only, upper depth face, upper
    # grid face, and a track split at the grid's upper x face.
    deposits = [
        (0., 0., 5., 0., 0., 5., 2., 0),
        (2., .25, 5.25, 2., .25, 5.25, 3., 0),
        (-.25, -3., 10., -.25, -3., 10., 5., 0),
        (0., -.5, 20.5, 0., -.5, 20.5, 11., 0),
        (20., 0., 4.75, 20., 0., 4.75, 13., 0),
        (19.75, 0., 4.75, 20.25, 0., 4.75, 6., 1),
        (0., 0., 9.25, 0., 0., 9.75, 8., 1),
    ]
    grid, outside = scorer.score(adapt.P7_GRID, deposits)
    assert outside == pytest.approx(16., rel=1e-12, abs=0)
    assert_sparse(grid, {(80, 80, 20): 2, (88, 81, 21): 3, (79, 68, 40): 5,
                         (80, 78, 82): 11, (159, 80, 19): 3,
                         (80, 80, 37): 4, (80, 80, 38): 4})
    histories = 8
    result = adapt.p7(grid, histories)
    factor = analysis_p7.MEV_TO_GY / histories
    assert_sparse(result['axis_coarse'], {(20,): 2*factor, (37,): 4*factor,
                                          (38,): 4*factor, (82,): 11*factor})
    assert_sparse(result['profile'], {(0, 0, 80): 4*factor, (1, 0, 80): 4*factor,
                                      (0, 0, 88): 6*factor, (1, 1, 68): 10*factor,
                                      (0, 0, 159): 6*factor, (0, 1, 80): 8*factor,
                                      (1, 1, 80): 8*factor})


def test_60_aggregation_retains_mev_per_history_without_mass_divisor():
    grid = np.zeros(adapt.AXIS_GRID.shape)
    grid[0, 1, 2], grid[1, 0, 2], grid[1, 1, 29] = 2., 6., 4.
    assert_sparse(adapt.axis_60(grid, 8)['axis_1cm'], {(2,): GY_PER_MEV_G, (29,): .5*GY_PER_MEV_G})


def test_transformed_p7_pass_precision_and_missing_crossing():
    refs = launch.synthetic_references()
    transport = worker.fake_transport('p7')
    grid = transport(None)['grid']
    stable = adapt.p7(grid, 1)
    candidate = {k: np.repeat(v[None], 100, axis=0) for k, v in stable.items()}
    main, lock = refs['p7']['main'], refs['lock']
    assert judge.p7(candidate, main, lock)['status'] == '合格'
    axis = candidate['axis_coarse'] * np.repeat([0., 2.], 50)[:, None]
    assert judge.p7({**candidate, 'axis_coarse': axis}, main, lock)['status'] == '統計不足'
    grid.fill(1e-6)
    unbounded = adapt.p7(grid, 1)['profile']
    with pytest.raises(ValueError, match='50% position'):
        judge.p7({**candidate, 'profile': np.repeat(unbounded[None], 100, axis=0)}, main, lock)


def test_transformed_60_kev_pass_precision_and_cutoff_precedence():
    reference = launch.synthetic_references()['axis']
    grid = worker.fake_transport('axis_60')(None)['grid']
    base = adapt.axis_60(grid, 1)['axis_1cm']
    np.testing.assert_allclose(base, reference['samples'][0], rtol=1e-12, atol=0)
    scores = np.repeat(base[None], 100, axis=0)
    assert judge.axis_60(scores, reference)['status'] == 'pass'
    scores[::2, 1:15] *= 2
    scores[1::2, 1:15] *= 0
    assert judge.axis_60(scores, reference)['status'] == 'insufficient'
    scores[:, 0] *= 2
    result = judge.axis_60(scores, reference)
    assert result['D7']['status'] == 'insufficient'
    assert result['cutoff_bins'] == ['axis_1cm:0']
    assert result['status'] == 'stop_cutoff'


def test_mixed_membership_masks_and_fixed_faces():
    masks = registration.verified_masks(registration.read())
    assert masks['R5'].sum() == 72
    # R8/R9 use only face neighbours. These cells straddle the upper bone cap.
    cases = {(30, 30, 44): ('R5',), (34, 30, 44): ('R3',), (29, 30, 44): ('R4',),
             (35, 30, 59): ('R3', 'R9'), (35, 30, 60): ('R6', 'R8'),
             (43, 30, 0): ('R6',), (44, 30, 0): ('R7',)}
    for cell, wanted in cases.items():
        assert tuple(k for k, mask in masks.items() if mask[cell]) == wanted
    grid = np.zeros(free.scoring_grid().shape)
    grid[30, 30, 44] = 3.
    grid[35, 30, 59] = 5.
    grid[35, 30, 60] = 7.
    values = regions.batch(grid, 4. + grid.sum(), 4., 2, masks)
    np.testing.assert_array_equal(values['regions'], np.array([19, 4, 5, 0, 3, 7, 0, 7, 5]) / 2)


def test_mixed_decision_order_and_zero_sem():
    cpu = np.ones((100, 9))
    t4 = cpu.copy()
    cpu[::2, 0] = t4[::2, 0] = 0.
    cpu[1::2, 0] = t4[1::2, 0] = 2.
    cpu[:, 1] = t4[:, 1] = 0.
    t4[:, 2] = 2.
    t4[:, 3] = t4[:, 0] + 1
    rows = regions.compare(cpu, t4, .06)
    assert [rows[k]['status'] for k in ('R1', 'R2', 'R3', 'R4', 'R5')] == [
        '統計不足', '合格', '不合格', '不合格', '合格']
    assert rows['R2']['combined_sem'] == 0
    assert rows['R2']['width'] == pytest.approx(6e-6)
    assert regions.verdict(rows) == '不合格'
    assert regions.verdict({'R1': rows['R1']}) == '判定不能'


@pytest.mark.parametrize('fault', ['nonfinite', 'residual', 'grid', 'unresolved', 'abnormal', 'side'])
def test_native_health_faults(fault):
    result = copy.deepcopy(worker.fake_transport('axis_60')(None))
    key, index, value, reason = {
        'nonfinite': ('grid', (0, 0, 0), np.nan, 'nonfinite'),
        'residual': ('ledger', (0, 2), .001, 'per-history energy balance'),
        'grid': ('grid', (0, 0, 0), .001, 'batch grid energy balance'),
        'unresolved': ('ledger', (0, 3), .001, 'unresolved'),
        'abnormal': ('counts', (0, 2), 1, 'abnormal'),
        'side': ('counts', (0, 4), 1, 'slab lateral escape'),
    }[fault]
    result[key][index] = value
    with pytest.raises(ValueError, match=reason):
        worker.batch_health(result, adapt.AXIS_GRID, 1, slab=True)


@pytest.fixture(scope='module')
def vm_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp('b1-vm')
    report = launch.fake_vm(folder)
    return folder, report


def test_fake_vm_runs_all_jobs_through_receipts_and_judgement(vm_run):
    folder, report = vm_run
    assert report == dict(status='合格', jobs=dict(p7='合格', axis_60='pass', **{
        job: 'healthy' for job in registration.JOBS[2:]}))
    for job in registration.JOBS:
        collected = folder / 'collected' / job
        receipt = json.loads((collected / 'receipt.json').read_text())
        assert receipt['status'] == 0 and receipt['phase'] == 'fake'
        assert set(receipt['outputs']) == launch.FILES
        batches = json.loads((collected / 'batches.json').read_text())
        assert len(batches['batches']) == 100
        with np.load(collected / 'scores.npz', allow_pickle=False) as scores:
            assert set(scores.files) == {
                'p7': {'axis_coarse', 'profile'}, 'axis_60': {'axis_1cm'}
            }.get(job, {'regions', 'sum', 'sum2', 'contributing'})
    mixed = json.loads((folder / 'collected/mixed.json').read_text())
    assert {e: c['map']['cells'] for e, c in mixed['cases'].items()} == {'60': 288000, '4000': 288000}
    for energy in ('60', '4000'):
        with np.load(folder / f'collected/z_{energy}.npz', allow_pickle=False) as results:
            np.testing.assert_array_equal(results['z'], 0.)


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'seed', 'nonfinite', 'balance', 'array'])
def test_collection_rejects_bad_batch_identity_health_and_hash(vm_run, fault):
    folder, _ = vm_run
    result = folder / 'collected/axis_60'
    report = json.loads((result / 'batches.json').read_text())
    with np.load(result / 'scores.npz', allow_pickle=False) as arrays:
        scores = dict(arrays)
    records = report['batches']
    cond = registration.condition('axis_60', registration.read(), 'fake')
    if fault == 'missing':
        records.pop()
    elif fault == 'duplicate':
        records[-1] = records[0]
    elif fault == 'seed':
        records[0]['identity']['seed'] += 1
    elif fault == 'nonfinite':
        scores['axis_1cm'][0, 0] = np.nan
    elif fault == 'balance':
        records[0]['health']['outside_MeV'] += 1.
    else:
        scores['axis_1cm'][0, 0] *= 2
    with pytest.raises(ValueError, match={
        'nonfinite': 'nonfinite', 'balance': 'batch grid energy balance', 'array': 'SHA256',
    }.get(fault, 'batch identity')):
        launch.verify_batches(cond, report, scores)
