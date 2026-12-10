"""B3a supplement integrity and J4 rejection regressions."""
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from chatcarlo.gpu import catalog, therapy_inputs
from prototypes.mv_electron.materials_p8a import constants, write
from docs.validation.gpu.b.b3 import air_bundle, j3_paths, j4_compare, observe


@pytest.fixture
def sealed(tmp_path):
    work = tmp_path/'air'
    composition = work/air_bundle.COMPOSITION
    composition.parent.mkdir(parents=True)
    source = air_bundle.ROOT/'docs/validation/mv/p0/data/air_composition.html'
    _, digest = j3_paths.air_density()
    shutil.copyfile(source, composition)
    write(composition.with_suffix('.receipt.json'), dict(
        url=air_bundle.STAR+'compos.pl?matno='+air_bundle.MATNO, fields={}, sha256=digest))
    write(work/'j1_inputs.json', {})
    d = air_bundle.definition(work)
    c = constants(d)
    # Test-only material with typed shapes for all catalog fields. Pin the
    # composition from the archived NIST response, not production table values.
    fields = {name: np.array([1., 2.]) for name in catalog.P8_DEFINITIONS}
    fields.update(z=np.asarray(c['Z'], float), nj=np.asarray(c['NJ'], float),
                  ne=np.array(c['NE']), excitation=np.array(c['I_MeV']),
                  rates=np.array([[1., 2., 3.], [2., 4., 5.]]))
    path = tmp_path/'air_bundle'
    material = SimpleNamespace(**fields)
    air_bundle.create(path, work, material)
    air_bundle.load(path)
    return path, work, material


def test_one_byte(sealed):
    path, _, _ = sealed
    table = path/'tables.npz'
    data = bytearray(table.read_bytes())
    data[-1] ^= 1
    table.write_bytes(data)
    with pytest.raises(ValueError, match='file SHA256'):
        air_bundle.load(path)


@pytest.mark.parametrize(('field', 'match'), [
    ('density_g_cm3', 'density or composition'),
    ('responses', 'response SHA256'),
    ('generators', 'generator SHA256'),
])
def test_receipt_tampering(sealed, field, match):
    path, _, _ = sealed
    manifest = air_bundle.read_json(path/'manifest.json')
    if field == 'density_g_cm3':
        manifest[field] *= 2
    else:
        key = next(iter(manifest[field]))
        if field == 'responses':
            manifest[field][key] = '0'*64
        else:
            manifest[field][key]['sha256'] = '0'*64
    write(path/'manifest.json', manifest)
    with pytest.raises(ValueError, match=match):
        air_bundle.load(path)


def test_other_independently_sealed_material(sealed):
    path, work, _ = sealed
    # Reseal the actual verified water material with air labels and receipts.
    materials, *_ = therapy_inputs.load(therapy_inputs.DEFAULT_BUNDLE, 'mohan4')
    other = path.with_name('other')
    air_bundle.create(other, work, materials[0])
    with pytest.raises(ValueError, match='NIST-derived air array'):
        air_bundle.load(other, work)


def test_boundary_filter():
    records = np.zeros((5, 12))
    records[:, 0] = [20, 20, 20, 20, 22]
    records[:, 10:] = [(0, 4), (4, -1), (0, 0), (4, 4), (0, 4)]
    assert len(observe.crossings(records, 20, 0, 4)) == 1
    assert len(observe.crossings(records, 20, 4, 0)) == 0
    assert not len(observe.crossings(records, 20, 4, -1))
    assert not len(observe.crossings(records, 20, 4, 4))
    assert not len(observe.crossings(records, 20, 0, 0))


@pytest.mark.parametrize('fault', ['none', 'no_matches', 'grid_only', 'ledger_only'])
def test_j4_faults(fault):
    class Engine:
        def __init__(self, other=False):
            self.other = other

        def run(self, scene, grid, arrays, n, **kwargs):
            trace = np.zeros((1, 1, 12))
            trace[0, 0, 0] = 14
            trace[0, 0, 10:] = 4
            values = np.ones((1, 1, 1))
            ledger = np.array([[1., 1., 0., 0., 0., 0., 0.]])
            if self.other:
                if fault == 'no_matches':
                    trace[0, 0, 3] = .1  # Allowed Rayleigh mismatch, zero matched histories.
                elif fault == 'grid_only':
                    values[0, 0, 0] += .01
                elif fault == 'ledger_only':
                    ledger[0, 6] = 1e-10
            if kwargs.get('individual'):
                values = values[None, ...]
            return dict(trace=trace, counts=np.array([[1, 1, 0, 0, 0]]), grid=values,
                        ledger=ledger, outside=np.zeros(1))

    report = j4_compare.compare(Engine(), Engine(other=True), (None, None, None), 1, {'air_photon': 1})
    assert report['passed'] is (fault == 'none')
