"""Sealing and verified readback of the B3 dry-air supplement."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chatcarlo.gpu import catalog
from chatcarlo.gpu.therapy_bundle import sha
from prototypes.mv_electron.fetch_materials_p8a import STAR, parse_composition
from prototypes.mv_electron.materials_p8a import composition_id, constants, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CACHE = Path.home()/'.cache/chatcarlo/b3'
FORMAT = 'chatcarlo-b3-air-v1'
MATNO = '104'
NAME = 'Air, Dry (near sea level)'
COMPOSITION = 'raw/composition.html'
MEMBERS = ('catalog.json', 'tables.npz')
GENERATOR_PATHS = tuple(sorted({
    *[field['generator_path'] for field in catalog.P8_DEFINITIONS.values()],
    'chatcarlo/gpu/catalog.py',
    'prototypes/mv_electron/fetch_data.py',
    'prototypes/mv_electron/generate_elsepa_p1f.py',
    'prototypes/mv_electron/generate_elsepa_p8a.py',
    'prototypes/mv_electron/dcs.py',
    'prototypes/mv_electron/gs_backend.py',
    'prototypes/mv_electron/single_table.py',
    'prototypes/mv_electron/photon_data_p2.py',
    'prototypes/mv_electron/physics.py',
    str((HERE/'air_table.py').relative_to(ROOT)),
    str(Path(__file__).resolve().relative_to(ROOT)),
}))


def read_json(path):
    return json.loads(path.read_text())


def generators():
    return {p: catalog.generator(p, ROOT) for p in GENERATOR_PATHS}


def definition(work):
    raw = (work/COMPOSITION).read_text()
    result = parse_composition(raw, 'air', NAME)
    return dict(result, matno=MATNO)


def response_hashes(work):
    files = list((work/'raw').glob('*.html'))
    if work/COMPOSITION not in files:
        raise ValueError('missing NIST composition response')
    result = {}
    for p in files:
        receipt = p.with_suffix('.receipt.json')
        record = read_json(receipt)
        if record['sha256'] != sha(p):
            raise ValueError(f'NIST response SHA256 mismatch: {p.name}')
        if p == work/COMPOSITION and (record['url'] != STAR+'compos.pl?matno='+MATNO or record['fields']):
            raise ValueError('NIST dry-air composition request mismatch')
        result.update({str(f.relative_to(work)): sha(f) for f in (p, receipt)})
    for receipt in (work/'xcom').rglob('*.sha.json'):
        p = receipt.with_name(receipt.name.removesuffix('.sha.json')+'.txt')
        if read_json(receipt)['sha256'] != sha(p):
            raise ValueError(f'XCOM response SHA256 mismatch: {p.name}')
        identity = receipt.with_name(receipt.name.removesuffix('.sha.json')+'.identity.json')
        result.update({str(f.relative_to(work)): sha(f) for f in (p, receipt, identity)})
    return result


def air_catalog(material, sources):
    schema, blob = catalog.p8_material(material, 'air', sources)
    for field in schema['fields']:
        field['blob'] = 'p8_air'
    return schema, blob


def create(path, work, material):
    path.mkdir(parents=True, exist_ok=True)
    if (path/'manifest.json').exists():
        raise ValueError('air supplement already exists')
    d = definition(work)
    sources = generators()
    schema, blob = air_catalog(material, sources)
    write(path/'catalog.json', schema)
    np.savez(path/'tables.npz', p8_air=blob)
    manifest = dict(format=FORMAT, material='air', matno=MATNO, nist_name=NAME,
                    density_g_cm3=d['density_g_cm3'], composition_sha256=composition_id(d),
                    responses=response_hashes(work), generators=sources,
                    j1_inputs_sha256=sha(work/'j1_inputs.json'),
                    p8_air_sha256=catalog.digest(blob), files={n: sha(path/n) for n in MEMBERS})
    write(path/'manifest.json', manifest)
    return manifest


def load(path, work=None):
    work = path.parent/'air' if work is None else work
    manifest = read_json(path/'manifest.json')
    if (manifest['format'], manifest['material'], manifest['matno'], manifest['nist_name']) != (FORMAT, 'air', MATNO, NAME):
        raise ValueError('invalid B3 air supplement identity')
    if {n: sha(path/n) for n in MEMBERS} != manifest['files']:
        raise ValueError('air supplement file SHA256 mismatch')
    if generators() != manifest['generators']:
        raise ValueError('air generator SHA256 mismatch')
    if response_hashes(work) != manifest['responses']:
        raise ValueError('air response SHA256 mismatch')
    d = definition(work)
    if (manifest['density_g_cm3'] != d['density_g_cm3']
            or manifest['composition_sha256'] != composition_id(d)):
        raise ValueError('air density or composition ID mismatch')
    with np.load(path/'tables.npz', allow_pickle=False) as f:
        if f.files != ['p8_air'] or catalog.digest(f['p8_air']) != manifest['p8_air_sha256']:
            raise ValueError('p8_air SHA256 mismatch')
        blobs = {'p8_air': f['p8_air']}
    schema = read_json(path/'catalog.json')
    fields = catalog.reconstruct(schema, blobs)
    material = SimpleNamespace(**{k: fields['air.'+k] for k in catalog.P8_DEFINITIONS})
    expected, packed = air_catalog(material, manifest['generators'])
    catalog.verify(schema, blobs, expected)
    if packed.tobytes() != blobs['p8_air'].tobytes():
        raise ValueError('air catalog does not cover the original blob')
    c = constants(d)
    # z is exact. The other three are float sums recomputed here; the Colab VM differs
    # from the Mac in the last bit (ne on 2026-12-11), and p8_air is already SHA-pinned.
    for name, value in (('z', c['Z']), ('nj', c['NJ']), ('ne', c['NE']), ('excitation', c['I_MeV'])):
        actual, want = getattr(material, name), np.asarray(value, dtype=np.float64)
        same = (actual.tobytes() == want.tobytes() if name == 'z' else
                actual.shape == want.shape and np.allclose(actual, want, rtol=1e-12, atol=0))
        if not same:
            raise ValueError(f'NIST-derived air array mismatch: {name}')
    return material, d, manifest
