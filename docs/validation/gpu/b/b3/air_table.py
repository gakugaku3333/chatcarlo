"""Acquire the dry-air responses and build a one-material P8 supplement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from chatcarlo.gpu import generate_photon_tables as a4u
from prototypes.mv_electron import (
    check_p8a, fetch_materials_p8a as nist, generate_elsepa_p8a as elastic,
    generate_fluorescence_p8e, gs_backend, materials_p8a as p8a, pegs_p8a,
    photon_transport_p8e as p8e,
)
from . import air_bundle as bundle


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def fetch_estar(work, *, read_only=False):
    raw = work/'raw'

    def acquire(path, url, fields=None):
        if read_only:
            receipt = bundle.read_json(path.with_suffix('.receipt.json'))
            if receipt != dict(url=url, fields=fields or {}, sha256=p8a.sha(path)):
                raise ValueError('ESTAR reference receipt mismatch: '+path.name)
            return path.read_text()
        return nist.acquire(path, url, fields)

    acquire(work/bundle.COMPOSITION, nist.STAR+'compos.pl?matno='+bundle.MATNO)
    definition = bundle.definition(work)
    endpoint = nist.STAR+'e_table-t.pl'
    nodes = np.geomspace(.01, 20, 1201)

    def table(energies, tag):
        pieces = []
        for offset in range(0, len(energies), 100):
            chunk = energies[offset:offset+100]
            response = acquire(raw/f'{tag}_{offset}.html', endpoint,
                                    dict(matno=bundle.MATNO, Energies='\n'.join(format(e, '.17g') for e in chunk)))
            pieces.append(nist.parse_stopping(response, chunk))
        return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}

    stop = table(nodes, 'stopping')
    stop.update({'check_'+k: v for k, v in table(np.sqrt(nodes[:-1]*nodes[1:]), 'check').items()})
    ranges = nist.parse_range(acquire(raw/'range.html', endpoint,
                                           dict(matno=bundle.MATNO, ShowDefault='on', Energies='')))
    return definition, stop, ranges


def argon(work, charge, source, exe):
    nodes = elastic.energies()
    folder = work/f'z18_q{charge}'
    elastic.resume_s4(folder/'generation.json', dict(Z=18, charge=charge, IHEF=0,
        energy_MeV=nodes.tolist(), executable_sha256=p8a.sha(exe),
        implementations=p8a.implementation_hashes()))
    passes = []
    for number in (1, 2):
        rows = [elastic.case(source, exe, folder/f'pass{number}'/float(t).hex(), 18, charge, float(t))
                for t in nodes]
        passes.append(elastic.stack_rows(rows, 18, charge, nodes))
    if not elastic.arrays_identical(*passes):
        raise ValueError('ELSEPA independent Ar node passes differ')
    path = folder/f'z18_q{charge}.npz'
    elastic.save_verified_table(path, passes[0])
    coverage = elastic.collect_direct(source, exe, folder, 18, charge, nodes, passes[0])
    replacements = []
    for missed in coverage['omitted']:
        original = missed['energy_MeV']
        energy = elastic.replacement_energy(original, nodes, elastic.direct_energies(nodes, 18))
        target = folder/'replacement'/float(energy).hex()
        row = elastic.case(source, exe, target, 18, charge, energy, kind='direct')
        path2 = target/'direct.npz'
        elastic.save_verified_table(path2, elastic.stack_rows([row], 18, charge, np.array([energy])))
        replacements.append(dict(original=missed, energy_MeV=energy, timeout_seconds=elastic.TIMEOUT_SECONDS,
                                 data=element_ref(path2), status='pass'))
    ref = element_ref(path, Z=18, charge=charge, direct=element_ref(folder/'direct.npz'),
                      direct_status=element_ref(folder/'direct_status.json'))
    group = dict(Z=18, charge=charge, nodes_sha256=ref['sha256'], direct_sha256=ref['direct']['sha256'],
                 coverage_sha256=ref['direct_status']['sha256'], pairs=replacements)
    return path.name, ref, group


def element_ref(path, **extra):
    return p8a.reference(path, str(path.parent), 'P8a ELSEPA S4', 'cm2/sr; MeV', 'element', **extra)


def elastic_inputs(work, d):
    existing = bundle.read_json(p8a.OUT/'elemental_elsepa.json')
    refs = {key: ref for key, ref in existing.items() if str(ref['Z']) in d['weights']}
    replacements = check_p8a.load_replacement_report(p8a.OUT)
    replacements = {key: value for key, value in replacements.items() if key in refs}
    source, exe = elastic.prepare()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for key, ref, group in pool.map(lambda charge: argon(work, charge, source, exe), (-1, 1)):
            refs[key] = ref
            replacements[key] = group
    return refs, replacements


GASP_ATM = 1.0  # B3 plan, judgment change 2: PEGS5 requires a pressure for gases.


def gas_input(definitions, unrestricted=0):
    text = ORIGINAL_PEGS_INPUT(definitions, unrestricted=unrestricted)
    head, sep, rest = text.partition('EPSTFL=0 &END\n')
    if not head.startswith('MIXT\n') or not sep or text.count('EPSTFL=0 &END\n') != 1:
        raise ValueError('air PEGS input must have exactly one MIXT namelist')
    return head+f'EPSTFL=0,GASP={GASP_ATM:.17g} &END\n'+rest


ORIGINAL_PEGS_INPUT = pegs_p8a.pegs_input
ORIGINAL_DIAGNOSTIC = pegs_p8a.diagnostic_source


def gas_diagnostic():
    # The diagnostic re-runs SPINIT after PEGS5 EOF; GASP must be restored like RHO.
    text = ORIGINAL_DIAGNOSTIC()
    line = '      epstfl=0\n'
    if text.count(line) != 1:
        raise ValueError('diagnostic source must set epstfl exactly once')
    return text.replace(line, line+f'      gasp={GASP_ATM:.17g}d0\n')


def electron_tables(d, stop, photon, gs, work):
    pegs_p8a.pegs_input, pegs_p8a.diagnostic_source = gas_input, gas_diagnostic
    try:
        data = pegs_p8a.run_diagnostic(d, stop['T'], work/'pegs')
    finally:
        pegs_p8a.pegs_input, pegs_p8a.diagnostic_source = ORIGINAL_PEGS_INPUT, ORIGINAL_DIAGNOSTIC
    deck = data['pegs']
    pair = pegs_p8a.pair_parameters(deck.read_text(), 'P8A_AIR', d)
    pair.update(source_sha256=np.array(p8a.sha(deck)), material=np.array('air'))
    path = work/'pair.npz'
    np.savez(path, **pair)
    ref = p8a.reference(path, str(deck), 'PEGS DECK/HATCH', 'dimensionless; MeV', 'air',
                        source_sha256=p8a.sha(deck), medium_line=int(pair['medium_line']), dl_line=int(pair['dl_line']))
    p8a.write(work/'pair.json', ref)
    c = p8a.constants(d)
    shells = pegs_p8a.extract_shells(data['text'], d)
    fluor = generate_fluorescence_p8e.fluorescence_table(shells)
    brems = p8e.brems_tables(np.array(c['Z'], float), np.array(c['NJ'], float), stop)
    return p8e.make_material(c, stop, photon, gs, pair, shells, fluor, brems, density=d['density_g_cm3'])


def photon_arrays(work, d, material):
    def columns(v):
        return v[:, 0]*1000, v[:, 3], v[:, 2], v[:, 1]

    def raw_rows(folder, prefix):
        chunks = []
        for path in sorted(folder.glob(prefix+'_[0-9]*.txt'), key=lambda p: int(p.stem.split('_')[-1])):
            rows = [line.split() for line in path.read_text().splitlines()]
            for row in rows:
                if len(row) == 8:
                    try:
                        chunks.append([float(v) for v in row])
                    except ValueError:
                        continue
        return np.array(chunks)

    xcom = work/'xcom'
    mixture = columns(raw_rows(xcom/'air', 'mixture'))
    elements = {int(z): columns(raw_rows(xcom/'elements'/f'z{z}', 'nodes_air')) for z in d['weights']}
    blob, _ = a4u.therapy_material(material, mixture, elements)
    a4u.validate(blob)

    # Use direct XCOM requests between the A4u nodes and on both sides of the splice.
    energies = photon_probes(blob)
    held_out = {f'z{z}': nist.xcom(xcom/'elements'/f'z{z}', energies/1000, 'b3_a4u_check', {int(z): 1.})
                for z in d['weights']}
    np.savez(work/'a4u_check.npz', keV=energies, **held_out)
    return blob


def photon_probes(blob):
    count, trailer = map(int, blob[:2])
    points = []
    for i in range(count):
        desc = blob[2+17*i:2+17*(i+1)].astype(int)
        e = blob[desc[4]:desc[4]+desc[2]]
        edges = blob[desc[9]:desc[9]+9]
        joins = blob[trailer+1+3*i:trailer+4+3*i]
        sides = np.r_[edges[(edges > e[0]) & (edges < e[-1])], joins]
        # XCOM's input range includes the entire A4u grid (5 keV to 20 MeV).
        points.extend(np.r_[np.sqrt(e[1:]*e[:-1]), sides*(1-1e-8), sides*(1+1e-8)])
    return np.unique(points)


def generate(root):
    work = root/'air'
    path = root/'air_bundle'
    if (path/'manifest.json').exists():
        manifest = bundle.load(path)[2]
        p8a.write(bundle.HERE/'air_manifest.json', manifest)
        return manifest
    d, stop, _ = fetch_estar(work)
    photon = nist.photon_table(work/'xcom/air', d)
    probe = np.unique(np.r_[photon['check_E'],
                            *[t*np.array([.99999, 1., 1.00001]) for t in photon['thresholds']]])
    ref = nist.xcom(work/'xcom/air', probe, 'b3_pair_check',
                    {int(z): w for z, w in d['weights'].items()})
    np.savez(work/'pair_check.npz', MeV=probe, values=ref)
    refs, replacements = elastic_inputs(work/'elsepa', d)
    p8a.write(work/'elastic.json', dict(refs=refs, replacements=replacements))
    tables = {int(z): p8a.load_reference(refs[f'z{z}_q-1.npz'], 'element') for z in d['weights']}
    provider = p8a.MixtureElsepa(d, tables)
    gs_backend.build(provider, work/'gs.npz')
    m = electron_tables(d, stop, photon, load_npz(work/'gs.npz'), work)
    blob = photon_arrays(work, d, m)
    p8a.write(work/'j1_inputs.json', {name: p8a.sha(work/name) for name in
              ('elastic.json', 'gs.npz', 'pair.json', 'pair_check.npz', 'a4u_check.npz')})
    manifest = bundle.create(path, work, SimpleNamespace(**m._asdict(), photon=blob))
    bundle.load(path)
    p8a.write(bundle.HERE/'air_manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=bundle.CACHE)
    args = parser.parse_args()
    print(generate(args.out)['p8_air_sha256'])


if __name__ == '__main__':
    main()
