"""J1: check the restored air tables against independent references."""
import argparse

import numpy as np
from scipy.integrate import quad

from chatcarlo.gpu import generate_photon_tables as a4u, therapy_inputs
from docs.validation.gpu.g5 import a4u_h1
from prototypes.mv_electron import check_p8a, materials_p8a as p8a, photon_transport_p8e as p8e

from . import air_bundle, paths
from .air_table import fetch_estar, load_npz, photon_probes


def stopping(m, energy):
    t = np.log(energy)
    collision = np.exp(np.interp(t, m.log_stop_T, np.log(m.stop_collision)))
    radiation = np.interp(t, m.log_stop_T, m.stop_rad)
    return collision, radiation


def stopping_checks(m, reference):
    actual = stopping(m, reference['check_T'])
    result = {}
    for key, values in zip(('collision', 'radiative'), actual):
        errors = abs(values/reference['check_'+key]-1)
        i = int(np.argmax(errors))
        result[key] = dict(passed=bool(errors[i] <= .001), max_relative=float(errors[i]),
                           T_MeV=float(reference['check_T'][i]), points=len(values))
    return result


def csda(m, ranges):
    lower = float(m.stop_T[0])
    reference = lambda t: p8a.log_interp(t, ranges['T'], ranges['csda_g_cm2'])
    anchor = float(reference(lower))
    results = []
    for t in (.1, 1., 10.):
        nodes = m.stop_T[(lower < m.stop_T) & (m.stop_T < t)]
        actual = anchor+quad(lambda v: 1/sum(stopping(m, v)), lower, t, points=nodes,
                             epsabs=1e-10, epsrel=1e-7, limit=len(nodes)+100)[0]
        expected = float(reference(t))
        relative = actual/expected-1
        results.append(dict(T_MeV=t, integral_g_cm2=actual, ESTAR_g_cm2=expected, relative=relative))
    return dict(passed=all(abs(row['relative']) <= .005 for row in results),
                anchor_g_cm2=anchor, values=results)


def pair(m, work, d):
    raw = load_npz(work/'pair_check.npz')
    e, reference = raw['MeV'], raw['values']
    result = {}
    for i, (label, values) in enumerate((('nuclear', m.pair_n), ('electron', m.pair_e))):
        th = m.thresholds[i]
        actual = p8a.pair_interp(e, m.pair_E, values, th)
        result[label] = check_p8a.pair_comparison(e, actual, reference[:, 3+i], reference[:, 5], th)
    ref = air_bundle.read_json(work/'pair.json')
    result['PEGS'] = check_p8a.verify_pair(ref, 'air', d)
    pegs = p8a.load_reference(ref, 'air')
    result['restored_PEGS'] = dict(status='pass' if all(
        np.asarray(actual).tobytes() == np.asarray(expected, dtype=np.float64).tobytes()
        for actual, expected in ((m.dl, pegs['dl']), (m.bpar, pegs['bpar'][0]),
                                 (m.delcm, pegs['delcm']), (m.delpos, pegs['delpos'][0]))) else 'fail')
    return result


def photon(m, work, d, constants):
    import xraylib

    e = photon_probes(m.photon)
    independent = load_npz(work/'a4u_check.npz')
    if not np.array_equal(e, independent['keV']):
        raise ValueError('A4u reference energies do not match restored table probes')
    native = a4u_h1.native_coefficients([m], constants, e)[0]
    fns = (xraylib.CS_Photo, xraylib.CS_Compt, xraylib.CS_Rayl)
    reference = np.zeros_like(native)
    total = np.zeros(len(e))
    norm = sum(d['weights'].values())
    for i, z in enumerate(m.z.astype(int)):
        w = d['weights'][str(z)]/norm
        xcom = independent[f'z{z}']
        joins = m.photon[int(m.photon[1])+1+3*i: int(m.photon[1])+4+3*i]
        channels = xcom[:, (2, 1, 0)].copy()
        for col, fn in enumerate(fns):
            inside = e <= joins[col]
            channels[inside, col] = [fn(int(z), float(energy)) for energy in e[inside]]
        reference += w*channels
        total += w*(channels.sum(axis=1) + xcom[:, 3] + xcom[:, 4])
    rows = {}
    for i, name in enumerate(a4u_h1.CHANNELS):
        small = reference[:, i] < 1e-6*total
        absolute = abs(native[:, i]-reference[:, i])
        rel = absolute[~small]/reference[~small, i]
        weak = absolute[small]/total[small]
        idx = int(np.argmax(rel))
        rows[name] = dict(passed=bool(rel.max() <= .001 and weak.max(initial=0.) <= 1e-6),
                          max_relative=float(rel[idx]), worst_keV=float(e[~small][idx]),
                          weak_max_absolute_over_total=float(weak.max(initial=0.)), points=len(e))
    return rows


def relaxation(m):
    p = a4u.validate(m.photon)
    for i in range(int(p[0])):
        desc = p[2+17*i:2+17*(i+1)].astype(int)
        edges = p[desc[9]:desc[9]+9]
        yields = p[desc[10]:desc[10]+9]
        ck = p[desc[11]:desc[11]+81].reshape(9, 9)
        lines = p[desc[12]:desc[12]+4*desc[3]].reshape(-1, 4)
        assert np.all(yields >= 0) and np.all(ck >= 0) and np.all(yields+ck.sum(axis=1) <= 1+1e-12)
        for origin, energy, _, child in lines:
            assert 0 <= origin == int(origin) < 9 and origin < child == int(child) <= 9
            assert 0 < energy < edges[int(origin)]
        for sh in range(9):
            active = lines[lines[:, 0] == sh, 2]
            if len(active):
                assert np.all(active > 0) and np.isclose(active.sum(), 1., rtol=0., atol=1e-13)
        origins, children = np.nonzero(ck)
        assert np.all(children > origins) and np.all(edges[children] > 0)
    return dict(passed=True, elements=int(p[0]))


def scattering(m, work, d):
    assembly = air_bundle.read_json(work/'elastic.json')
    refs = assembly['refs']
    atomic = check_p8a.atomic_checks(refs, assembly['replacements'])
    tables = {int(z): p8a.load_reference(refs[f'z{z}_q-1.npz'], 'element') for z in d['weights']}
    provider = p8a.MixtureElsepa(d, tables)
    gs = load_npz(work/'gs.npz')
    for name in ('T', 'K', 'u', 'y'):
        if gs[name].tobytes() != getattr(m, 'gs_'+name).tobytes():
            raise ValueError('restored GS differs from the source: '+name)
        gs[name] = getattr(m, 'gs_'+name)
    rates = gs['rates'].copy()
    rates[:, 1:] /= d['density_g_cm3']
    if rates.tobytes() != m.rates.tobytes():
        raise ValueError('restored GS rates differ from the source')
    gs['rates'] = m.rates.copy()
    gs['rates'][:, 1:] *= d['density_g_cm3']
    return dict(atomic=atomic, mixture=check_p8a.mixture_checks(d, tables),
                numerical=check_p8a.gs_checks(provider, gs))


def brems(m):
    restored = {k: getattr(m, k) for k in p8e.Material._fields}
    for key in ('ne', 'excitation', 'c', 'bpar', 'delcm', 'delpos'):
        restored[key] = float(restored[key])
    restored['line_counts'] = restored['line_counts'].astype(np.int64)
    return p8e.bundle_checks(p8e.Material(**restored))


def run(cache):
    work = cache/'air'
    air_path = cache/'air_bundle'
    m, d, manifest = air_bundle.load(air_path)
    receipt = work/'j1_inputs.json'
    if air_bundle.sha(receipt) != manifest['j1_inputs_sha256']:
        raise ValueError('J1 reference receipt SHA256 mismatch')
    for name, digest in air_bundle.read_json(receipt).items():
        if air_bundle.sha(work/name) != digest:
            raise ValueError('J1 reference SHA256 mismatch: '+name)
    _, arrays, _, _, _ = therapy_inputs.load(paths.THERAPY, 'mohan4')
    scene, _ = paths.interface(d['density_g_cm3'], 1.)
    results = dict(composition=dict(passed=scene.rho[4].tobytes() == np.float64(d['density_g_cm3']).tobytes(),
                                   density_g_cm3=float(scene.rho[4]), composition_sha256=manifest['composition_sha256']))

    def checks():
        _, nodes, ranges = fetch_estar(work, read_only=True)
        return {'stopping': lambda: stopping_checks(m, nodes), 'range': lambda: csda(m, ranges),
                'pair': lambda: pair(m, work, d), 'photon': lambda: photon(m, work, d, arrays['constants']),
                'relaxation': lambda: relaxation(m), 'GS': lambda: scattering(m, work, d),
                'brems': lambda: brems(m)}

    def passed(section):
        if 'passed' in section:
            return bool(section['passed'])
        if 'status' in section:
            return section['status'] == 'pass'
        return all(passed(value) for value in section.values())

    for key, check in checks().items():
        try:
            results[key] = check()
        except (ValueError, AssertionError) as exc:
            results[key] = dict(passed=False, error=str(exc))
    return dict(passed=all(passed(section) for section in results.values()),
                manifest_sha256=air_bundle.sha(air_path/'manifest.json'), checks=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=air_bundle.Path, default=air_bundle.CACHE)
    args = parser.parse_args()
    try:
        report = run(args.cache)
    except (FileNotFoundError, PermissionError) as exc:
        report = dict(passed=False, status='blocked', error=str(exc))
    p8a.write(air_bundle.HERE/'j1.json', report)
    print('J1', report.get('status', 'pass' if report['passed'] else 'fail'))
    if 'error' in report:
        print(report['error'])
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
