import json, sys, tempfile, time
import numpy as np
sys.path.insert(0, '.')
from chatcarlo.gpu import free
from chatcarlo.gpu.therapy_inputs import DEFAULT_BUNDLE
from docs.validation.gpu.b.b1 import registration, regions, worker
reg = registration.read()
materials, spectra = registration.load_bundle(DEFAULT_BUNDLE, reg)
masks = registration.verified_masks(reg)
out = {}
for e in ('60', '4000'):
    p = reg['mixed_pilot'][e]; job = f'mixed_{e}_cpu'
    scene, grid, energy = registration.geometry(job)
    arrays = spectra[energy]
    rows, secs = [], []
    with tempfile.TemporaryDirectory() as w:
        eng = free.CPU(w, materials, arrays)
        for i in range(p['intervals']):
            t = time.monotonic()
            r = eng.run(scene, grid, arrays, p['count'], method=2, seed=p['seed'], start=i*p['count'])
            secs.append(time.monotonic()-t)
            h = worker.batch_health(r, grid, p['count'], False)
            rows.append(regions.batch(r['grid'], h['deposited_MeV'], h['outside_MeV'], p['count'], masks)['regions'])
    a = np.array(rows); mean = a.mean(0); sd = a.std(0, ddof=1)
    inc = reg['incident_MeV'][e]
    w_ = np.maximum(.05*np.abs(mean), 1e-4*inc)
    need = 1000*2*(regions.Z_CRIT*sd/w_)**2
    zeros = (a == 0).sum(0)
    out[e] = dict(us_per_history=1e6*sum(secs)/(p['intervals']*p['count']),
                  regions={n: dict(mean=float(mean[k]), sd_1000=float(sd[k]), width=float(w_[k]),
                                   N_needed=float(need[k]), zero_intervals=int(zeros[k])) for k, n in enumerate(regions.NAMES)})
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for e, d in out.items():
    print(e, 'us/hist %.1f' % d['us_per_history'])
    for n, r in d['regions'].items(): print(' ', n, '%.3e N=%.3g zero=%d' % (r['mean'], r['N_needed'], r['zero_intervals']))
