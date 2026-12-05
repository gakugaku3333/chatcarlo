"""A4u H7: rerun H3b production batch 0 with the current tree and compare it bit for bit with the saved batch.

Writes a4u_h7_h3b_batch0.json (read by a4u_h7.py). Exit 1 unless identical.
Run: PYTHONPATH=. .venv/bin/python docs/validation/gpu/g5/a4u_h7_h3b_batch0.py BUILD_DIR
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a4u_h3b_gate as g  # noqa: E402
from chatcarlo.gpu import core  # noqa: E402

spec = g.ARMS['production']
n = spec['batch_size']
arrays = g.make_arrays()
cond = g.conditions(arrays, g.read_reference(g.REFERENCE))
saved = json.loads(g.RESULT.read_text())
differing = sorted(k for k in cond if saved['condition'].get(k) != cond[k])
detail = {k: sorted(f for f in cond[k] if saved['condition'][k].get(f) != cond[k].get(f))
          if isinstance(cond[k], dict) else dict(saved=saved['condition'][k], now=cond[k]) for k in differing}
build = Path(sys.argv[1]); build.mkdir(parents=True, exist_ok=True)
begin = time.perf_counter()
driver = core.Core(arrays, 'cpu', build_dir=build, _test_photon_fault=spec['fault'])
r = driver.run(np.broadcast_to(g.BEAM['origin'], (n, 3)).copy(), np.broadcast_to(g.BEAM['direction'], (n, 3)).copy(),
               np.full(n, g.BEAM['energy_keV']), seed=spec['seed'], start=0, fluorescence=True)
h = g.valid_spectrum(r['escaped_spectrum'])
old = np.asarray(saved['arms']['production']['histograms_0_120_keV'][0], float)
identical = bool(r['completed'] == n and h[120:].sum() == 0 and np.array_equal(h[:120], old))
out = dict(stage='A4u-H7 H3b batch 0 rerun', batch=0, start=0, histories=n, seed=spec['seed'], fault=spec['fault'],
           completed=int(r['completed']), escaped_total=int(h.sum()), bins_compared='0-120 keV (saved range); '
           'counts above 120 keV required to be zero', differing_bins=int((h[:120] != old).sum()),
           seconds=round(time.perf_counter() - begin, 2), condition_fields_differing=detail,
           current_sources={k: v for k, v in cond['sources'].items()},
           status='identical' if identical else 'different')
(HERE / 'a4u_h7_h3b_batch0.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
print(out['status'], out['differing_bins'], out['condition_fields_differing'])
raise SystemExit(0 if identical else 1)
