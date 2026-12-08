import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from chatcarlo.gpu.therapy_inputs import DEFAULT_BUNDLE
from docs.validation.gpu.b.b1 import launch, registration, references
from docs.validation.gpu.b.b0.worker import write_result
S = Path(sys.argv[1]); SHA = sys.argv[2]; dest = Path(sys.argv[3]); cpu_root = Path(sys.argv[4])
reg = registration.read()
references.verify_files(references.ROOT, references.read_pins(references.ROOT))
_, spectra = registration.load_bundle(DEFAULT_BUNDLE, reg)
refs = references.load(reg, spectra)
results, out = {}, {}
for job in ('p7', 'axis_60', 'mixed_60_t4', 'mixed_4000_t4'):
    cond = registration.condition(job, reg, 'main')
    results[job] = launch.collect(SHA, S/'res/work/results'/f'main-{job}', dest/job, cond)
    if job in ('p7', 'axis_60'):
        rep = launch.judge_job(job, results[job], refs); write_result(dest/job, 'judge.json', rep); out[job] = rep['status']
for job in ('mixed_60_cpu', 'mixed_4000_cpu'):
    cond = registration.condition(job, reg, 'main')
    if not (cpu_root/job/'batches.json').exists(): out[job]='missing'; continue
    report = json.loads((cpu_root/job/'batches.json').read_text())
    with np.load(cpu_root/job/'scores.npz') as z: arrays = dict(z)
    launch.verify_batches(cond, report, arrays); results[job] = arrays
if all(j in results for j in ('mixed_60_cpu','mixed_4000_cpu')):
    m = launch.judge_mixed(results, reg, dest, phase='main'); write_result(dest, 'mixed.json', m); out['mixed'] = m['status']
print(json.dumps(out, ensure_ascii=False))
