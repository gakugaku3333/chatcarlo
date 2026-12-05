"""A4u H7: cross-stage identity check (plan 2026-11-03 row 112, reduced form approved 2026-12-05).

Reads saved records and files on disk only. Starts no simulation and prints no physics value.
Every field is checked against an explicit expectation; a missing field is a failure, not a pass.
Source-hash differences pass only through RESOLVED below, which names the stages, the old and
new hash and the evidence (a saved file that this script re-reads, or a check it recomputes).

v2 after Codex review 1 (data/logs/codex_a4u_h7_review.md, 2026-12-05).
Run: PYTHONPATH=. .venv/bin/python docs/validation/gpu/g5/a4u_h7.py  ->  a4u_h7.json
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from docs.validation.gpu.g5 import a4u_gates, a4u_h4_gate as h4  # noqa: E402
from chatcarlo.gpu import physics_sets  # noqa: E402

GPU = ROOT / 'chatcarlo/gpu'
EGS5 = HERE / 'a4_run/egs5'
SOURCE_EXT = ('.h', '.cpp', '.cu', '.py')
EXPECTED_SPEC = {'H3a': 'local-deposition', 'H3b': 'local-deposition',
                 'H5_20': 'electron-transport', 'H5_60': 'electron-transport',
                 'PDD_20keV_0.25cm_new_N': 'electron-transport', 'PDD_60keV_1.0cm_existing': 'electron-transport',
                 'PDD_60keV_0.25cm_preregistered': 'electron-transport'}
H6_MANDATORY = ('A1', 'A2', 'A3', 'B', 'B6', 'C2')
# User acknowledgement of the substitute evidence (needs_user rows), keyed by (file, old sha256).
USER_ACK = {('g5_base.h', '1403e2d0783c390a86494521be215bd8a7c6a403a5d436f04d0a18df5930cb96'): '2026-12-05 「了承して閉じる」',
            ('photon_physics.h', '04a764e19b072012c4cf03bea7c078852e9447c12968480932370e8e4bbd382b'): '2026-12-05 「了承して閉じる」'}

# Source-hash differences already explained. `stages` must cover every stage holding `old`;
# `new` must equal the current tree. Kinds:
#   procedure_A        A4U.md 2026-11-05: one-field, comment-only, batch bit-identical (recorded then)
#   cpu_preprocessor   change confined to #if defined(P5_GPU); recomputed here with c++ -E
#   batch_rerun        one batch rerun with the current tree, evidence JSON re-read here. NOT procedure A
#                      when the condition differs in more than one field -> needs user acknowledgement
RESOLVED = [
    dict(file='photon_physics.h', stages={'H5_20', 'H5_60'}, kind='procedure_A',
         old='a9c89e4b4b5036ed0f8d3ff78e1e9003340c0ce6309556c15799a35aa919ce6c',
         new='161bdd9b5eaaddea62aea30af783eca9ec124d2f86efe13bd0e36c30e5ce31a1',
         evidence='A4U.md "封印の不一致の扱い" 適用の実例 (2026-11-05): one field, comment-only, batch 0 and all 100 batches identical'),
    dict(file='g5_base.h', stages={'H3a', 'H3b', 'H5_20', 'H5_60', 'PDD_20keV_0.25cm_new_N',
                                   'PDD_60keV_1.0cm_existing', 'PDD_60keV_0.25cm_preregistered'},
         kind='cpu_preprocessor', commit='13e4305',
         old='1403e2d0783c390a86494521be215bd8a7c6a403a5d436f04d0a18df5930cb96',
         new='f29f8534f2e813821323291bac37c44927fb100ee2cb6a1baa68118c7d59266a',
         evidence='all listed stages ran the CPU twin; 7045bbb added NAN inside #if defined(P5_GPU)'),
    dict(file='photon_physics.h', stages={'H3b'}, kind='batch_rerun',
         old='04a764e19b072012c4cf03bea7c078852e9447c12968480932370e8e4bbd382b',
         new='161bdd9b5eaaddea62aea30af783eca9ec124d2f86efe13bd0e36c30e5ce31a1',
         evidence_file='a4u_h7_h3b_batch0.json'),
]


def load(rel):
    return json.loads((HERE / rel).read_text())


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tree_file(name):
    """The one current file of this name: chatcarlo/gpu first, then this directory. None if 0 or >1.
    run_gates.py / run_egs5_60kev.py come from docs/validation/gpu/g2, as chatcarlo/gpu/bundle.py copies them."""
    if name in ('run_gates.py', 'run_egs5_60kev.py'):
        return ROOT / 'docs/validation/gpu/g2' / name
    for base in (GPU, HERE):
        hits = [p for p in base.rglob(name) if p.is_file() and 'build' not in p.parts]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def sources_with_path(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith(SOURCE_EXT) and isinstance(v, str) and len(v) == 64:
                out.append((f'{path}.{k}', k, v))
            else:
                sources_with_path(v, f'{path}.{k}', out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            sources_with_path(v, f'{path}[{i}]', out)
    return out


def main():
    h2 = load('a4u_h2_after_table_fix.json')
    h3a = load('a4u_h3a.json')
    h3b = load('a4u_h3b.json')
    h5 = load('a4u_h5.json')
    pdd = load('a4u_pdd_final.json')
    h6_run = load('a4u_h6_run/t4_s11_run.json')
    h6_judge = load('a4u_h6_run/t4_s11_judgement.json')
    conds = {'H3a': h3a['identity'], 'H3b': h3b['condition']}
    conds.update({f'H5_{e}': c['condition'] for e, c in h5['cases'].items()})
    conds.update({f'PDD_{k}': r['condition'] for k, r in pdd['results'].items()})
    checks = []

    def check(name, ok, detail):
        checks.append(dict(check=name, status='match' if ok else 'mismatch', detail=detail))

    # 1. Verdicts. H3b: fail is the recorded outcome (closed unexplained, user decision 2026-11-04);
    #    the plan's acceptance "H3b passed" is NOT met and is reported as such, not waived.
    h6_gates = {g: (h6_judge.get('gates') or {}).get(g, {}).get('status') for g in H6_MANDATORY}
    for name, sub in ((h6_judge['gates']['B'].get('gates') or {})).items():
        h6_gates[f'B.{name}'] = sub.get('status') if isinstance(sub, dict) else sub
    verdicts = dict(H3a=h3a['status'], H3b=h3b['status'], H5=h5['status'],
                    **{f'H5_{e}': c['status'] for e, c in h5['cases'].items()},
                    H6_run=h6_run['status'], H6_session=h6_run.get('session'),
                    H6_judgement=h6_judge['status'], H6_gates=h6_gates)
    check('gate_verdicts',
          verdicts['H3a'].startswith('pass') and verdicts['H5'] == 'pass'
          and all(verdicts[f'H5_{e}'] == 'pass' for e in h5['cases'])
          and verdicts['H6_run'] == 'complete' and verdicts['H6_session'] == 'g5-a4u-h6-7b435e9422bd'
          and verdicts['H6_judgement'] == 'pass' and all(v == 'pass' for v in h6_gates.values())
          and verdicts['H3b'] == 'fail',
          dict(recorded=verdicts, H3b_acceptance='not met: H3b closed as fail, unexplained residual '
               '(user decision 2026-11-04); recorded, not waived'))

    # 2. Each record's seal reproduces from its own condition (ties N, seed, sources, tables, edges/cum).
    seals = {'H3b': (h4.digest(h3b['condition']), h3b['condition_sha256'])}
    seals.update({f'H5_{e}': (h4.digest(c['condition']), c['condition_sha256']) for e, c in h5['cases'].items()})
    seals['H3b.bundle'] = (h4.digest(h3b['condition']['inputs']), h3b['condition']['bundle_sha256'])
    check('record_seals_reproduce', all(a == b for a, b in seals.values()),
          {k: dict(recomputed=a, recorded=b) for k, (a, b) in seals.items()})

    # 3. D13 list hash: code constant, H2 record, H3a record.
    h2_hash = h2.get('divergence_sha256') or h2.get('branches', {}).get('divergence_sha256')
    d13 = dict(code=a4u_gates.DIVERGENCE_SHA256, H2=h2_hash, H3a=h3a['identity'].get('divergence_sha256'))
    check('D13_divergence_sha256', len(set(d13.values())) == 1 and None not in d13.values(), d13)

    # 4. Physics set: every stage declares the one name with its expected specialization, and the
    #    (id, tag) equals what the current code declares for that specialization.
    rows = {}
    for stage, spec in EXPECTED_SPEC.items():
        rec = conds[stage].get('physics_set')
        now = physics_sets.declaration(specialization=spec)
        rows[stage] = dict(recorded=rec, current=now, ok=rec == now)
    rows['H6'] = dict(recorded=None, ok=None, note='H6 run.json declares no physics_set; its bundle '
                      'hashes physics_set.h / physics_sets.py, checked in sources below')
    check('physics_set', all(r['ok'] for k, r in rows.items() if k != 'H6'), rows)

    # 5. EGS5 seals: every recorded hash (top level and inside the condition) against the file.
    def egs(stage, rel):
        if stage == 'H3b':
            return ROOT / rel
        top, _, name = rel.partition('/') if '/' in rel else ('main', '', rel)  # bare name = main run
        if stage.startswith('H5_') or stage.startswith('PDD_60'):
            e = '20' if stage.endswith('20') else '60'
            return EGS5 / ((f'h5_main_{e}kev' if top == 'main' else f'h4_pilot_{e}kev')) / name
        return EGS5 / 'pdd_20kev' / rel  # PDD 20 keV: its own EGS5 run, single file at top level
    seal_rows = []
    items = [('H3b', h3b['reference']['path'], h3b['reference']['sha256']),
             ('H3b', h3b['reference']['path'], h3b['condition']['reference']['sha256'])]
    for stage, c in conds.items():
        for rel, s in (c.get('reference_files') or {}).items():
            items.append((stage, rel, s))
    for k, r in pdd['results'].items():
        if not r.get('reference_files'):
            items.append((f'PDD_{k}', 'top-level reference_files', None))
        for rel, s in (r.get('reference_files') or {}).items():
            items.append((f'PDD_{k}', rel, s))
    for stage in ('H5_20', 'H5_60', 'PDD_20keV_0.25cm_new_N', 'PDD_60keV_1.0cm_existing',
                  'PDD_60keV_0.25cm_preregistered'):
        if not conds[stage].get('reference_files'):
            items.append((stage, 'condition.reference_files', None))
    required = {'main/config.json', 'main/summary.json', 'main/result.npz', 'pilot/config.json', 'pilot/summary.json'}
    for stage in ('H5_20', 'H5_60', 'PDD_60keV_1.0cm_existing', 'PDD_60keV_0.25cm_preregistered'):
        for rel in sorted(required - set(conds[stage].get('reference_files') or {})):
            items.append((stage, f'missing required {rel}', None))
    for stage, rel, s in items:
        path = egs(stage, rel) if s else None
        got = sha_file(path) if path and path.exists() else None
        seal_rows.append(dict(stage=stage, file=rel, recorded=s, actual=got, ok=bool(s) and got == s))
    check('EGS5_seals', all(r['ok'] for r in seal_rows), seal_rows)

    # 6. N, seed and source spectrum against each sealed EGS5 config and the CPU twin's own record.
    ns = []
    for stage in ('H5_20', 'H5_60', 'PDD_20keV_0.25cm_new_N', 'PDD_60keV_1.0cm_existing',
                  'PDD_60keV_0.25cm_preregistered'):
        c = conds[stage]; e = c['energy_keV']
        cfg_dir = EGS5 / ('pdd_20kev' if stage.startswith('PDD_20') else f'h5_main_{e}kev')
        cfg = json.loads((cfg_dir / 'config.json').read_text())
        edges, cum = h4.mono(e)
        row = dict(stage=stage, CPU_N=c['N'], CPU_seed=c['cpu_seed'], EGS5_N=c['EGS5_N'], EGS5_seed=c['EGS5_seed'],
                   config_N=cfg.get('N'), config_seed=cfg.get('seed'),
                   edges_cum_equal_mono=bool(np.array_equal(c['edges'], edges) and np.array_equal(c['cum'], cum)),
                   config_spectrum_equal_mono=cfg.get('spectrum_arrays_sha256') == h4.array_hash(edges, cum))
        row['ok'] = (cfg.get('N') == c['EGS5_N'] and cfg.get('seed') == c['EGS5_seed'] and c['N'] > 0
                     and isinstance(c['cpu_seed'], int) and c['cpu_seed'] >= 0
                     and row['edges_cum_equal_mono'] and row['config_spectrum_equal_mono'])
        ns.append(row)
    for stage, n, seed in (('H3a', h3a['identity']['n_histories_per_run'], h3a['identity']['seeds']),
                           ('H3b', h3b['condition']['arms']['production']['histories'],
                            h3b['condition']['arms']['production']['seed'])):
        ns.append(dict(stage=stage, N=n, seed=seed, ok=bool(n and n > 0 and seed is not None),
                       note='no external reference config to compare; sealed inside the record'))
    b_seeds = h6_run['tasks']['B']
    ns.append(dict(stage='H6.B', seeds=b_seeds['seeds'], expected=b_seeds['expected_cpu']['seeds'],
                   ok=b_seeds['seeds'] == b_seeds['expected_cpu']['seeds']))
    check('N_seed_source', all(r['ok'] for r in ns), ns)

    # 6b. Therapy tables equal across H5 and PDD; H6 A3 bundle equal in run and judgement.
    tables = {k: c['table_hashes'] for k, c in conds.items() if 'table_hashes' in c}
    names = sorted({n for t in tables.values() for n in t})
    tdiff = {n: {k: t.get(n) for k, t in tables.items()} for n in names if len({t.get(n) for t in tables.values()}) != 1}
    check('therapy_tables', len(tables) == 5 and not tdiff, dict(stages=sorted(tables), differing=tdiff))
    run_b, judge_b = h6_run['tasks']['A3']['bundle'], h6_judge['gates']['A3']['bundle']
    need = {'tables.npz', 'spectrum.npz', 'geometry.npz', 'physics_set.h', 'physics_sets.py', 'photon_physics.h'}
    check('H6_A3_bundle', run_b == judge_b and need <= set(run_b['files']),
          dict(run_equals_judgement=run_b == judge_b, missing=sorted(need - set(run_b['files'])),
               note='tables/spectrum/geometry npz are the sealed bundle itself; no tree copy to compare'))

    # 7. Source files: every recorded hash with its record path; current tree must hold exactly one file.
    recs = {'H6': h6_run,  # H2 is outside row 112's list (read only for the D13 hash above)
**{k: v for k, v in conds.items()}}
    found = []
    for stage, rec in recs.items():
        for path, name, s in sources_with_path(rec, stage, []):
            found.append(dict(stage=stage, path=path, file=name, sha256=s))
    current = {}
    for name in sorted({f['file'] for f in found}):
        p = tree_file(name)
        current[name] = dict(path=str(p.relative_to(ROOT)) if p else None, sha256=sha_file(p) if p else None)
    resolutions = []
    unresolved = []
    for f in found:
        cur = current[f['file']]['sha256']
        if cur is None:
            unresolved.append(dict(f, reason='not exactly one file in the current tree'))
            continue
        if f['sha256'] == cur:
            continue
        stage = f['stage']
        hit = [r for r in RESOLVED if r['file'] == f['file'] and r['old'] == f['sha256'] and r['new'] == cur
               and stage in r['stages']]
        if not hit:
            unresolved.append(dict(f, current=cur, reason='no resolution for this stage/old/new'))
        else:
            resolutions.append(dict(f, current=cur, kind=hit[0]['kind']))
    by_file = {}
    for f in found:
        by_file.setdefault(f['file'], {}).setdefault(f['sha256'], set()).add(f['stage'])
    check('sources', not unresolved,
          dict(unresolved=unresolved, resolved=resolutions, current=current,
               differing={k: {s: sorted(st) for s, st in v.items()} for k, v in by_file.items()
                          if len(v) > 1 or next(iter(v)) != current[k]['sha256']}))

    # 8. Evidence behind each RESOLVED entry actually used.
    used = {(r['file'], r['sha256']) for r in resolutions}
    ev = []
    for r in RESOLVED:
        if (r['file'], r['old']) not in used:
            continue
        row = dict(file=r['file'], old=r['old'], kind=r['kind'])
        if r['kind'] == 'procedure_A':
            row.update(ok=True, evidence=r['evidence'], needs_user=False)
        elif r['kind'] == 'cpu_preprocessor':
            old_src = subprocess.run(['git', 'show', f"{r['commit']}:chatcarlo/gpu/{r['file']}"], cwd=ROOT,
                                     check=True, capture_output=True).stdout
            outs = []
            with tempfile.TemporaryDirectory() as tmp:
                for label, data in (('old', old_src), ('new', (GPU / r['file']).read_bytes())):
                    p = Path(tmp) / f'{label}.h'; p.write_bytes(data)
                    outs.append(subprocess.run(['c++', '-E', '-P', '-x', 'c++', '-std=c++11', str(p)],
                                               check=True, capture_output=True).stdout)
            row.update(old_matches_record=sha_bytes(old_src) == r['old'],
                       preprocessed_sha256=[sha_bytes(o) for o in outs], ok=sha_bytes(old_src) == r['old'] and outs[0] == outs[1],
                       needs_user=True, evidence=r['evidence'] + '; preprocessed without P5_GPU, CPU flags',
                       note='not procedure (A): no saved batch exists for H5/PDD (raw batches deleted 2026-11-05)')
            devices = {st: conds[st].get('device', 'cpu (therapy CPU twin; no device field)') for st in r['stages']}
            row['devices'] = dict(sorted(devices.items()))
            row['ok'] = row['ok'] and all('cpu' in str(d) for d in devices.values())
        else:
            e = load(r['evidence_file'])
            tree_ok = (set(e['current_sources']) >= {'g5_base.h', 'photon_physics.h'}
                       and all(sha_file(GPU / n) == s for n, s in e['current_sources'].items()))
            prod = h3b['condition']['arms']['production']
            tree_ok = tree_ok and (e['start'] == 0 and e['histories'] == prod['batch_size'] == e['completed']
                                   and e['seed'] == prod['seed'] and e['differing_bins'] == 0)
            row.update(ok=e['status'] == 'identical' and tree_ok, evidence_file=r['evidence_file'],
                       evidence_status=e['status'], evidence_sources_equal_current_tree=tree_ok,
                       condition_fields_differing=e['condition_fields_differing'],
                       needs_user=len(e['condition_fields_differing']) > 1,
                       note='procedure (A) covers a one-field difference only; this condition differs in '
                            'more than one field, so the batch identity is evidence, not procedure (A)')
        ev.append(row)
    check('resolution_evidence', all(r['ok'] for r in ev), ev)

    for r in ev:
        if r.get('needs_user') and (r['file'], r['old']) in USER_ACK:
            r['user_acknowledged'] = USER_ACK[(r['file'], r['old'])]
    needs_user = [r for r in ev if r.get('needs_user') and not r.get('user_acknowledged')]
    ok = all(c['status'] == 'match' for c in checks)
    out = dict(stage='A4u-H7', version=2, scope='identity only; no physics value is computed or printed',
               status=('pass_pending_user_acknowledgement' if needs_user else 'pass') if ok else 'mismatch',
               needs_user=needs_user, checks=checks)
    (HERE / 'a4u_h7.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=sorted) + '\n')
    for c in checks:
        print(f"{c['status']:9s} {c['check']}")
    print('status:', out['status'])
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
