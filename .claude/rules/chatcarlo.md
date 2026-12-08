---
paths:
  - "chatcarlo/**"
  - "tests/**"
  - "examples/**"
  - "scripts/fetch_*.py"
  - "docs/egs5_crosscheck/**"
  - "docs/speedup_baseline/**"
  - "docs/gpu_speedup/**"
  - "docs/plan_*.md"
---

# ChatCarlo package — architecture and design rules

Moved from CLAUDE.md's "Architecture" section on 2026-10-19 (headings kept). The data-provenance table, the R
interpretation guide and "Known sharp edges" stay in CLAUDE.md because they apply to every run.

## Public scene entry

| Scene marker | CLI route |
|---|---|
| `tally: {kind: pdd_ocr}` | Electron transport in the fixed water slab. Use `geometry[0].lateral: infinite` and the fixed source and geometry in [the water example](../../examples/therapy/water_pdd_ocr.yaml). |
| `template: prostate_seed_7field` | Seven-field seed case. Use [the seed example](../../examples/therapy/prostate_seed_7field_template.yaml) and supply `--bundle` for generation, approval and execution. |
| `domain: therapy_mv` | Legacy water or seed input with a migration warning. |
| No marker | Diagnostic route, up to 150 keV. |

Water and seed read histories, seed and engine from YAML `run:`. When the code version changes, use a new output
directory and regenerate approval with `preview` → `approve` → `run`.

## Transport

**Transport is not voxelized.** Geometry stays as analytic primitives (box/cylinder/sphere in
[geometry.py](../../chatcarlo/geometry.py)); each photon steps to the next material boundary by an analytic ray/primitive
intersection distance ([transport.py](../../chatcarlo/transport.py)). This is analytic surface tracking, not Woodcock
delta-tracking: each segment has one homogeneous material, so μ is constant along a step and no virtual-collision
rejection is needed. Overlapping objects resolve by list order (later wins); open space is `background` (default air).

**Module layout around the kernel**: `transport.py` is only the transport loop + `run_transport`. Spectrum generation
(SpekPy/Kramers, heel off-axis spectra) is in [spectrum.py](../../chatcarlo/spectrum.py); source/field sampling and the mAs
photon-count calibration in [source.py](../../chatcarlo/source.py); interaction angle/energy sampling in
[physics.py](../../chatcarlo/physics.py); trajectory recording for `trace` in [trajectory.py](../../chatcarlo/trajectory.py);
dose-map conversion and the non-physical-max warnings in [diagnostics.py](../../chatcarlo/diagnostics.py); the terminal
planar detector tally (primary/scatter discrimination) in [detector.py](../../chatcarlo/detector.py) — plan:
[docs/ai/plans/2026-08-03-scatter-phase0-detector-tally.md](../../docs/ai/plans/2026-08-03-scatter-phase0-detector-tally.md).
`detector.py` stays here as a ChatCarlo feature even though the scatter-correction research moved to `~/Projects/mcscatter`
(see CLAUDE.md); it serves that project as an *independent* cross-check of MC-GPU's image tally. Do not delete it.

**Experimental parallel implementation**: [kernel.py](../../chatcarlo/kernel.py) is a from-scratch Numba per-history
scalar kernel (Phase B of [docs/plan_chatcarlo_speedup_post_egs5.md](../../docs/plan_chatcarlo_speedup_post_egs5.md);
box geometry only). Its dose grid uses the Numba scalar DDA in [tally_njit.py](../../chatcarlo/tally_njit.py) by default,
with the audited NumPy `tally.accumulate_track_length_multi` kept as the `use_njit_dda=False` reference/fallback.
`transport.py` remains the production path and the permanent reference that `kernel.py` is **statistically**
cross-checked against (MT19937 vs PCG64, so not bit-identity; see the plan doc's "Phase Bの検証戦略"). Before extending
or duplicating transport logic, check whether it already exists in `kernel.py`. `run --engine kernel` is an opt-in
Phase 1 adapter (box-only, monochromatic, parallel field, one effective worker; source origins via
`sample_source_photons`; same batch R/SEM tracking as numpy).

**GPU**: a measured ceiling for an existing diagnostic-energy GPU code (unmodified DIDSR/MCGPUv1.3_PCD on a Colab T4) is in
[docs/gpu_speedup/route1_mcgpu/RESULTS.md](../../docs/gpu_speedup/route1_mcgpu/RESULTS.md) (headline basis: vs EGS5's
single-threaded `-O` build, user decision 2026-08-13; EGS5 throughput in
[docs/egs5_crosscheck/speed_comparison/RESULTS.md](../../docs/egs5_crosscheck/speed_comparison/RESULTS.md)). It is an
upper-bound reference from another code, not a promise for this one. Route 2 (CUDA port of `kernel.py`) was scoped, not
implemented: [docs/gpu_speedup/route2_scoping/RESULTS.md](../../docs/gpu_speedup/route2_scoping/RESULTS.md) — every scene
under `examples/` is blocked for several reasons at once (cylinder/sphere, polychromatic `kvp`, divergent `rect`,
`mas`/`ctdi_vol_mGy`/`heel_effect`/`rotation`), and a heightfield primitive would be needed for the scatter line.

**GPU engine G1 (2026-10-21, implemented)**: `chatcarlo/gpu/` — one C++ history function (ported from `kernel.py`'s
diagnostic physics) built as a CPU twin (clang, ctypes) and a CUDA kernel (CuPy NVRTC), Philox per history, host-side
source sampling. G4 CLI: `run --engine gpu --gpu-device cpu|colab` (Colab requires `preview` → `approve RUN_DIR` → `run`; detector images: NPZ/JSON/PNG; receipts carry the observed native-call arguments, and CUDA source directions are checked against an independent replay on the same VM because float rounding differs between Mac and VM — G4 results: docs/validation/gpu/g4/RESULTS.md). API: `run_transport(..., engine="gpu", gpu_device="cpu"|"cuda", source_seed=...)` (seed required;
box-only, `kvp`/`spectrum`, `rect`/`cone`/`parallel`, plane detector, voxel dose grid (G2a API; G2b CLI `run --engine gpu --dose-grid`, also through Colab approval); no `mas`, heel, rotation,
cylinder/sphere — `gpu_engine_compatible` refuses with a reason). Colab launchers must retry upload/download/exec on CLI errors (not only timeouts) and retry `stop`; if `colab new` prints an OAuth URL, the user runs `colab new` once in a terminal (lessons_learned 2026-10-30). Colab runs go through `chatcarlo.gpu.colab_driver`
(hash-verified bundles and receipts). Gates: CPU twin vs `transport.py` statistically (51 quantities |z|≤3; since A4u a fixed list of quantities diverges by design, see Physics), T4 GPU vs
CPU twin within rounding: [docs/validation/gpu/g1/RESULTS.md](../../docs/validation/gpu/g1/RESULTS.md). NVRTC has no
host `<cmath>` macros (`INFINITY`, `NAN`): CPU-only gates cannot catch GPU compile errors. This rule was written
after `INFINITY` (2026-10-21) and broken again by `NAN` (2026-11-07, A4u's `photon_physics.h` in the diagnostic
chain, which cost a T4 session), so it is now **enforced by `tests/test_gpu_nvrtc_macros.py`** — a preprocessor pass
over the same sources the launchers hand to CuPy, failing on any host-only macro, `#include <...>` or `std::` that
survives into the `P5_GPU` branch. Run it before any T4 session; it needs no GPU and takes 0.3 s. A real NVRTC
compile is still different, so a new or changed kernel also gets a **compile-only T4 smoke** that builds every
module without stopping at the first failure (pattern: `a4u_h6_run/t4_compile_smoke.json`, 7 builds in 152 s). G2a (2026-10-22): track-length kerma/H*(10) voxel tally on the GPU engine (`run_transport(engine="gpu", dose_grid=True)`, Python API only; CLI/Colab approval is G2b). CPU/GPU grid values differ by up to ~3e-9 relative per voxel because last-bit coordinate differences shift track length between neighbouring voxels (totals conserved): compare grids per voxel with a relative tolerance plus conservation, not a summation-rounding bound — docs/validation/gpu/g2/RESULTS.md. G2b (2026-10-23): the CLI dose grid goes through preview → approve → Colab, with the grid spec in `job.grid` only (docs/validation/gpu/g2b/RESULTS.md). CUDA grid sums are not bit-reproducible run to run for the same seed (last-bit wobble, likely atomicAdd order; integer records do match): compare reruns/resumes with byte equality on integer records and a relative tolerance on floats, and allow far more for R/SEM (variance cancellation amplifies the wobble ~1000×; observed 6e-12). Source sampling must not depend on the NumPy version: `Generator.uniform` rounds differently in NumPy 2.4 (Mac) and the one on Colab, which stopped the byte-exact source check (2026-10-24); `source.py` and `gpu/source_host.py` use the written-out `low + (high-low)*rng.random(n)` and must stay identical. G2–G5: parent plan
`docs/ai/plans/2026-10-21-chatcarlo-gpu-engine.md`.

**Adding a CLI capability → update the entry tables**: when a stage makes something new reachable from the CLI (an output, an engine, a scene key), update the capability table in `.claude/skills/vive-interview/SKILL.md` (段階2・段階3) in the same change, and put it in the plan's acceptance criteria. G4 (2026-10-21) made detector images available but the table still said "入口から出す手段がない" until 2026-10-24 (Codex reading the same file would have refused the request).

**3D dose overlay (2026-10-22)**: `preview --dose X.npz [--quantity h10|dose]` (`chatcarlo/dose3d.py`) embeds a thinned subset of an existing `.npz` into the preview HTML; colours use the turbo map (low blue, high red; changed from inferno on user request 2026-10-22; initial range = 1st–99th percentile of reliable voxels, above H drawn in the top colour), voxels failing the R/batch rule are grey, near-source air is hidden, and it refuses `--engine gpu --gpu-device colab`. Verification: docs/validation/dose3d/RESULTS.md.

**Colab CLI runs (all GPU stages, not only MV)**: the operating rules in [mv.md](mv.md) "Which code to use" apply here too — poll the VM with `colab exec` **every 10 minutes** (user decision 2026-10-21), collect finished results at every poll, always `colab stop`. A new launcher must reuse `chatcarlo.gpu.colab_driver` (bundle split, `_bootstrap`, `verify`) and bound every `colab` call with a timeout; run an independent watchdog on the launcher's heartbeat/log so a stuck launcher is noticed; start child tools (ncu, workers) with `start_new_session=True` and kill the whole process group on timeout, because a plain `subprocess.run(timeout=)` kills only a `/bin/sh` wrapper and leaves the tool running. A local `run --engine gpu` of a scene with a detector writes `chatcarlo_out/<condition hash>/detector.npz` in the current directory unless `--detector-out` is given (`gpu/cli_run.py:62`); for trial/timing runs pass `--detector-out` into the scratchpad. Incidents behind these rules: [docs/history/2026-11.md](../../docs/history/2026-11.md). The project-independent version of these operating rules (detached execution past `colab exec`'s ~1-minute reply timeout, 10-minute polls, the ~150 MB upload limit, the on-VM compile smoke) is the user-level skill `/colab-gpu` (`~/.claude/skills/colab-gpu`, 2026-11-18): when a rule here changes, change it there too, and vice versa.

**`run --workers N` leaves orphans when the parent dies**: 9 `multiprocessing` children were found alive on
2026-11-09 with `PPID 1`, CPU 0%, the oldest **15 days** old (an 8-worker pool from 10-24 plus one from 10-31).
They hold no work and show up in no disk or test check, so nothing notices them. The pool's cleanup on an
abnormal parent exit (`close`/`join`, child reaping on a signal) has **not** been verified -- check it before
trusting `--workers` in a long unattended run, and look for leftovers afterwards
(`ps -axo pid,ppid,lstart,etime,%cpu,command | grep multiprocessing-fork`). `/shime` now checks this every time.

## Physics

Photoelectric / Compton / Rayleigh. **Bound Compton**: free-electron Klein-Nishina via Kahn rejection, then an extra
S(Z,q)/Z rejection from `xraylib.SF_Compt`; compounds by mass-fraction-weighted element pick. **Rayleigh**: atomic form
factor F(Z,q) via `xraylib.FF_Rayl`, element picked the same way; angle by inverse-transform sampling on a cumulative
F(Z,q)² table in x≡q², then a (1+cos²θ)/2 rejection (≥50% acceptance, the same two-stage scheme as EGS5;
[docs/plan_rayleigh_compton_importance_sampling.md](../../docs/plan_rayleigh_compton_importance_sampling.md)).
Electron range is neglected (kerma approximation, local absorption), except that photoelectric absorption samples K-shell
fluorescence (`sample_fluorescence` in physics.py; K-shell only, no cascade/L-shell; lines below 5 keV absorbed
locally). An emitted photon continues isotropically at the line energy. `physics.fluorescence` in scene.yaml (default
`true`); off reproduces local absorption. Design and checks: [docs/plan_fluorescence.md](../../docs/plan_fluorescence.md).
Tests: [tests/test_transport.py](../../tests/test_transport.py) (Beer-Lambert `exp(-μt)`),
[tests/test_fluorescence.py](../../tests/test_fluorescence.py) (K-edge data vs xraylib, energy conservation on/off,
emission rate vs K-shell fraction × ω_K).

### GPU precision (G5, 2026-12-06)

Diagnostic CUDA runs default to `'mixed'` (coordinates and arithmetic in float32; tables, interpolation
weights and accumulators in double; boundaries by the t method). The CPU twin stays `'double'`; `--gpu-precision double`
restores the old kernel. `core.mixed_precision_check` warns (does not stop) on faces closer than ~16 float32 steps
or on boxes that collapse to zero width (they are then ignored); it rejects only a collapsed world and invalid source
directions. Gates and the lead-slab measurement (its −0.08% in-beam air kerma is the two arms' different source seeds, not precision):
[plan](../../docs/ai/plans/2026-12-06-chatcarlo-gpu-g5-mixed-precision.md).

### GPU physics vs `transport.py` (A4u, D13 — models differ on purpose)

The GPU engine registers one set, `chatcarlo-photon-electron-v1`, with two compile-time specializations
(`physics_sets.py`); `transport.py`/`kernel.py` were not changed.

| | `transport.py` / `kernel.py` | GPU `local-deposition` (id 1, diagnostic) | GPU `electron-transport` (id 2, therapy) |
|---|---|---|---|
| Photoelectric relaxation | K shell only, lines < 5 keV absorbed | all shells + Coster-Kronig, lines ≥ 5 keV, secondary-photon stack | all shells + Coster-Kronig; photons cut at 10 keV (`G5_ELECTRON_PHOTON_CUT`), so 5–10 keV lines deposit locally |
| Electrons | kerma approximation | local deposition | transported (ESTAR stopping, ELSEPA-GS elastic, brems, annihilation) |
| Band / quantities | ≤ 150 keV; kerma, H*(10) | 5–150 keV; local deposit, track-length kerma, H*(10) | declared band 5 keV–10 MeV (transported photons ≥ 10 keV); absorbed dose |

Diagnostic GPU totals and elemental selection use sealed per-material tables on smooth intervals and the elemental tables
at absorption edges and outside the tabulated range. R1 limits relative totals error to 1e-6 and elemental weight error to 1e-12.
T4 and L4 are FP64-throughput limited in this kernel, so extra double-precision instructions directly affect runtime. **Before planning a GPU speed change, measure a scratch trial on T4** (`docs/validation/gpu/trial_launch.py`): the CPU twin ranked causes differently (C3: CPU 1.88→1.27, T4 2.47→1.87 for the same change; lessons「GPU の速さは」, recurred 2026-12-06; the plan template requires the trial result).
The table code lives in `photon_table.h`: `photon_physics.h` must stay byte-identical because `a4u_d2_fixed.json` pins its
per-function hashes for the therapy bundles (C3, 2026-12-06; record `docs/validation/gpu/g5/A4U.md`).

**D13 procedure (user decision 2026-11-03, minimal option)**: the quantities expected to differ were fixed before
measuring — `a4u_gates.DIVERGENT`, the 4 detector fluorescence-ancestry fluences `s2:category:3:{all,roi0,roi1,roi2}`
(hash `138de34f…`). Every other quantity stays a regression against `transport.py` (H2: 61 quantities, H3a: 47); an
unexpected one moving beyond the detectable difference means **stop and consult**, never widen the list. The 4 listed
ones are recorded as a model change and are **not** "validated against EGS5". So `transport.py` stays the permanent
reference for everything outside that list; a CPU/GPU difference outside it is a bug until shown otherwise, one inside
it is expected.

**What is validated (A4u, closed 2026-12-05)** — anything between these points is inference:
- 20 and 60 keV monochromatic in water vs EGS5 (therapy entry, H5 and the central-axis PDD; scope and caveats in the A3 paragraph below).
- Existing diagnostic points vs `transport.py` (H3a), existing MV configurations on T4 (H6).
- 100 keV lead L band (H3b): the 9–16 keV total passes (−2.25%), but **H3b closed as a failure**: 14–15 keV is −13.9% and
  unexplained (15–16 keV is explained by EGS5's line data). Do not call the GPU L-shell relaxation validated.
- Open: H1's lead table seam (+1.13%) is unjudged.

## Dose/H*(10) tallying

Tallying is separate from transport. [tally.py](../../chatcarlo/tally.py)'s `VoxelGrid` is a uniform scoring grid
independent of the geometry. Two estimators are cross-validated in [tests/test_tally.py](../../tests/test_tally.py): a
collision estimator (`energy_deposited`) and a track-length kerma estimator. H*(10) is fluence-based (not kerma),
from the track-length integral normalised by voxel volume (`VoxelGrid.h10_map_pSv`).
`accumulate_track_length` computes the **exact analytic overlap length of each flight segment with every voxel it
crosses** (3D DDA generalising the audited single-box `_segment_box_overlap_cm`) — no sampling, no discretisation, no
boundary-phase artifact. Implementation notes that must not regress (all bit-identical to commit `0c97ab4`):
`accumulate_track_length_multi` shares one traversal between kerma and H*(10); `_segment_grid_traversal_accumulate`
chunks segments so no sort exceeds `_CHUNK_TARGET_INTERSECTIONS` (1,000,000) and runs each chunk's `np.add.at`
immediately (peak memory); `_argsort_within_segment` replaces `np.lexsort` with a single-key `np.argsort`
(key = segment_id + 0.5×fractional position; a fuzz test in `tests/test_tally.py` covers the boundary-collision case the
0.5 scaling exists for). History and measurements: [docs/plan_tally_speedup.md](../../docs/plan_tally_speedup.md) and
[docs/speedup_baseline/tally_exact_resolution_growth.txt](../../docs/speedup_baseline/tally_exact_resolution_growth.txt)
(single measurement script: `docs/speedup_baseline/tally_speedup_timing.py`).
Before fluorescence was modeled the two estimators disagreed by design in high-Z materials (NIST μen/ρ already subtracts
the mean fluorescence escape); with it, the lead track-length/collision ratio went from ~0.38 to ~0.92 (plan_fluorescence).

## Units and calibration

Relative output is `Gy/history` / `pSv/history`. With `source.mas`, `photon_count_through_field` (source.py) uses
SpekPy's absolute fluence for the real photon count through the field, and per-history values are scaled by that count
(not divided again by `n_histories` — see the mAs double-division bug in [docs/lessons_learned.md](../../docs/lessons_learned.md)).

## Statistical uncertainty

First-class output ([docs/plan_statistical_uncertainty.md](../../docs/plan_statistical_uncertainty.md)). Batch statistics
(batch ≡ transport batch of `batch_size` histories) give R = SEM/mean per voxel and per material, on by default
(`track_uncertainty=True`), off with `run --no-uncertainty`. A snapshot-diff accumulator keeps totals bit-identical with
tracking on or off (it only adds `kerma_sum2`/`h10_sum2`/`n_batches_hit`). `run --dose-grid` prints R and the
contributing-batch count next to the max values plus a grid summary; `--dose-out` `.npz` carries
`rel_err_dose`/`rel_err_h10`/`sem_*`/`n_batches`/`n_batches_hit`; `plot --quantity relerr-dose`/`relerr-h10` renders it
(linear 0–0.5, own colormap, zero-batch voxels masked grey). With the default `-n 1e5` and `batch_size` 200,000 there is
M=1 batch and R comes back as an actionable "increase -n or lower --batch-size" message — intentional, not a bug to fix
by raising the default n_histories.

**G5 A3 entry (closed 2026-11-02; docs/validation/gpu/g5/A3_LOCAL.md)**: `therapy_mv/pdd_ocr` uses the package-owned
therapy launcher and sealed external bundle, P7 scoring ±20 cm for both 10 MV and 4 MV.
`seed_ratio` moved to `gpu/seed_entry.py` in A2b (2026-11-03). **A4u (2026-11-03, closed 2026-12-05; model differences and validated scope: Physics, "GPU physics vs `transport.py`"): one registered name, `chatcarlo-photon-electron-v1`, with two compile-time
specializations, `local-deposition` (id 1, diagnostic drivers) and `electron-transport` (id 2, therapy drivers).**
The old names diagnostic-photon-kerma-v1 and therapy-electron-v1 are retired and rejected, so old conditions and
approvals must be regenerated. `validate` on the therapy entry now also accepts 20 keV–10 MeV monochromatic and **20 and 60 keV monochromatic passed against EGS5 on 2026-11-04 (depth curve to 15 cm only; OCR and deeper bins measured, not judged). That depth curve is the laterally integrated whole-slab depth dose, NOT the central-axis PDD users read (confirmed 2026-11-05: `a4u_h4_gate.py:260` scores `groups[:,450:1050]`, which equals the whole-slab field to 3e-15). The central-axis PDD (the quantity users read) was judged on 2026-11-05: **20 keV passes to 4.12 cm depth** (its ROI ends there), and **60 keV passes at 1.0 cm bins to 14.50 cm** -- the same binning as the canonical 2026-10-07 PDD validation, so only the ORDER of that judgement is post hoc, not the width. **At 0.25 cm bins 60 keV is insufficient statistics**, and that 0.25 cm choice was a design error of ours (4x finer than the project standard for this quantity). No disagreement is detected: the systematic central-axis offset is **+0.054% +- 0.165% (1 sigma), i.e. within +-0.33% at 2 sigma**. Counts, per-bin values, caveats (evaluable exactly at the minimum, one historical-2sigma failure) and the pre-registration are in `docs/validation/gpu/g5/a4u_pdd_final.json` and `A4U_PDD_PREREG.md` -- cite those, not this summary; other energies stay unvalidated. Exactly 20 or exactly 10000 keV halves the sampled bin and shifts its centre by +-0.05 keV (recorded, not changed).**
histogram sources (spectra straddling 150 keV included), but **that range is not validated yet**. The A4u gates
are done (H6 passed 2026-11-08, H7 closed 2026-12-05; H0/H1/H2/H3a/H4/H5 passed), but H3b closed as a failure with 14-15 keV
unexplained at -13.9% (H1's lead seam +1.13% was judged a pass on 2026-12-07), so numbers from anything other
than the Mohan spectra are not results of a passed configuration. Plan and records:
`docs/ai/plans/2026-11-03-chatcarlo-gpu-g5-a4u-unified-physics-set.md`, `docs/validation/gpu/g5/A4U.md`.
Shared generation/approval/receipt contracts are in `gpu/contracts.py`; diagnostic condition format is now
`chatcarlo-g5-entry-v1`, invalidating old approvals. Therapy outputs declare absorbed dose (Gy/history)
and raw deposited energy (MeV); H*(10) is unsupported. Statistical and speed validation remain separate.
