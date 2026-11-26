# Audit change log — branch `audit/fix-protocol-20261126`

## Source commits

- `df3cb0f` — fixed-four Macro-F1, file bootstrap policy, window-level OOF predictions, 28-wide feature-mask ablation. Verification: 8 unittest checks pass after subsequent protocol/source changes.
- `4a8d7e7` — physical defect IDs, LOLO/LODO builders, manifest/cache/feature metadata. Verification: split tests and real-manifest loader gate pass.
- `e509e5f` — changed notebook ablation from first 3 to all 10 seeds and added a regression test. Verification: AST check and full unittest suite pass.

Commits use a one-command Git identity (`Codex <codex@localhost>`) because the checkout had no configured author; no user/global Git configuration was changed. Existing user edits in Pyproject, requirements, and stage-1 notebooks are unstaged and excluded from commits.

## Other changes and checks

1. Environment capture: `requirements.lock.txt`, `environment_diff.json`, relative `run_config.relative.json`; original run config preserved.
2. Hash baseline: `baseline_hashes.sha256` + verifier; `.venv311/Scripts/python.exe exp_env/out/verify_hashes.py` → `checked=6 failures=0`.
3. B1 probe: three feature tables have different hashes; aligned unique 4,563 windows; seed-42 branch prediction differences 22/31/35 windows by pair.
4. Physical IDs added to a copied manifest/table snapshot only; source feature artifacts remain unchanged.
5. Protocol v1.0 fixed and SHA-256 checked by the runner: `6788310bbe4484af35c5ee9f9630a015b954995fd24a11bcae81b3a669dbd7b0`.
6. Train-only band review: 17 split plots and sidecars; visual review only; deployment band remains 2300–3800 Hz.
7. Historical fixed-four recompute: `.venv311/Scripts/python.exe audit/recompute/historical_fixed_metrics.py` → 1,200 predictions, 3 methods, 1 variant, 40 files, 10 seeds, 13 groups. Output under `audit/recompute/historical_fixed_metrics/`.
8. Full unittest command: `.venv311/Scripts/python.exe -m unittest discover -s audit/tests -v` → `Ran 8 tests ... OK`.
9. Confirmatory run: `.venv311/Scripts/python.exe exp_env/out/run_confirmatory.py`; output only in `exp_env/out/confirm_20261126/results/`. At last update 5/42 LOLO combinations complete; separate LODO process is active under results_lodo; runner is active and resumable at completed-combo boundaries.
10. Partial output integrity check: `.venv311/Scripts/python.exe exp_env/out/verify_confirmatory_outputs.py --allow-incomplete` → `verified_combinations=5/42; files_per_seed=40; seeds=10; window_rows_per_seed=4563; complete=False; verification=PASS`.

Do not treat intermediate results as complete: current LOLO/LODO score and non-inferiority tables are pending all 42 combinations.
