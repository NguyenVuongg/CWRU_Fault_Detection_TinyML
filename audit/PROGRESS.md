# Progress log — 2026-11-26

## Done

- Created branch `audit/fix-protocol-20261126` before source edits. Initial user-owned changes are preserved and unstaged.
- B0: pip freeze lock, current-vs-recorded environment diff, relative run-config copy, portable stage-2 notebook source, baseline SHA-256 manifest and verifier. Verifier output: `checked=6 failures=0`.
- B1: hashes/keys/metadata of three feature tables checked; seed-42 window-level diagnostic and perturbation saved under `exp_env/out/probe_20261126/`.
- Fixed Macro-F1 policy across model and confusion-matrix paths: all four labels, absent-class F1=0.
- Added `physical_defect_id` to schema and tables; added guarded LOLO/LODO split builders.
- Confirmed AUD-005 discrepancy: historical main CV used seeds 42–51 while notebook/run_config ablation used 42–44. Changed notebook source to use all ten paired seeds; historical outputs remain unchanged.
- Recomputed historical fixed-four metrics from 1,200 raw file predictions: all three branches have Macro-F1 0.913725, seed SD 0.034264, physical-group bootstrap CI 0.669269–0.984871. Recall/support/confusion are saved under `audit/recompute/historical_fixed_metrics/`.
- [?? ?O] Same-current-code seed 42 probe/full comparison: 40/40 file labels and 4,563/4,563 window labels match; max absolute probability delta 0.0 at file and window level.
- User resolved Normal group as one file per ID and band selection check as qualitative train-only plots.
- Locked `audit/PROTOCOL.md` and `audit/PROTOCOL.sha256` (`6788310bbe4484af35c5ee9f9630a015b954995fd24a11bcae81b3a669dbd7b0`).
- Generated 17 train-only band review plots/sidecars and recorded qualitative review.
- Tests: `.venv311/Scripts/python.exe -m unittest discover -s audit/tests -v` → `Ran 8 tests ... OK`.
- Syntax: `.venv311/Scripts/python.exe -m py_compile src/models.py src/mlp_experiment.py src/io_utils.py src/splitting.py exp_env/out/run_confirmatory.py exp_env/out/summarize_confirmatory.py` → exit 0.
- Confirmatory dry-run: 42 combinations, 3,570 model fits; `dry_run=PASS`.
- Added `exp_env/out/verify_confirmatory_outputs.py`; checks frozen hashes, requested grid, seed/file uniqueness, all 4,563 window keys/seed, source labels/physical IDs and split groups. Partial check passed for 5 complete LOLO combinations.
- [?ANG CH?Y] LOLO runner active at `exp_env/out/confirm_20261126/results/`. Completed 5/42: `lolo|Time|hybrid` (307.4 s), `lolo|Time|hilbert_offline` (316.0 s), `lolo|Time|hilbert_block` (326.1 s), `lolo|Order|hybrid` (314.9 s), `lolo|Order|hilbert_offline` (370.0 s); each 10 seeds ? 4 folds, 40 files, 45,630 window rows. Current combination: `lolo|Order|hilbert_block`.
- [?ANG CH?Y] LODO runner active at `exp_env/out/confirm_20261126/results_lodo/`; separate progress/output root, currently `lodo|Time|hybrid`.

## Commands/evidence

- `.venv311/Scripts/python.exe exp_env/out/verify_hashes.py` → `checked=6 failures=0`.
- `.venv311/Scripts/python.exe exp_env/out/run_confirmatory.py --dry-run` → protocol/input hashes verified; 4 LOLO folds, 13 LODO folds, 42 combinations, 3,570 fits; `dry_run=PASS`.
- `.venv311/Scripts/python.exe exp_env/out/verify_confirmatory_outputs.py --allow-incomplete` → protocol hash and 5 input hashes verified; `verified_combinations=5/42; files_per_seed=40; seeds=10; window_rows_per_seed=4563; complete=False; verification=PASS`.
- `.venv311/Scripts/python.exe -m unittest discover -s audit/tests -v` → 8 tests, OK.
- `.venv311/Scripts/python.exe -m py_compile src/models.py src/mlp_experiment.py src/io_utils.py src/splitting.py exp_env/out/run_confirmatory.py exp_env/out/summarize_confirmatory.py` → exit code 0.
- `rg`/Python notebook source scan for absolute drive paths found none in executable Python or notebook code cells; stale absolute paths remain in previously captured notebook output cells and old source run-config, which is preserved. A relative run-config copy is available.
- One initial PowerShell source scan emitted a Windows cp1252 `UnicodeEncodeError`; rerunning with `PYTHONIOENCODING=utf-8` completed. It was a report-output encoding issue, not project code failure.

## Next

1. Continue the active confirmatory runner; it writes combo outputs and `progress.json` after each full combination.
   The separate LODO command is `.venv311/Scripts/python.exe exp_env/out/run_confirmatory.py --protocols lodo --output-root exp_env/out/confirm_20261126/results_lodo`.
2. Run the output verifier without `--allow-incomplete` and recheck original baseline hashes after completion.
3. Run `summarize_confirmatory.py all` and inspect all summary, class recall/support, confusion, paired-delta/NI outputs.
4. Historical fixed-four metrics have been recomputed; confirm the saved CSV outputs and source hash before using them in comparisons.
5. Finish `audit/REPORT_FIX.md` with actual LOLO/LODO values and final NI decisions; if the run cannot finish in this execution, leave this log updated with exact completed keys and resume command.

## Resume

From repo root, after confirming the existing runner process has stopped:

```powershell
.venv311\Scripts\python.exe exp_env\out\run_confirmatory.py
```

The runner verifies the locked protocol/input hashes and skips combinations recorded as complete in `progress.json`.
