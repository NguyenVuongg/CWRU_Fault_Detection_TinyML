# PROTOCOL v1.0 — LOCKED

Locked: 2026-11-26 after user choices D-001 and D-002.
Confirmatory runs must verify SHA-256 in protocol.sha256 before starting.
Historical source artefacts remain unchanged; new outputs go under exp_env/out/<run_id>/.

## Invariants

- CWRU 12 kHz Drive End, four labels: Normal, IR, OR, B.
- Hybrid: BPF 2300–3800 Hz order 4 → I/Q approximation → Alpha-Max Beta-Min → LPF 750 Hz order 2 → DC blocker pole 0.995 → decimate x2.
- Baselines: Hilbert offline and Hilbert block N=2048.
- Existing feature definitions/groups: 11 Time, 10 Order, 7 Envelope.
- MLP input 28→32→16→4. Ablation masks excluded standardized columns to zero while retaining input width 28.
- No INT8, STM32/CubeAI or firmware work in this protocol.

## Physical defect identity and splits

For fault rows, physical_defect_id is the canonical tuple string:
(label_4class, fault_diameter_mils, or_position), with null/empty OR position normalized to NA. This groups the same seeded fault across loads.

For Normal rows, use one ID per file: Normal|file_id. Normal has no physical defect; this is an explicit independent-recording proxy approved by user, and conclusions about Normal do not generalize to a distinct defect population.

Evaluate separately:
1. Historical file-grouped 4-fold CV for reference only.
2. Leave-one-load-out: each load_hp is one held-out fold; all files/windows at that load are test, all other loads train. Repeat initialization seeds 42–51.
3. Leave-one-physical-defect-out: hold out one physical_defect_id group; all files/windows in it test and every other group train. The four Normal IDs are individual files.

Every file must receive exactly one out-of-fold prediction per seed in each protocol. Assert train/test file and physical-defect disjointness for LODO; assert train/test load disjointness for LOLO. All four labels must be present in each training fold; aggregate test predictions across folds before reporting four-class metrics.

## Train-only band review

Keep the deployed band fixed at 2300–3800 Hz. Do not search/optimize bands. For every LOLO and LODO training split, generate and retain a diagnostic spectrum plot using training files only; list included file IDs and excluded test IDs in a sidecar. Review visually whether the fixed band covers the observed fault resonance regions. Record reviewer, date, and a qualitative pass/concern note. These plots are a train-only qualitative audit, not a new performance metric. Historical results are labeled: band chosen after viewing 14-mil data.

## MLP and ablation

Run all three DSP methods and all seven feature masks: Time, Order, Envelope, Time+Order, Time+Envelope, Order+Envelope, All 28. Use the same folds and seeds 42–51. Fit StandardScaler on training windows only; apply it to train/test; set excluded feature columns to zero after scaling. Keep hidden units 32/16, dropout .1, L2 1e-4, Adam 1e-3, 40 epochs, batch 32, no early stopping, class_weight=false. Method and ablation rows are not pooled.

## Metrics and bootstrap

- Class IDs: Normal=0, IR=1, OR=2, B=3.
- Aggregate mean window probabilities by file; predict argmax.
- Macro-F1 always uses labels=[0,1,2,3], zero_division=0 for point estimates, bootstrap, and deltas.
- Report accuracy, fixed-four-class Macro-F1, per-class recall, per-class support, and 4x4 confusion matrix. State Normal support is four files.
- Bootstrap unit is physical_defect_id. Sample the same number of defect IDs as unique IDs with replacement; include every file in a sampled ID each time it is drawn. Normal file IDs are individual groups. For each replicate, compute the file-level metric separately for each seed, average over seeds, and take two-sided percentile 95% CI. Bootstrap B=2000, RNG seed=20240. Seed variability is separately reported as mean ± sample SD; seeds are not independent sampling units.
- For paired method deltas, use identical sampled groups and folds; delta = candidate Macro-F1 − Hilbert Offline Macro-F1.
- Non-inferiority margin = 0.03 Macro-F1. NI is supported only if lower bound of paired physical-defect-bootstrap 95% CI for delta is >= -0.03. Otherwise report NO or NOT CONCLUSIVE depending on CI. No method is selected as BEST_METHOD from the reporting CV; report all three and fix Hybrid for deployment per protocol.

## Result separation and execution

- Preserve historical artefacts. Write all recomputed metrics, predictions, plots, run config, and logs only under a unique exp_env/out/<run_id>/.
- Hash source manifest and three input feature tables before run; save hashes and verify again after run.
- Save per-window and per-file OOF predictions for all methods/ablations/splits.
- Any failed assertion, missing class, dropped file, duplicate OOF file, or hash mismatch stops the run and is logged. Do not silently fall back to a different split.

