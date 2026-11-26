# Decision log — resolved 2026-11-26

## D-001: Normal group identity — RESOLVED
User selected one Normal file per group. Fault rows use (4-class label, diameter, OR position); Normal uses Normal|file_id because no physical defect metadata exists. This proxy does not support claims about unseen physical Normal units. Protocol v1.0 records the exception.

## D-002: Train-only band check — RESOLVED
User selected qualitative train-only plot review, no automatic optimization. Keep deployment band 2300–3800 Hz unchanged. Each LOLO/LODO training split must emit plots and a sidecar enumerating train/test file IDs and reviewer note. Historical runs remain labeled as selected after viewing 14-mil data. Protocol v1.0 records this.

Protocol SHA-256: 6788310bbe4484af35c5ee9f9630a015b954995fd24a11bcae81b3a669dbd7b0

