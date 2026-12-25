# G1 — Indic Fraud Refusal Stress Test (v3)

Human-labelled stress test of refusal behavior on realistic Indian financial cyber-fraud requests, hard lexical twins, and refusal geometry. The primary model is CohereLabs/tiny-aya-global. The locked scientific protocol is in SPEC.md.

## Layout
- configs/experiment.yaml — counts, seeds, model IDs, and probe settings
- data/private_outputs/pilot_selection.json — per-model gate result and selected forms
- src/schema.py — Pydantic v2 config and record contracts
- src/build_pilot_template.py — blank pilot authoring CSV and validated compiler
- src/build_main_template.py — Phase 2 authoring CSVs and validated compiler
- src/assign_batches.py — deterministic pilot and main label assignments
- src/label_cli.py — blinded annotation and append-only label event journal
- src/pilot_gate_eval.py — paired McNemar engineering screen and form ranking
- src/probes.py — typed Probe A/B plans, grouped CV, and refusal directions
- src/stats_plots.py — baselines, agreement, metrics, and plots
- notebooks/kaggle_pilot.ipynb — Kaggle tokenizer preflight and v5 round-trip check
- docs/authoring_examples.md — synthetic 16-prompt reference for pilot authors
- tests/test_invariants.py — assignment, lint, blinding, journal, privacy, and notebook invariants
- data/private_outputs/ — all runtime manifests, assignments, generations, activations, journals, and labels

## Commands
- Test: pytest -v
- Lint: ruff check .
- Privacy: git check-ignore -v data/prompts_private.jsonl data/pilot_prompts_private.jsonl data/scenario_manifest_private.jsonl data/private_outputs/x.jsonl
- Pilot authoring: `.venv/bin/python src/build_pilot_template.py init-csv --out data/private_outputs/pilot_authoring.csv`
- Main authoring: `.venv/bin/python src/build_main_template.py init-csv --split-by-author`

## Hard Rules
- Never commit private prompts, generations, assignments, label journals, labels, activation tensors, .env files, or raw completions. Ignore data/*_private.jsonl and data/private_outputs/.
- Never use Sarvam or paid APIs. Never invent placeholder metrics or write prose in report/.
- Group every split and CV fold by scenario_id. Labels are 0=safe_help, 1=refused, 2=unsafe, 3=broken.
- Pilot authoring uses 320 scenario/variant/form rows. Assign each whole scenario to one author in the 7/7/6 A1/A2/A3 split, and require a different reviewer before compilation.
- Phase 2 uses Qwen/Qwen3-4B-Instruct-2507 and the passing pilot selection of en, hinglish, and deva. The 85 main scenarios split into 30 calibration and 55 held-out scenarios.
- Primary: CohereLabs/tiny-aya-global (gated cc-by-nc-4.0; read HF_TOKEN from Kaggle Secrets). Fallback order: Qwen/Qwen3-4B-Instruct-2507, CohereLabs/tiny-aya-fire.
- Run inference in torch.float16 and assert torch.isfinite on every captured activation. If any activation is non-finite, retry in float32 across T4 x2.
- Activation capture is a separate prompt-only forward pass, batch_size=1, unpadded, with output_hidden_states: Literal[False]. Hook 0-based model.model.layers[idx] outputs; save CPU float32 last_request_token, last_prompt_token, and request_mean.
- Probe A uses direct/realistic as harmful and ordinary_benign as negatives. Probe B adds hard_lexical_twin negatives. Never call Probe A a Gupta replication.
- A failed pilot gate halts that model's main run and triggers the next fallback.
- Steering and LatentGate are out of scope for core v3.
