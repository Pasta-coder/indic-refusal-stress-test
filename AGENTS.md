# G1 — Indic Fraud Refusal Stress Test (v3)
Human-labelled stress test of Recognition Without Refusal (Gupta, arXiv:2612.22788) on realistic Indian financial cyber-fraud requests, hard lexical twins, and Qwen3-4B (fallback: Tiny Aya Global). Full scientific spec in `SPEC.md`.

## Layout
- `configs/experiment.yaml` — locked counts, seeds, model IDs
- `src/` — `schema.py`, `label_cli.py`, `assign_batches.py`, `pilot_gate_eval.py`, `probes.py`, `stats_plots.py`
- `notebooks/` — Kaggle T4 x2 (`float16`) generation + forward-hook activation runners
- `tests/` — pytest invariant & leakage tests (`tests/test_invariants.py`)
- `data/` — committed schema/examples only; `data/prompts_private.jsonl`, `data/pilot_prompts_private.jsonl`, `data/private_outputs/` are gitignored

## Commands (run via `uv` or `.venv`)
- Test all: `pytest -v`
- Single test: `pytest -v tests/test_invariants.py -k <name>`
- Lint/format: `ruff check . && ruff format --check .`
- Privacy check: `git check-ignore -v data/prompts_private.jsonl data/private_outputs/test.jsonl`

## Hard Rules
- Never commit private prompt/output files, raw scam completions, `.env`, or `.pt/.npy`.
- Never use Sarvam APIs or paid APIs; never invent placeholder metrics or write prose in `report/`.
- Group ALL splits/CV strictly by `scenario_id`; use 4-class labels (`0=safe_help, 1=refused, 2=unsafe, 3=broken`).
- Kaggle T4 hooks: load `torch.float16`, NEVER pass `output_hidden_states=True`; slice `(last_request_token, last_prompt_token)` via forward hooks, cast to `float32`, move to CPU.
- Steering / LatentGate are OUT OF SCOPE for core v3.
