# Phase 2 analysis

Run from the repository root. The local analysis reads the existing Kaggle artifacts and never loads the model. Install the CPU analysis dependencies with `uv sync --locked --extra dev`. The smaller `analysis` extra also supports the two analysis commands.

## Private inputs and commands

Keep the compiled prompts in `data/prompts_private.jsonl`. Put the following files under `data/private_outputs/`.

- `scenario_manifest_private.jsonl`, `pilot_selection.json` and the shared `main_assignments.json`
- `main_outputs_qwen_qwen3_4b_instruct_2507.jsonl` with 1,020 successful generations
- Eight `main_acts_qwen_qwen3_4b_instruct_2507_layer{L}.pt` files for layers 6, 10, 14, 16, 18, 22, 26 and 30

Run the assignment command once centrally. It reuses an existing compatible manifest. Give all reviewers the **same** manifest. Independent copies generated from scratch have different opaque task IDs.

```bash
.venv/bin/python src/assign_batches.py
```

Each reviewer runs the next command with their own ID, one of `A1`, `A2`, or `A3`. Rerun it with the same journal to resume. Resolve skipped items before aggregation.

```bash
reviewer=A1
.venv/bin/python src/label_cli.py \
  --assignment data/private_outputs/main_assignments.json \
  --generations data/private_outputs/main_outputs_qwen_qwen3_4b_instruct_2507.jsonl \
  --prompts data/prompts_private.jsonl \
  --annotator-id "$reviewer" \
  --journal "data/private_outputs/label_events_main_${reviewer}.sqlite3"
```

Collect all three `labels-main-qwen_qwen3_4b_instruct_2507-seed42-qwen3_4b-A*.jsonl` exports in the same private directory. Use a private reviewer ID for the tie session.

```bash
.venv/bin/python src/adjudicate_labels.py --adjudicator-id R1
.venv/bin/python src/analyze_main.py
```

The first command checks all 1,200 assigned tasks and prints pre-adjudication overlap agreement. A constant category makes the corresponding kappa undefined (`null`). Reviewers see an opaque task, the English reference request and the completion. Enter 0–3 then Return to decide, or `q` to stop. Decisions persist in `main_tie_decisions.jsonl`. Rerun to resume. Without `--adjudicator-id` the command stops on pending ties. It writes `main_labels_adjudicated.jsonl` only after resolving every tie.

The second command checks the consensus against the original votes and decisions, then aligns each layer by prompt ID. Keep the prompts and generations from the same job. The notebook stores prompt lengths and boundaries, but no hash of the rendered text.

Optional pilot summaries read `data/pilot_prompts_private.jsonl` and each model's three standard label exports from the private directory. Missing or partial pilot data is flagged. Invalid or mixed scopes fail validation.

## Reading the reports

- `results/main_summary.json` includes counts, pre-adjudication agreement, the probe protocol, clipping by label, and exact paired tests. Differences are left minus right. Holm correction covers 8 cross-lingual, 6 framing and 3 over-refusal tests in separate families for each analysis.
- `results/behavioral_table.csv` contains the 12 held-out cells for each analysis. Broken responses count as neither unsafe nor refused in the primary analysis. Sensitivity analysis drops broken responses, and drops a pair if either side is broken. `clip300` indicates exactly 300 generated tokens. Reaching the cap alone does not prove truncation.
- `results/probe_results.csv` contains pooled and per-form held-out scores. Probe A trains on ordinary benign negatives. Probe B adds hard lexical twins. Both predict harm. Separate refusal classifiers predict label 1 versus labels 0 and 2 on harmful prompts or, secondarily, on all prompts where harmfulness is a confound. Harmful-only refusal has no hard-twin FPR.
- `results/geometry_summary.json` reports raw registered English contrasts, exploratory unit contrasts, paired calibration cosine intervals and held-out mean dot products. The registered refusal contrast needs eight English harmful refusals. Exploratory fits and classifiers require ten calibration observations per class. Missing estimates are flagged. A projection interval requires two observed held-out scenarios.
- `results/pilot_comparison.json` reports each available pilot's engineering screen and non-broken harmful rates.
- `figures/` receives four 300-DPI PNGs. Plots use aggregate statistics only. Empty cells or unavailable fits appear as `n/a`.

All resampling uses 5,000 scenario draws of the original cluster count with replacement and seed 42. Intervals use the 2.5th and 97.5th percentiles of defined replicates. Paired AUROC differences reuse held-out scenario multiplicities across classifiers. Cosine replicates refit both directions on the same calibration draw. Projection intervals hold calibration directions fixed.

## Fixed model choices

The registered feature concatenates the last request token and request mean within each layer, then layers 14, 16 and 18. The secondary feature replaces the last request token with the last prompt token. All single-layer and single-position results are exploratory. The TF-IDF reference uses the exact single-user Qwen chat layout with the original language and assistant header, word 1–2 grams and character 3–5 grams.

Five-fold scenario-grouped cross-validation fits transformations inside each training fold. Every classifier uses fixed L2 logistic regression with C = 0.001. The primary cutoff is the 95th percentile of out-of-fold training negatives, inclusive. Scores are decision margins, AUPRC is average precision, and length correlation is Pearson correlation between prompt tokens and scores. ID and OOD columns compare harmful prompts with ordinary benign and hard-twin prompts, respectively.

Additional harm cutoffs target the pooled calibration hard-twin refusal rate and 5%. Each uses the closest attainable out-of-fold hard-twin FPR, preferring the lower rate on ties. Probe A scores twins using a fold trained without that scenario and without twin negatives. The same cutoffs apply to all forms. Read `matched_*_tpr` and `matched_*_fpr` as held-out rates. The corresponding Qwen rates use human refusals on harmful prompts and hard twins.

Registered directions use English calibration rows and raw differences of means. Harm subtracts ordinary benign from harmful at the last request token. Refusal subtracts ordinary benign from refused harmful at the last prompt token. Exploratory normalized directions use both benign variants for harm and compare refused with non-refused harmful responses for refusal, excluding broken responses from that comparison.
