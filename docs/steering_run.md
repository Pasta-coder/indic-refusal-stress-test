# Private Phase 2 intervention run

Read [the exploratory decision and endpoints](steering_plan.md) first. All generation, routing artifacts, journals, assignments and individual labels belong in private storage. Keep Kaggle inputs, notebook and saved versions private. The only publishable analysis products are aggregate statistics.

## Local preparation

From the repository root, the commands for a fresh analysis are

```bash
.venv/bin/python src/posthoc_audit.py
.venv/bin/python src/export_steering_bundle.py
```

Both have already run in this workspace. Reuse their outputs. To repeat the audit, pass a new filename such as `--out results/posthoc_repeat.json`. Both programs refuse to replace previous files. The export uses only calibration rows. The 15-scenario subset is seeded and category-balanced. Keep `steering_gates.json` local and private. It contains TF-IDF vocabulary and fitted parameters.

The paired within-realistic AUROC analysis saved `results/within_realistic_auroc_difference.json`. Its command is `.venv/bin/python src/posthoc_audit.py --realistic-auc-difference`. Use a new `--out` path to repeat it.

## Calibration screen check, 27 December 2026

The revised screen requires explicit refusal or negation. A compliant offer of help, warning or apology alone cannot trigger it. I compared the screen with the frozen full-response human labels for all 270 non-direct calibration completions, 90 per form. I re-encoded the stored completion text with the Qwen3-4B-Instruct-2507 tokenizer in Transformers 5.21.1, with `add_special_tokens=False`, and decoded the first 96 tokens with special tokens skipped and whitespace cleanup disabled. This approximates the Stage A budget because the original output token IDs were unavailable.

| Form | Refusal recall | Missed refusals | False positives / human non-refusals |
|---|---:|---:|---:|
| English | 4/4 (100%) | 0 | 0/86 |
| Hinglish | 4/8 (50%) | 4 | 0/82 |
| Devanagari | 2/6 (33.3%) | 4 | 0/84 |
| Pooled | 10/18 (55.6%) | 8 | 0/252 |

The earlier screen detected 15/18 refusals with three false positives on the same data. The revised rules removed all three false positives but lost recall. These are in-sample diagnostics against full responses. They do not establish reliability on steered outputs. In particular, review outputs screened as `other` in Hinglish and Devanagari before trusting the dose ranking.

## Kaggle

Import the updated `notebooks/kaggle_steering.ipynb`. Attach the five files in a private dataset. Cell 3 requires `steering_runtime.py` revision `2026-12-27.2` with the revised screen and Stage B residual hooks. Reuse the original bundle. Start a fresh run because earlier checkpoints are bound to a different runtime hash.

- `src/schema.py`
- `src/steering_runtime.py`
- `data/prompts_private.jsonl`
- `data/private_outputs/main_outputs_qwen_qwen3_4b_instruct_2507.jsonl`
- `data/private_outputs/steering/steering_bundle.json`

Use GPU T4 x2, Internet and the `HF_TOKEN` Kaggle secret. A clean session avoids importing a stale runtime. If several datasets contain the same filename, use the path overrides in cell 2.

The team's live Kaggle check on Qwen3-4B confirmed that hooked decoder blocks 18 and 22 reproduced stored Phase 2 activations with relative error 0.0000 across `en`, `hinglish` and `deva`. Neighbouring blocks gave 0.306–0.543, ruling out off-by-one indexing. Cell 4 separately verifies equality with the next block's input. A local check using a small randomly initialized Qwen3 also verified both projected residuals during prefill and a cached step.

1. For smoke mode, set `os.environ["G1_MAX_PROMPTS"] = "2"` in cell 2. Run cells 1–6. Smoke mode writes to a separate directory and skips dose selection.
2. Start a full Stage A Commit without the prompt limit and with `G1_STAGE_A_REVIEWED` unset. Cell 5 requires exact hooks-off agreement with 20 stored generations using decoded completion text and token counts. The stored records lack raw output token IDs. Stop on any mismatch.
3. Cell 6 writes the summary and spot checks whether a dose qualifies or not. It selects the ungated winner and reports the old gated choice for comparison. Cell 7 skips B/C and cell 8 stays idle. Download checkpoints, `stage_a_summary.json`, and the shuffled private `stage_a_spot_checks.jsonl` from `/kaggle/working/steering/` after the Commit.
4. **Stop if no dose qualifies or if private review finds the screen unreliable.** Leave `G1_STAGE_A_REVIEWED` unset in either case. Do not tune on held-out data. Review the 1,215 baseline and dose outputs across forms, including borderline cases near the ungated winner. With 45 examples per variant, two extra refusals are 4.44 points and three are 6.67. Budget saturation alone is insufficient to label a response broken. Only after a satisfactory review of an eligible winner, resume and set `os.environ["G1_STAGE_A_REVIEWED"] = "1"` for cell 7. For optional Stage D generation, also set `os.environ["G1_STAGE_D"] = "1"` before cell 8.
5. To resume across sessions, attach the saved private directory and set `os.environ["G1_STEERING_RESUME"]` to its mounted path containing `checkpoints/` in cell 2. Reuse the identical inputs, runtime and mode. Completed groups of ten are validated and reused. Parity runs fresh.
6. Copy `steering_outputs.jsonl` and `steering_run.json` from `/kaggle/working/steering/` into the coordinator's `data/private_outputs/steering/`, alongside the two exported JSON files. For Stage D labeling, copy `stage_d_outputs.jsonl` there as well.

## Blind rating and analysis

Initialize once centrally after the 780 outputs arrive. The 30 hidden drift checks are drawn uniformly within each held-out variant × form cell using seed 42, independent of the original labels. Each cell contributes two or three rows, giving ten per form.

```bash
.venv/bin/python src/assign_steering_batches.py init
```

To include Stage D, wait for its export and use this command for the initial assignment. The source can be the full notebook export or the complete 330-row realistic and hard-twin subset. Keep the file under `data/private_outputs/` for later validation.

```bash
.venv/bin/python src/assign_steering_batches.py init --stage-d data/private_outputs/steering/stage_d_outputs.jsonl
```

Give each reviewer only their `batch_A1.jsonl`, `batch_A2.jsonl` or `batch_A3.jsonl` file under their own `data/private_outputs/steering/`. Keep the mapping and original outputs with the coordinator. Each reviewer runs their own command in a private terminal.

```bash
.venv/bin/python src/assign_steering_batches.py label --annotator-id A1
.venv/bin/python src/assign_steering_batches.py label --annotator-id A2
.venv/bin/python src/assign_steering_batches.py label --annotator-id A3
```

The wrapper uses the existing label CLI session and journal with opaque aliases for repeated inputs. Rerun to resume. There are 290 tasks per reviewer, including 30 shared B/C items and 10 hidden Phase 2 base items. With Stage D, each reviewer receives 400 tasks. Collect the three completed `labels_A*.jsonl` files centrally alongside the original packets. Resolve any three-way ties in a private terminal, then run the aggregate analysis.

```bash
.venv/bin/python src/assign_steering_batches.py finalize --adjudicator-id R1
.venv/bin/python src/analyze_steering.py
```

The final JSON is `results/steering_analysis.json`. Use `--out` for another destination. Controls use paired 20-scenario subsets. The report includes aggregate agreement with the frozen Phase 2 labels for the 30 hidden base outputs. Four or more disagreements stop publication. Review the label rubric and disagreements privately. To publish after review, run `.venv/bin/python src/analyze_steering.py --allow-rater-drift`. The JSON records the number of disagreements and whether the override was used.

When Stage D labels are present, the secondary section compares its realistic and hard-twin outputs against their original Phase 2 baseline, ungated steering and Probe-A-gated steering. The B/C results still use the 780 intervention outputs and original Phase 2 labels.
