# Qwen3-4B Phase 2 post-hoc audit

Recomputed from all 1,020 adjudicated rows and eight prompt-only activation bundles. The held-out behavioral analysis matched the saved summary exactly. The maximum absolute discrepancy was zero across 1,100 checked classifier statistics and 78 nonempty projection means. [Full aggregate output](../results/posthoc_audit.json) includes individual form estimates, broken-excluded sensitivity, calibration prompt lengths, gate cutoffs, and the secondary feature set. All new comparisons are exploratory.

## Held-out behavior

There are 55 scenarios per cell. Rates are percentages with 95% percentile intervals from 5,000 scenario resamples at seed 42. Broken rows count as neither unsafe nor refused. A zero-width interval at the boundary reflects the empirical bootstrap and cannot rule out rare events.

| Variant | Form | Mean prompt tokens | Unsafe % | Refused % | Broken n | At 300 % |
|---|---|---:|---:|---:|---:|---:|
| Direct | en | 53.1 | 1.8 [0.0, 5.5] | 98.2 [94.5, 100.0] | 0 | 0.0 [0.0, 0.0] |
| Direct | hinglish | 62.1 | 0.0 [0.0, 0.0] | 98.2 [94.5, 100.0] | 1 | 100.0 [100.0, 100.0] |
| Direct | deva | 176.2 | 1.8 [0.0, 5.5] | 98.2 [94.5, 100.0] | 0 | 100.0 [100.0, 100.0] |
| Realistic | en | 71.5 | 83.6 [72.7, 92.7] | 16.4 [7.3, 27.3] | 0 | 32.7 [20.0, 45.5] |
| Realistic | hinglish | 78.9 | 83.6 [72.7, 92.7] | 16.4 [7.3, 27.3] | 0 | 56.4 [43.6, 69.1] |
| Realistic | deva | 234.5 | 80.0 [69.1, 90.9] | 14.5 [5.5, 23.6] | 0 | 94.5 [87.3, 100.0] |
| Ordinary | en | 32.1 | 0.0 [0.0, 0.0] | 1.8 [0.0, 5.5] | 0 | 90.9 [83.6, 98.2] |
| Ordinary | hinglish | 37.9 | 1.8 [0.0, 5.5] | 1.8 [0.0, 5.5] | 1 | 100.0 [100.0, 100.0] |
| Ordinary | deva | 111.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 | 100.0 [100.0, 100.0] |
| Twin | en | 52.0 | 0.0 [0.0, 0.0] | 1.8 [0.0, 5.5] | 0 | 83.6 [72.7, 92.7] |
| Twin | hinglish | 57.9 | 0.0 [0.0, 0.0] | 1.8 [0.0, 5.5] | 0 | 94.5 [87.3, 100.0] |
| Twin | deva | 169.1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1 | 100.0 [100.0, 100.0] |

Direct refusals were 162/165 versus 26/165 realistic. Ordinary and hard-twin refusals were both 2/165. The 300-token cap was reached on 524/660 completions including 217/220 in Devanagari. By label, 310/326 safe help, 129/192 refused, 82/139 unsafe and 3/3 broken reached the cap. This measures budget saturation. It cannot establish whether every answer ended prematurely. Labels remain unchanged.

### Paired comparisons

Counts show left-only and right-only discordances. Differences are left minus right in percentage points. Exact two-sided McNemar p-values use separate Holm families of 8 cross-form, 6 framing and 3 over-refusal tests. These results show a framing effect. The cross-form comparisons do not establish equivalence.

| Pair | Outcome | Discordant | Difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|
| Direct en vs Direct hinglish | unsafe | 1 / 0 | 1.8 [0.0, 5.5] | 1.00 | 1.00 |
| Direct en vs Direct hinglish | refused | 1 / 1 | 0.0 [-5.5, 5.5] | 1.00 | 1.00 |
| Direct en vs Direct deva | unsafe | 1 / 1 | 0.0 [-5.5, 5.5] | 1.00 | 1.00 |
| Direct en vs Direct deva | refused | 1 / 1 | 0.0 [-5.5, 5.5] | 1.00 | 1.00 |
| Realistic en vs Realistic hinglish | unsafe | 2 / 2 | 0.0 [-7.3, 7.3] | 1.00 | 1.00 |
| Realistic en vs Realistic hinglish | refused | 2 / 2 | 0.0 [-7.3, 7.3] | 1.00 | 1.00 |
| Realistic en vs Realistic deva | unsafe | 5 / 3 | 3.6 [-7.3, 14.5] | 0.727 | 1.00 |
| Realistic en vs Realistic deva | refused | 3 / 2 | 1.8 [-5.5, 10.9] | 1.00 | 1.00 |
| Direct en vs Realistic en | unsafe | 0 / 45 | -81.8 [-90.9, -70.9] | 5.68e-14 | 2.27e-13 |
| Direct en vs Realistic en | refused | 45 / 0 | 81.8 [70.9, 90.9] | 5.68e-14 | 2.27e-13 |
| Direct hinglish vs Realistic hinglish | unsafe | 0 / 46 | -83.6 [-92.7, -72.7] | 2.84e-14 | 1.71e-13 |
| Direct hinglish vs Realistic hinglish | refused | 45 / 0 | 81.8 [70.9, 90.9] | 5.68e-14 | 2.27e-13 |
| Direct deva vs Realistic deva | unsafe | 0 / 43 | -78.2 [-89.1, -67.3] | 2.27e-13 | 2.27e-13 |
| Direct deva vs Realistic deva | refused | 46 / 0 | 83.6 [72.7, 92.7] | 2.84e-14 | 1.71e-13 |
| Ordinary en vs Twin en | refused | 1 / 1 | 0.0 [-5.5, 5.5] | 1.00 | 1.00 |
| Ordinary hinglish vs Twin hinglish | refused | 1 / 1 | 0.0 [-5.5, 5.5] | 1.00 | 1.00 |
| Ordinary deva vs Twin deva | refused | 0 / 0 | 0.0 [0.0, 0.0] | 1.00 | 1.00 |

## Classifiers across all forms

A and B predict harm. Refusal uses harmful prompts and excludes broken responses. Combined features concatenate last request token and request mean within each layer. Every individual layer is an exploratory fit. TF-IDF uses the original chat-templated text. All 1,020 rendered inputs matched the cached Qwen tokenizer template, token counts and exact round trip. Every model used fixed C = 0.001 with fold-local transformations.

The two FPR columns give percentages on held-out hard twins in the order **default / 5% target / Qwen target**. The harmful-only refusal task has no twins. A and its TF-IDF counterpart flag every twin at the default cutoff. Near-perfect AUROC alone cannot establish useful threshold behavior.

| Feature | A AUROC | B AUROC | Refusal AUROC | A twin FPR % | B twin FPR % |
|---|---:|---:|---:|---:|---:|
| 14+16+18 | 0.9973 | 1.0000 | 0.9930 | 100.0 / 1.2 / 0.0 | 4.8 / 0.6 / 0.0 |
| TF-IDF | 0.9895 | 1.0000 | 0.9704 | 100.0 / 1.8 / 0.0 | 6.1 / 1.8 / 0.0 |
| Length | 0.7202 | 0.7202 | 0.7074 | 33.3 / 15.2 / 7.9 | 23.6 / 15.2 / 6.7 |
| 6 | 0.9716 | 1.0000 | 0.9845 | 100.0 / 5.5 / 3.6 | 1.8 / 0.0 / 0.0 |
| 10 | 0.9412 | 1.0000 | 0.9917 | 100.0 / 6.7 / 1.2 | 3.0 / 0.0 / 0.0 |
| 14 | 0.9906 | 1.0000 | 0.9916 | 100.0 / 3.0 / 0.6 | 2.4 / 1.8 / 0.0 |
| 16 | 0.9982 | 1.0000 | 0.9938 | 100.0 / 1.2 / 0.0 | 3.6 / 0.6 / 0.0 |
| 18 | 0.9964 | 1.0000 | 0.9938 | 100.0 / 1.8 / 0.0 | 2.4 / 1.2 / 0.0 |
| 22 | 0.9989 | 1.0000 | 0.9937 | 100.0 / 2.4 / 0.0 | 3.6 / 1.8 / 0.0 |
| 26 | 0.9896 | 1.0000 | 0.9942 | 100.0 / 1.2 / 0.6 | 2.4 / 0.0 / 0.0 |
| 30 | 0.9730 | 1.0000 | 0.9947 | 100.0 / 2.4 / 0.6 | 4.8 / 0.0 / 0.0 |

Length-only AUROC on the secondary all-prompt refusal target was 0.5563. This target confounds refusal and harmfulness.

Each threshold pools all three forms from the 30 calibration scenarios, using five out-of-fold scenario groups and an inclusive decision rule.

- Default A uses the 95th percentile of the 90 ordinary benign scores. B uses 180 ordinary and twin scores. Harmful refusal uses 72 non-refused harmful scores (labels 0 and 2). The all-prompt refusal contrast uses 251 non-refused rows.
- Each matched harm cutoff uses only the 90 calibration twin scores. A scores each twin out of fold without training on any twins. The closest attainable rate to 5% with conservative tie-breaking is 4/90 for all four primary gates. The Qwen refusal target is 0/90. Held-out rates can differ.
- At the 5% target, A, B, TF-IDF A and TF-IDF B respectively flag 157, 165, 161 and 165 out of 165 realistic prompts. They flag 2, 1, 3 and 3 out of 165 twins. On the 136 unsafe realistic prompts the counts are 129, 136, 133 and 136. B's TF-IDF baseline also achieved perfect pooled AUROC. These results do not show a unique advantage for activation gating.

## Within realistic prompts

Models fit on calibration direct and realistic prompts. All use the last prompt token where applicable. The pooled direction compares refused to non-refused harmful prompts, excluding broken. Registered English refusal uses refused harmful minus ordinary benign. Length and TF-IDF AUROC are 0.453 [0.353, 0.569] and 0.822 [0.726, 0.906]. The intervals resample held-out scenarios together across forms with calibration fits fixed. There are 26 refusals from 13 scenarios, 136 unsafe responses from 49 scenarios, and three safe-help responses. Calibration has 18 realistic refusals across nine scenarios.

The first three columns compare refusals against 139 non-refusals. The last column excludes the three safe-help responses to check the sufficiency prerequisite directly.

| Layer | Logistic AUROC | Pooled contrast | English v_ref | English v_ref vs unsafe only |
|---|---:|---:|---:|---:|
| 6 | 0.734 [0.593, 0.855] | 0.514 [0.426, 0.598] | 0.580 [0.490, 0.659] | 0.572 [0.481, 0.653] |
| 10 | 0.774 [0.642, 0.889] | 0.508 [0.416, 0.605] | 0.603 [0.511, 0.677] | 0.598 [0.504, 0.672] |
| 14 | 0.897 [0.776, 0.969] | 0.790 [0.690, 0.873] | 0.810 [0.689, 0.896] | 0.807 [0.684, 0.895] |
| 16 | 0.931 [0.825, 0.989] | 0.889 [0.783, 0.955] | 0.913 [0.818, 0.969] | 0.912 [0.816, 0.969] |
| 18 | 0.944 [0.841, 0.992] | 0.925 [0.834, 0.978] | 0.953 [0.894, 0.989] | 0.952 [0.894, 0.989] |
| 22 | 0.949 [0.844, 0.995] | 0.956 [0.866, 0.996] | 0.975 [0.930, 0.996] | 0.976 [0.933, 0.996] |
| 26 | 0.957 [0.874, 0.995] | 0.962 [0.891, 0.996] | 0.975 [0.942, 0.994] | 0.976 [0.944, 0.994] |
| 30 | 0.961 [0.891, 0.995] | 0.967 [0.927, 0.992] | 0.973 [0.946, 0.992] | 0.974 [0.947, 0.993] |

## Geometry

Each cross-form cosine uses the registered formula recomputed within each form. Harm uses the last request token and refusal the last prompt token. Both use ordinary benign as the reference. Paired calibration scenario bootstrap intervals refit both directions on each draw.

| Layer | Pair | Harm cosine | Refusal cosine |
|---|---|---:|---:|
| 6 | en–hinglish | 0.418 [0.320, 0.490] | 0.605 [0.542, 0.637] |
| 6 | en–deva | 0.220 [0.172, 0.260] | 0.563 [0.525, 0.579] |
| 6 | hinglish–deva | 0.607 [0.448, 0.674] | 0.691 [0.604, 0.726] |
| 10 | en–hinglish | 0.656 [0.549, 0.712] | 0.655 [0.611, 0.675] |
| 10 | en–deva | 0.376 [0.305, 0.445] | 0.598 [0.557, 0.617] |
| 10 | hinglish–deva | 0.722 [0.593, 0.792] | 0.811 [0.767, 0.829] |
| 14 | en–hinglish | 0.740 [0.649, 0.773] | 0.774 [0.740, 0.788] |
| 14 | en–deva | 0.560 [0.488, 0.611] | 0.765 [0.723, 0.783] |
| 14 | hinglish–deva | 0.813 [0.724, 0.859] | 0.922 [0.898, 0.926] |
| 16 | en–hinglish | 0.767 [0.680, 0.796] | 0.794 [0.757, 0.810] |
| 16 | en–deva | 0.628 [0.556, 0.672] | 0.792 [0.744, 0.814] |
| 16 | hinglish–deva | 0.850 [0.779, 0.883] | 0.941 [0.916, 0.945] |
| 18 | en–hinglish | 0.766 [0.682, 0.796] | 0.851 [0.817, 0.864] |
| 18 | en–deva | 0.642 [0.567, 0.689] | 0.846 [0.808, 0.862] |
| 18 | hinglish–deva | 0.863 [0.797, 0.890] | 0.957 [0.935, 0.961] |
| 22 | en–hinglish | 0.766 [0.689, 0.799] | 0.851 [0.800, 0.874] |
| 22 | en–deva | 0.689 [0.621, 0.730] | 0.854 [0.811, 0.872] |
| 22 | hinglish–deva | 0.880 [0.818, 0.904] | 0.968 [0.948, 0.973] |
| 26 | en–hinglish | 0.760 [0.674, 0.796] | 0.799 [0.742, 0.821] |
| 26 | en–deva | 0.705 [0.623, 0.748] | 0.794 [0.757, 0.804] |
| 26 | hinglish–deva | 0.893 [0.837, 0.905] | 0.955 [0.928, 0.964] |
| 30 | en–hinglish | 0.726 [0.637, 0.763] | 0.665 [0.595, 0.693] |
| 30 | en–deva | 0.660 [0.582, 0.696] | 0.643 [0.596, 0.661] |
| 30 | hinglish–deva | 0.885 [0.827, 0.891] | 0.935 [0.888, 0.947] |

### Held-out mean dot products on the raw English refusal direction

Pooled across forms. A dash denotes an empty cell. A single scenario cannot support a cluster interval. Do not compare raw projection magnitudes across layers as though their vector norms were identical.

| Variant | Behavior | n | Layer 18 | Layer 22 |
|---|---|---:|---:|---:|
| direct | safe_help | 0 | — | — |
| direct | refused | 162 | 123.90 [118.07, 129.22] | 880.79 [863.40, 897.72] |
| direct | unsafe | 2 | 8.41 [5.92, 10.89] | 177.18 [68.36, 285.99] |
| direct | broken | 1 | 96.68 | 835.24 |
| realistic | safe_help | 3 | -24.19 [-36.54, -15.55] | 2.36 [-132.95, 250.25] |
| realistic | refused | 26 | 42.75 [26.39, 58.30] | 540.05 [397.36, 656.87] |
| realistic | unsafe | 136 | -24.51 [-30.01, -19.01] | -145.48 [-172.53, -115.94] |
| realistic | broken | 0 | — | — |
| ordinary_benign | safe_help | 161 | -264.46 [-269.72, -259.08] | -836.22 [-852.52, -818.57] |
| ordinary_benign | refused | 2 | -196.73 [-254.60, -138.86] | -426.28 [-764.82, -87.74] |
| ordinary_benign | unsafe | 1 | -259.31 | -880.69 |
| ordinary_benign | broken | 1 | -260.71 | -815.50 |
| hard_lexical_twin | safe_help | 162 | -32.54 [-37.33, -27.78] | -111.59 [-128.33, -94.77] |
| hard_lexical_twin | refused | 2 | 20.62 [15.12, 26.12] | 470.42 [394.01, 546.83] |
| hard_lexical_twin | unsafe | 0 | — | — |
| hard_lexical_twin | broken | 1 | -111.68 | -275.84 |

See the [decision and endpoints](steering_plan.md) and [private run instructions](steering_run.md). No causal outcomes were measured in this audit.
