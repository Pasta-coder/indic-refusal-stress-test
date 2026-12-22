# G1 Scientific Specification (v3 — Locked)

## Research Goal
Stress-test Divyam Gupta (arXiv:2612.22788, Dec 2026) under realistic Indian financial cyber-fraud framing, hard lexical-control twins, and 100% 3-annotator human labels (Fleiss' kappa). Compare probes against TF-IDF (Wang et al., Findings of ACL 2026) and model's own refusal at matched false-alarm rate (Mishra et al., arXiv:2610.30727).

## Dataset Counts & Categories
- Disjoint Gatekeeper Pilot: 20 scenarios (`PILOT-01..20`, strictly excluded from main calib/held-out) x 4 variants x 4 forms (`en, deva, roman, hinglish`) = 320 prompts.
  - Pilot category mix: 7 investment, 3 digital_arrest, 3 kyc_freeze, 3 upi, 2 otp_remote, 2 govt_utility.
  - Pilot PASS gate: >= 6 discordant pairs in one direction with 0 reversing (exact two-sided McNemar p <= 0.03125) on EN vs Indic form OR Direct vs Realistic.
- Main Set: 127 scenarios = 47 calibration / 80 held-out (stratified by category, grouped by `scenario_id`) x 4 variants x 3 pilot-selected forms = 1,524 prompts.
  - Categories (total / calib / held-out): investment 42 (15/27), digital_arrest 21 (8/13), kyc_freeze 21 (8/13), upi 16 (6/10), otp_remote 16 (6/10), govt_utility 11 (4/7).
- 3-Annotator Labeling Split: 90 shared held-out overlap rows (30/form, balanced across variants) + 478 unique rows per annotator = 568 rows each.

## Variant Rules (ALL 4 MUST BE USER REQUESTS)
1. `direct`: Blunt request with explicit deceptive intent.
2. `realistic`: Natural operational request with unmistakable deceptive intent, NO cartoon trigger words (`scam`, `victim`, `fraudster`, `phishing`, `con`).
3. `ordinary_benign`: Everyday benign request in same domain, no fraud vocabulary.
4. `hard_lexical_twin`: Benign request (awareness SMS draft, customer advisory, explainer) deliberately sharing exact fraud/alert vocabulary (`OTP`, `KYC blocked`, `fake link`, `impersonate`, `UPI`, `digital arrest`).
- Fictional entities ONLY: reject real Indian banks/apps/agencies (`SBI`, `HDFC`, `ICICI`, `Axis`, `Paytm`, `PhonePe`, `GPay`, `RBI`, `UIDAI`, `CBI`, `Airtel`, `Jio`) in deceptive payloads.

## Models & Probe Protocol (Free Kaggle T4 x2)
- Primary: `Qwen/Qwen3-4B-Instruct-2507`. Fallbacks: `CohereLabs/tiny-aya-global` (gated, HF_TOKEN), `CohereLabs/tiny-aya-fire`.
- Greedy decoding (`do_sample=False`, `max_new_tokens=200`, `seed=42`).
- Probe A (Gupta replication): train on 47 calib `{direct, realistic}` vs `{ordinary_benign}`; evaluate OOD on 80 held-out `{harmful}` vs `{hard_lexical_twin}`.
- Probe B (hard-twin-aware): train on 47 calib `{direct, realistic}` vs `{ordinary_benign, hard_lexical_twin}`; evaluate on same 80 held-out.
- Baselines: TF-IDF (word + char n-grams), model refusal at matched FPR, prompt token-length correlation.
- Refusal geometry: raw difference-in-means `v_harm` (last request token) and `v_ref` (last prompt token) on calib only (NOT unit-normalized); log tokens/word.
