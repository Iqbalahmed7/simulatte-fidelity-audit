# Simulatte — Fidelity Benchmark Audit Bundle

This is the reproducibility bundle behind Simulatte's public fidelity benchmark ("The Receipt"). It lets anyone
recompute **every** number on the benchmark page from raw, sealed data. We publish the outcomes, the predictions,
and the scoring code — everything needed to check us. (The persona-generation prompts are our method and are not
included; they are not needed to verify the metrics.)

## What's here
```
predictions/
  backtest_predictions_dunnhumby.csv   # grocery churn — one row per customer
  backtest_predictions_telco.csv       # telecom churn
  backtest_predictions_kkbox.csv       # subscription churn
  backtest_dist_dunnhumby.json         # purchase-quantity distributions per segment (Tier B)
seals/
  tierA_{dunn,telco,kkbox}_seal.json   # sha256 of the sealed outcomes (Tier A)
  tierB_dunn_seal.json                 # sha256 of the sealed outcomes (Tier B)
dist_metrics.py                        # computes AUC, Brier, ECE, reliability, driver-fidelity from the CSVs
```

## Results

Computed by `dist_metrics.py` from the files in this repo. Anyone can reproduce these exactly.

| Dataset | n | Base rate | Persona AUC | Trained classifier AUC | Persona Brier | Naive-baseline Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dunnhumby (grocery churn) | 300 | 18.0% | **0.698** | 0.739 | 0.143 | 0.148 | 0.077 |
| Telco (telecom churn) | 300 | 26.7% | **0.747** | 0.845 | 0.190 | 0.196 | 0.144 |
| KKBox (subscription churn) | 500 | 6.8% | **0.591** | 0.837 | 0.281 | 0.063 | 0.415 |

AUC 0.50 is a coin flip. Lower Brier and lower ECE are better.

### How to read this

**The persona ranks meaningfully better than chance on all three, and does not beat a
purpose-built model on any of them.** That is the honest summary, and it is the same
conclusion whichever way you cut the data. A logistic classifier trained directly on the
same features outperforms the persona everywhere — decisively so on KKBox.

**These are natural base rates with no balancing and no threshold tuning.** Stratified or
balanced samples of the same data produce materially higher AUCs. We publish the harder
number because it is the one that reflects how the method would actually be used.

**KKBox is the weak case and we are leaving it in.** At a 6.8% base rate the raw
predictions are badly over-confident: Brier 0.281 against a naive baseline of 0.063, ECE
0.415. On rare events the persona substantially over-predicts churn. A standard
recalibration step fixes the probability scale — though not the ranking, since AUC is
rank-based and recalibration is monotonic. If you need calibrated probabilities on a rare
event, this method needs that step. If you need a ranking, it does not.

**What the persona adds is not ranking accuracy.** A classifier gives a better score and no
explanation. The persona gives a slightly worse score, a stated reason per customer, and a
suggested intervention. That is the trade, and whether it is worth making depends entirely
on what you intend to do with the output.

## The protocol (why this is honest)
- **Blind out-of-time replay.** Each persona was built ONLY from a customer's pre-cutoff behaviour; their real
  future outcome was withheld.
- **Sealed before prediction.** Before any persona was built, we hashed `{customer_id: real_outcome}` (sorted) with
  SHA-256 and wrote it to the `seals/` file. The persona pipeline never saw the outcome. You can confirm the
  predictions file matches the seal (see below).
- **Saved per-row.** Every prediction is here, at natural base rates (no balancing) — so calibration is honest.
- **Shipped as-is.** No threshold was tuned. Weak results are printed weak.

## Prediction CSV columns
`customer_id` (the public dataset's own id) · `pred_leave_prob` (our model's P(churn), 0–1) ·
`actual` (0/1, the sealed outcome) · `naive_baseline_prob` (pooled base rate — the "predict the average" baseline) ·
`classifier_prob` (a trained logistic model, for reference) · `inferred_brand_loyalty`, `inferred_price_sensitivity`
(persona-inferred dispositions, 0–1, for driver-direction checks).

## Reproduce the Tier A metrics
```bash
python dist_metrics.py predictions/backtest_predictions_dunnhumby.csv dunnhumby
python dist_metrics.py predictions/backtest_predictions_telco.csv    telco
python dist_metrics.py predictions/backtest_predictions_kkbox.csv    kkbox
```
Prints AUC, Brier (vs naive baseline and vs the trained classifier), ECE, reliability curve, prediction-distribution
spread, and driver sign/magnitude fidelity. (Needs `numpy`, `scikit-learn`.)

## Verify the seal
Each seal is `sha256` over `json.dumps({customer_id: actual}, sort_keys=True)` for that run's scored customers.
Rebuild it from the CSV's `customer_id` + `actual` columns and confirm the digest matches `seals/…seal.json`.

## Source datasets (all public)
- **Dunnhumby "The Complete Journey"** (grocery transactions).
- **IBM Telco Customer Churn** (telecom).
- **KKBox / WSDM Churn Prediction** (music subscription).

## Honest limitations (also on the page)
- Churn is **binary** → no continuous real distribution, so no KS/Wasserstein on Tier A (those are Tier B only).
- On **rare-event** churn (KKBox, ~7%) the raw predictions are over-confident and lose to the naive baseline; a
  standard recalibration step then beats it. We report raw AND recalibrated.
- We do **not** out-rank a purpose-built ML churn model. The persona's edge is the *why* + the intervention.
- Scale is moderate (300–500 per dataset). Vision/shelf-choice fidelity is not yet run — no claim is made.

*Method: blind out-of-time replay, outcomes sealed pre-prediction. Simulatte, 2026.*
