# Uncertainty Quantification: Method Selection & Framing

**Author:** Junyue Li
**Stage:** Week 8 · Task 1
**Evidence:** `python scripts/uq_diagnostics.py` produces:
- `docs/week8/uq_calibration.csv`
- `uq_conformal.csv`
- `uq_ensemble.csv`
- `figures/uq_reliability.png`

**Data used:** train split, as 5-fold out-of-fold predictions for fitting calibrators, and the validation split for evaluation. The test split was used once in week 7 and stays untouched.

---

## 1. Recommendation

**Use Venn-Abers calibration** for the per-leg late probability, **plus class-conditional (Mondrian) split conformal prediction sets** for the alert decision. **Do not use** bootstrap ensembles or Bayesian/probabilistic boosting models.

| Layer | Method | What dispatch sees |
|---|---|---|
| 1. How likely is this leg to be late? | **Venn-Abers** (inductive) on top of the selected gradient-boosting model | A calibrated probability, e.g. "late risk 6%", with a narrow [p0, p1] range that widens where calibration data is thin |
| 2. Should we act on it? | **Mondrian conformal sets**, α = 0.10 | `{late}` → alert · `{on-time}` → no alert · `{late, on-time}` → "**model can't tell**": standard monitoring, no alert |

**Why it fits this deployment:**
1. **The current probabilities are wrong by a factor of up to 3, and Venn-Abers fixes that.** On non-extreme legs the model says 17% when the real rate is 5%. A dispatcher reading "17%" today is being misled. Venn-Abers brings non-extreme legs to 5.3% (observed 5.3%) and reduces calibration error (ECE) from 0.106 to 0.015.
2. **Conformal sets state the project's main finding at the level of each leg.** On capped legs, 84% of sets are a confident `{late}`. On non-extreme legs, 54% are "can't tell". That is the honest output of a model with no skill outside the cap cluster, and it gives dispatch an explicit *abstain* option instead of a false alarm or a false all-clear.
3. **It adds almost nothing to inference time.** Both layers are a lookup on the model's existing score: one model fit, no extra models at prediction time. That matters for live dispatch (week 6 trade-off report).
4. **Both have finite-sample guarantees** under exchangeability. Ensembles and Bayesian models don't.

## 2. Deployment context: what "confidence" has to mean here

| Constraint | Implication for the method |
|---|---|
| Binary decision at t₀ (20% of the leg covered): alert a dispatcher or not | The output must be a **probability** and/or an **act / don't act / unsure** signal, not an interval on a continuous value |
| Imbalanced: 17% late overall, 5% on non-extreme legs | Per-class guarantees matter. A method that is 90% right overall can still miss most late legs (§4.2). |
| Selected model trained with `class_weight="balanced"` | Its scores are **deliberately inflated** for ranking, so they are not probabilities as they stand |
| Two regimes: capped legs (decisive) vs non-extreme legs (no skill) | The method should express *different confidence in each regime* |
| Small data: 1,800 training legs, 600 validation, test already used | No room for a separate large calibration set, and methods with many parameters will overfit |
| Live scoring, latency budget ~1–2 s | Prefer methods that post-process one model over methods that run many models |
| Dispatchers aren't statisticians | Output must be explainable in one sentence |

## 3. Approaches surveyed

### 3.1 Calibration: make the score a trustworthy probability

| Method | How it works | Strengths | Weaknesses |
|---|---|---|---|
| **Platt scaling** (Platt, 1999) | Logistic regression on the model's log-odds: 2 parameters | Very data-efficient; smooth; easy to explain | Assumes a sigmoid-shaped distortion. Here it under-calibrates capped legs (ECE 0.116). |
| **Isotonic regression** (Zadrozny & Elkan, 2002) | Monotone step function from score to frequency | No shape assumption; best ECE here (0.008) | Can overfit with few positives (Niculescu-Mizil & Caruana, 2005). Output is coarse: only **14 distinct probabilities** across 600 legs. Not reliable at the extremes. |
| **Venn-Abers** (Vovk & Petej, 2014) | Isotonic regression fitted twice per leg, once assuming each label. Gives a range [p0, p1] and a merged probability. | Calibration **guaranteed** in finite samples under exchangeability. The range width shows where calibration data is thin. Same monotone flexibility as isotonic. | Slower to fit: two isotonic fits per prediction, still milliseconds. Less widely known. |

### 3.2 Conformal prediction: guaranteed prediction *sets*

| Method | How it works | Strengths | Weaknesses |
|---|---|---|---|
| **Split conformal, marginal (LAC)** (Vovk et al., 2005; Angelopoulos & Bates, 2023) | From calibration nonconformity scores (1 − p of the true class), choose a cutoff so the true label is in the set ≥ 1 − α of the time | Distribution-free coverage guarantee; works on top of any model; no retraining | The guarantee is **on average across legs**. With a 17% minority class it can be met while missing late legs (§4.2). |
| **Mondrian (class-conditional) conformal** | A separate cutoff for each true class | Coverage ≥ 1 − α **separately for late and for on-time legs** | More "can't tell" sets, which is the honest price. Coverage within a sub-segment (e.g. non-extreme) is still not guaranteed unless that segment gets its own calibration. |

### 3.3 Probabilistic models: model the uncertainty directly

| Method | How it works | Strengths | Weaknesses |
|---|---|---|---|
| **Bootstrap / deep-style ensembles** (Lakshminarayanan et al., 2017) | Train K models on resamples; spread of predictions = model (epistemic) uncertainty | Intuitive; captures model instability | K× training **and inference** cost. No coverage guarantee. Here the spread mostly re-states the probability (§4.3). |
| **Bayesian logistic regression** | Posterior over the weights → predictive distribution | Principled; credible intervals per leg | Needs the weaker linear model (lower PR-AUC in week 4). Results depend on the prior. MCMC or variational fitting is new tooling. |
| **NGBoost / distributional boosting** (Duan et al., 2020) | Boosting that outputs distribution parameters | Native probabilistic output | For a binary target this is just a Bernoulli probability, i.e. still needs calibration. New dependency, not in the stack. |

## 4. Evidence from our data (validation split)

![Reliability diagram](figures/uq_reliability.png)

### 4.1 Calibration

| Method | Segment | Observed late rate | Mean predicted | ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| **Raw scores** | all legs | 0.173 | **0.279** | **0.106** | 0.074 | 0.287 |
| Raw scores | non-extreme | 0.053 | **0.171** | **0.122** | 0.075 | 0.287 |
| Platt | all legs | 0.173 | 0.169 | 0.027 | 0.056 | 0.232 |
| Platt | non-extreme | 0.053 | 0.059 | 0.045 | 0.052 | 0.221 |
| Isotonic | all legs | 0.173 | 0.170 | 0.008 | 0.054 | 0.216 |
| Isotonic | non-extreme | 0.053 | 0.050 | 0.002 | 0.051 | 0.208 |
| **Venn-Abers** | all legs | 0.173 | 0.169 | 0.015 | 0.054 | 0.216 |
| **Venn-Abers** | non-extreme | 0.053 | 0.053 | 0.025 | 0.051 | 0.208 |

**What the table shows:**
- **The raw model over-states lateness** by 1.6× overall and **3.3× on non-extreme legs**. This is the expected side effect of class weighting.
- **All three calibrators fix the level.** Isotonic and Venn-Abers are best. Platt is worst on capped legs, where the distortion isn't sigmoid-shaped.
- **Calibration does not add skill.** Calibrating non-extreme legs maps them all near the 5% base rate. That's correct: the model can't separate them.
- **The Venn-Abers range is narrow:** mean width 0.008, rising to 0.028 on capped legs, where calibration data is sparser. It tells us the *calibration* is well determined. It does **not** say the model is unsure about non-extreme legs; the probability of about 5% says that.

### 4.2 Conformal sets (α = 0.10, calibrated on train out-of-fold predictions)

| Variant | Segment | Coverage | Late legs covered | `{late}` | `{on-time}` | `{late, on-time}` | Empty |
|---|---|---|---|---|---|---|---|
| Marginal | all legs | 0.915 | **0.769** | 0.158 | 0.822 | 0.000 | 0.020 |
| Marginal | non-extreme | 0.913 | **0.077** | 0.020 | 0.958 | 0.000 | 0.022 |
| **Mondrian** | all legs | 0.928 | **0.923** | 0.192 | 0.342 | 0.467 | 0.000 |
| **Mondrian** | capped legs | 0.905 | 1.000 | **0.838** | 0.019 | 0.143 | 0.000 |
| **Mondrian** | non-extreme | 0.933 | 0.692 | 0.055 | 0.410 | **0.535** | 0.000 |

**Two takeaways:**
- **The marginal version is dangerous here.** It meets 90% coverage overall by almost always saying `{on-time}` for non-extreme legs. It covers only **2 of 26 late non-extreme legs** while reporting "91% coverage".
- **Mondrian protects late legs.** Late-class coverage is 92%, and it is honest about what the model can't separate: 54% of non-extreme legs get "can't tell". Non-extreme late coverage (69%) is still below 90%, because Mondrian guarantees coverage **per class, not per segment**. Calibrating separately by segment × class would fix that, at the cost of only 74 late calibration legs in the non-extreme cell.

### 4.3 Bootstrap ensemble (20 models)

| Segment | Mean SD of predicted probability | 90th percentile | Spearman(SD, absolute error) |
|---|---|---|---|
| All legs | 0.076 | 0.155 | 0.83 |
| Capped legs | 0.076 | 0.208 | 0.80 |
| Non-extreme | 0.075 | 0.146 | 0.83 |

The spread correlates strongly with error, but mostly because both grow as p moves towards 0.5: a Bernoulli outcome is most uncertain there. That is information the calibrated probability already carries. The spread is the **same on capped and non-extreme legs** (0.076 vs 0.075), so it fails to flag the regime where the model has no skill. It costs **20×** the training and inference.

## 5. Comparison matrix

Criteria are weighted for this deployment. ✅ good · ◐ partial · ❌ poor.

| Criterion | Platt | Isotonic | **Venn-Abers** | Marginal conformal | **Mondrian conformal** | Bootstrap ensemble | Bayesian LR / NGBoost |
|---|---|---|---|---|---|---|---|
| Fixes the 1.6–3.3× probability inflation | ◐ | ✅ | ✅ | n/a | n/a | ❌ (inherits weighting) | ◐ |
| Finite-sample guarantee | ❌ | ❌ | ✅ calibration | ✅ marginal only | ✅ per class | ❌ | ❌ (depends on the prior) |
| Protects the late class | n/a | n/a | n/a | ❌ (7.7% on non-extreme) | ✅ (92% overall) | n/a | n/a |
| Shows the no-skill regime | ◐ (≈ base rate) | ◐ | ◐ | ❌ | ✅ ("can't tell") | ❌ (same spread) | ◐ |
| Data efficiency (1,800 legs) | ✅ | ◐ (coarse, 14 levels) | ✅ | ✅ | ◐ (fewer late legs per cutoff) | ◐ | ◐ |
| Inference cost | ✅ ~0 | ✅ ~0 | ✅ ~ms | ✅ ~0 | ✅ ~0 | ❌ 20× | ◐ |
| Keeps the selected model | ✅ | ✅ | ✅ | ✅ | ✅ | ◐ (K copies) | ❌ (different model) |
| Explainable to dispatchers | ✅ | ✅ | ◐ | ◐ | ✅ ("alert / no alert / unsure") | ◐ | ❌ |

## 6. Assumptions and risks of the recommendation

| Risk | Why it matters | Mitigation |
|---|---|---|
| **Exchangeability** | Both guarantees assume new legs come from the same distribution as the calibration legs. `leg_id` isn't real time (week 5), so drift can't be checked offline. | Monitor coverage and calibration on live legs. Recalibrate on a rolling window; this needs only scores and outcomes, no retraining. |
| **The cap artifact gets fixed upstream** | Capped legs would disappear and every calibration fitted on them would be wrong. | Recalibrate on post-fix data. Fit the non-extreme calibration separately so it is unaffected. |
| **Calibration data is re-used training data** | Out-of-fold predictions are not a fully independent calibration set. | The validation split checks it (this document). A clean holdout would need new data, since the test set is spent. |
| **Small late-class calibration counts** | 311 late legs overall, 74 non-extreme. Mondrian cutoffs, especially per segment, will be noisy. | Report the guarantee with α = 0.10 rather than 0.05. Re-check as data grows. |
| **"Can't tell" may be most non-extreme legs** | Dispatch might see the model as useless there. | That is the true state of the model. Framing it as "standard monitoring" is more useful than a confident wrong answer. |

## 7. Plan for the rest of week 8

1. **Build:** implement Venn-Abers + Mondrian conformal as a wrapper around the selected model. Add a segment-aware variant (late/on-time × capped/non-extreme) and compare it with class-only Mondrian. Unit-test the coverage logic.
2. **Evaluate:** reliability diagrams, coverage by class and segment, set-size distribution and "can't tell" rate, all on the validation split. Then decide on and document the dispatch decision rule.

## References

- Platt, J. (1999). *Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.*
- Zadrozny, B. & Elkan, C. (2002). *Transforming classifier scores into accurate multiclass probability estimates.* KDD.
- Niculescu-Mizil, A. & Caruana, R. (2005). *Predicting good probabilities with supervised learning.* ICML.
- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.
- Vovk, V. & Petej, I. (2014). *Venn-Abers predictors.* UAI.
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS.
- Duan, T. et al. (2020). *NGBoost: Natural gradient boosting for probabilistic prediction.* ICML.
- Angelopoulos, A. & Bates, S. (2023). *Conformal prediction: A gentle introduction.* Foundations and Trends in ML.
