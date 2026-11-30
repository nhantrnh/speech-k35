# Numbers for paper/draft.md (Draft 7)

Source: [50_paper_numbers.py](../scripts/50_paper_numbers.py) (definitions in its docstring). Decimal point as in the paper. A = ExHuBERT, B = wav2vec2-base-vi, EN = wav2vec2-base (English), ⊕ = equal-weight probability average. CI = 95% speaker bootstrap, 1,000 resamples, default_rng(0), np.unique speakers, the same resamples for every system of a view (identical draws to scripts 47 and 49). Quantities using a 'better member' re-pick it on every resample.

## 1. Systems (Table 1): pooled UA, mean ± SD over seeds or seed pairs

| System | n | all data | w/o speaker 0 | folds 0, 2, 3, 4 |
|---|---|---|---|---|
| A (5 seeds) | 5 | 0.576 ± 0.004 (0.571–0.581) | 0.617 ± 0.006 (0.609–0.624) | 0.569 ± 0.004 (0.564–0.575) |
| B (5 seeds) | 5 | 0.596 ± 0.014 (0.577–0.611) | 0.629 ± 0.009 (0.616–0.639) | 0.588 ± 0.015 (0.568–0.604) |
| A (seeds 42,1,2) | 3 | 0.576 ± 0.005 (0.571–0.581) | 0.616 ± 0.006 (0.609–0.622) | 0.569 ± 0.006 (0.564–0.575) |
| B (seeds 42,1,2) | 3 | 0.592 ± 0.017 (0.577–0.611) | 0.625 ± 0.009 (0.616–0.634) | 0.584 ± 0.019 (0.568–0.604) |
| EN (seeds 42,1,2) | 3 | 0.544 ± 0.007 (0.537–0.551) | 0.601 ± 0.011 (0.594–0.613) | 0.533 ± 0.009 (0.525–0.542) |
| A⊕B (5 seeds) | 5 | 0.609 ± 0.008 (0.599–0.619) | 0.648 ± 0.006 (0.640–0.655) | 0.601 ± 0.008 (0.591–0.610) |
| A⊕B (seeds 42,1,2) | 3 | 0.606 ± 0.008 (0.599–0.614) | 0.645 ± 0.005 (0.640–0.650) | 0.599 ± 0.009 (0.591–0.609) |
| A⊕B, different seeds (20 pairs) | 20 | 0.611 ± 0.008 (0.591–0.623) | 0.650 ± 0.007 (0.634–0.663) | 0.603 ± 0.008 (0.584–0.615) |
| B⊕B (10 pairs) | 10 | 0.605 ± 0.008 (0.594–0.617) | 0.639 ± 0.004 (0.631–0.647) | 0.597 ± 0.008 (0.586–0.608) |
| A⊕A (10 pairs) | 10 | 0.582 ± 0.003 (0.577–0.588) | 0.623 ± 0.006 (0.614–0.631) | 0.575 ± 0.003 (0.571–0.580) |
| A⊕A (3 pairs of 42,1,2) | 3 | 0.582 ± 0.003 (0.579–0.585) | 0.622 ± 0.002 (0.620–0.625) | 0.575 ± 0.003 (0.572–0.578) |
| EN⊕EN (3 pairs) | 3 | 0.560 ± 0.005 (0.557–0.566) | 0.614 ± 0.005 (0.608–0.618) | 0.548 ± 0.005 (0.545–0.553) |
| A⊕EN (seeds 42,1,2) | 3 | 0.588 ± 0.005 (0.583–0.593) | 0.640 ± 0.001 (0.639–0.642) | 0.576 ± 0.005 (0.570–0.580) |

Per-seed UA of B (all data): 42: 0.611, 1: 0.588, 2: 0.577, 3: 0.607, 4: 0.597

## 2. Differences with 95% CI

| Quantity | all data | w/o speaker 0 | folds 0, 2, 3, 4 |
|---|---|---|---|
| mean g_cross (A⊕B − better member, re-picked) | +0.0127 [+0.0048, +0.0253] | +0.0191 [+0.0084, +0.0266] | +0.0137 [+0.0072, +0.0255] |
| A⊕B − B (B fixed; = 49 cross − single_vi) | +0.0127 [+0.0049, +0.0289] | +0.0191 [+0.0084, +0.0309] | +0.0137 [+0.0074, +0.0290] |
| B⊕B − B (2 runs − 1 run, vi) | +0.0092 [+0.0067, +0.0118] | +0.0092 [+0.0056, +0.0128] | +0.0090 [+0.0060, +0.0119] |
| A⊕A − A (2 runs − 1 run, ExHuBERT) | +0.0063 [+0.0032, +0.0085] | +0.0058 [+0.0023, +0.0091] | +0.0064 [+0.0027, +0.0086] |
| EN⊕EN − EN (2 runs − 1 run, English, 3 seeds) | +0.0161 [+0.0079, +0.0195] | +0.0125 [+0.0069, +0.0185] | +0.0150 [+0.0052, +0.0188] |
| D = A⊕B − B⊕B | +0.0035 [−0.0043, +0.0205] | +0.0099 [−0.0014, +0.0224] | +0.0047 [−0.0013, +0.0204] |
| D, A and B from different seeds | +0.0052 [−0.0027, +0.0223] | +0.0120 [+0.0004, +0.0247] | +0.0063 [+0.0001, +0.0225] |
| A⊕B − A⊕A | +0.0264 [+0.0175, +0.0343] | +0.0252 [+0.0149, +0.0357] | +0.0259 [+0.0168, +0.0375] |
| mean g_same(A), 10 pairs | +0.0041 [−0.0031, +0.0054] | +0.0020 [−0.0048, +0.0058] | +0.0039 [−0.0046, +0.0055] |
| mean g_same(B), 10 pairs | +0.0004 [−0.0029, +0.0062] | +0.0036 [−0.0019, +0.0079] | −0.0001 [−0.0036, +0.0056] |
| Δ (Eq. 2, pre-registered; g_same over A 10 + B 10 pairs) | +0.0104 [+0.0043, +0.0237] | +0.0163 [+0.0065, +0.0249] | +0.0118 [+0.0067, +0.0252] |
| Δ, cross pairs from different seeds (20) | +0.0119 [+0.0055, +0.0247] | +0.0175 [+0.0080, +0.0256] | +0.0129 [+0.0078, +0.0254] |
| b_B (vi, 5 seeds) | +0.0088 [+0.0038, +0.0110] | +0.0056 [+0.0031, +0.0097] | +0.0091 [+0.0046, +0.0114] |
| b_A (ExHuBERT, 5 seeds) | +0.0022 [+0.0016, +0.0078] | +0.0038 [+0.0019, +0.0090] | +0.0024 [+0.0017, +0.0090] |
| b_EN (English, 3 seeds) | +0.0045 [+0.0019, +0.0113] | +0.0065 [+0.0021, +0.0128] | +0.0058 [+0.0023, +0.0126] |
| b_A (ExHuBERT, seeds 42,1,2) | +0.0034 [+0.0013, +0.0093] | +0.0043 [+0.0010, +0.0110] | +0.0037 [+0.0017, +0.0105] |
| mean g_cross(A, EN), 3 seeds | +0.0122 [−0.0016, +0.0302] | +0.0241 [+0.0084, +0.0327] | +0.0068 [−0.0029, +0.0268] |
| mean g_same(A), 3 pairs of 42,1,2 | +0.0019 [−0.0045, +0.0070] | +0.0020 [−0.0075, +0.0084] | +0.0019 [−0.0066, +0.0072] |
| mean g_same(EN), 3 pairs | +0.0115 [−0.0000, +0.0154] | +0.0060 [−0.0024, +0.0132] | +0.0093 [−0.0034, +0.0131] |
| Δ_en (Eq. 2; g_same over A 3 + EN 3 pairs, seeds 42,1,2) | +0.0054 [−0.0078, +0.0262] | +0.0201 [+0.0051, +0.0293] | +0.0012 [−0.0084, +0.0257] |
| D_en = A⊕EN − A⊕A (seeds 42,1,2) | +0.0068 [−0.0063, +0.0297] | +0.0178 [+0.0009, +0.0343] | +0.0012 [−0.0089, +0.0247] |
| A⊕EN − EN⊕EN (seeds 42,1,2) | +0.0285 [+0.0188, +0.0351] | +0.0264 [+0.0167, +0.0376] | +0.0281 [+0.0160, +0.0329] |
| B − A (5 seeds) | +0.0200 [−0.0021, +0.0313] | +0.0119 [−0.0049, +0.0276] | +0.0185 [−0.0017, +0.0289] |
| B − EN (seeds 42,1,2) | +0.0485 [+0.0121, +0.0623] | +0.0238 [+0.0090, +0.0415] | +0.0510 [+0.0118, +0.0637] |
| A⊕B − A⊕EN (seeds 42,1,2) | +0.0175 [−0.0049, +0.0269] | +0.0053 [−0.0085, +0.0197] | +0.0232 [+0.0043, +0.0296] |

Per-seed g_cross (all data): +0.003 / +0.016 / +0.022 / +0.011 / +0.011; positive on every view in every seed: True
Per-seed g_cross(A, EN) (all data): +0.012 / +0.012 / +0.012
Per-pair B⊕B − mean of its two runs is not used; B⊕B − B above is mean over pairs minus mean over runs.
Fraction of the cross-encoder gain over B (fixed) reached by B⊕B: 0.73 (all data).

## 3. Identity Δ = D + b_B − ½[g_same(A) − g_same(B)] (point estimates)

Holds exactly when B is the better member in every seed (asserted to 1e−12 where that is true). English control: Δ_en = D_en + b_A − ½[g_same(EN) − g_same(A)], with A the better member (seeds 42, 1, 2).

| View | B better in all 5 seeds | Δ | D + b_B − ½[g_A − g_B] | D | b_B | g_same(A) | g_same(B) | A better than EN in all 3 seeds | Δ_en | D_en + b_A − ½[g_EN − g_A] |
|---|---|---|---|---|---|---|---|---|---|---|
| all data | True | +0.0104 | +0.0104 | +0.0035 | +0.0088 | +0.0041 | +0.0004 | True | +0.0054 | +0.0054 |
| w/o speaker 0 | True | +0.0163 | +0.0163 | +0.0099 | +0.0056 | +0.0020 | +0.0036 | True | +0.0201 | +0.0201 |
| folds 0, 2, 3, 4 | True | +0.0118 | +0.0118 | +0.0047 | +0.0091 | +0.0039 | −0.0001 | True | +0.0012 | +0.0012 |

## 4. Disagreement and error overlap between two runs (all data, 5,280 utterances)

disagree = share of utterances with different argmax; both wrong = share wrong in both; phi = correlation of the two error indicators.

| Pair type | disagree mean (min–max) | both wrong mean | phi mean (min–max) |
|---|---|---|---|
| B runs (10 pairs) | 0.190 (0.175–0.204) | 0.337 | 0.699 (0.676–0.721) |
| A runs (10 pairs) | 0.198 (0.182–0.218) | 0.352 | 0.694 (0.672–0.724) |
| EN runs (3 pairs) | 0.283 (0.262–0.297) | 0.356 | 0.592 (0.576–0.623) |
| A vs B, same seed (5) | 0.343 (0.338–0.357) | 0.286 | 0.459 (0.425–0.481) |
| A vs B, different seeds (20) | 0.352 (0.339–0.371) | 0.283 | 0.445 (0.405–0.472) |
| A vs EN, same seed (3) | 0.379 (0.368–0.386) | 0.301 | 0.429 (0.415–0.439) |

Answers changed by averaging, relative to one run of B (all data): A_s⊕B_s vs B_s, per seed (changed / corrected / broken): 42: 1000/401/375; 1: 975/415/322; 2: 1010/439/321; 3: 952/389/326; 4: 1006/434/361. B_s⊕B_t vs each member (20): changed 507 (457–574), corrected 219, broken 170.

## 5. What one seed would conclude (7 comparisons of step5_seed_pairs_s42-1-2-3-4.csv; post hoc)

Criteria (docstring): **sign** ("+" if > 0 on every view, "−" if < 0 on every view, else mixed; one seed: its 3 views; five seeds: all 15 values) and **CI** (all-data 95% CI above / below / containing 0; one seed: the CSV's CI; five seeds: CI of the 5-seed mean difference). A one-seed verdict 'differs' when it is not equal to the five-seed verdict under the same criterion.

| Comparison | question | 5-seed sign | sign per seed 42/1/2/3/4 | 5-seed CI verdict (mean [CI]) | CI per seed 42/1/2/3/4 |
|---|---|---|---|---|---|
| B1 − B0 | padding fix, ExHuBERT (layer norm) | mixed | + / + / mixed / + / + | + (+0.012 [+0.002, +0.019]) | 0 / + / 0 / 0 / + |
| B2 − B0' | padding fix, wav2vec2-vi (group norm) | mixed | + / + / mixed / + / mixed | 0 (+0.006 [−0.004, +0.025]) | + / 0 / 0 / 0 / 0 |
| B3 − B2' | padding fix, ensemble | mixed | + / + / mixed / + / + | 0 (+0.005 [−0.000, +0.017]) | 0 / 0 / 0 / + / 0 |
| B2' − B0' | ensemble vs stronger single, padded | + | + / + / + / + / + | + (+0.013 [+0.003, +0.036]) | 0 / + / + / 0 / 0 |
| B3 − B2 | ensemble vs stronger single, masked | + | + / + / + / + / + | + (+0.013 [+0.005, +0.029]) | 0 / + / + / + / + |
| B3 − B1 | ensemble vs weaker single, masked | + | + / + / + / + / + | + (+0.033 [+0.024, +0.040]) | + / + / + / + / + |
| B2 − B1 | wav2vec2-vi vs ExHuBERT, masked | + | + / + / + / + / + | 0 (+0.020 [−0.002, +0.031]) | 0 / 0 / 0 / + / 0 |

| Seed | differs, sign criterion | differs, CI criterion | differs, Draft 6 count (one-seed CI vs five-seed sign) |
|---|---|---|---|
| 42 | 3/7: B1 − B0, B2 − B0', B3 − B2' | 4/7: B1 − B0, B2 − B0', B2' − B0', B3 − B2 | 4/7: B2 − B0', B2' − B0', B3 − B2, B2 − B1 |
| 1 | 3/7: B1 − B0, B2 − B0', B3 − B2' | 0/7: – | 2/7: B1 − B0, B2 − B1 |
| 2 | 0/7: – | 1/7: B1 − B0 | 1/7: B2 − B1 |
| 3 | 3/7: B1 − B0, B2 − B0', B3 − B2' | 4/7: B1 − B0, B3 − B2', B2' − B0', B2 − B1 | 2/7: B3 − B2', B2' − B0' |
| 4 | 2/7: B1 − B0, B3 − B2' | 1/7: B2' − B0' | 3/7: B1 − B0, B2' − B0', B2 − B1 |
| total | 11/35 | 10/35 | 12/35 |

## 6. Data facts

- ViSEC utterances: 5280
- ViSEC speakers: 147
- ViSEC total hours: 3.1759
- class counts: {'angry': np.int64(1466), 'happy': np.int64(1228), 'neutral': np.int64(1507), 'sad': np.int64(1079)}
- speaker 0 utterances: 2217
- speaker 0 share of data: 0.4199
- speaker 0 share of angry: 0.5832
- speakers with a single class: 35
- fold shares: {0: 0.4199, 1: 0.1445, 2: 0.1447, 3: 0.1462, 4: 0.1447}
- fold 0 speakers: [0]
- THAI-SER utterances: 8375
- THAI-SER scripted / improvised: (3796, 4579)
- THAI-SER test union: 4735
- THAI-SER test scripted / improvised: (3796, 939)
- THAI-SER scripted share of test: 0.8017

THAI-SER no-audio baselines on scripted test utterances (sentence = content_group script1–3):

- paper's 8 session folds: 1857 scripted test utterances; majority label of the sentence UA 0.250; class-frequency-corrected (argmax n(sentence, c) / n(c)) UA 0.309
- content-disjoint split (5 folds): 3796 scripted test utterances; majority label of the sentence UA 0.250; class-frequency-corrected (argmax n(sentence, c) / n(c)) UA 0.313

## 7. Combiners (copied from step5_fusion_seed_pairs.csv and pilot_ab_pairs.csv, seeds 42, 1, 2; all data)

| Difference | question | mean ± SD | per seed 42/1/2 | positive seeds all / w/o spk 0 / folds 0234 |
|---|---|---|---|---|
| B4 − B3r (train) | feature fusion vs probability averaging | −0.004 ± 0.011 | −0.001 / +0.006 / −0.016 | 1 / 1 / 2 |
| B4 − B2r (train) | fusion vs wav2vec2-vi, step-3 head | +0.010 ± 0.011 | +0.002 / +0.022 / +0.005 | 3 / 3 / 3 |
| B4 − H-vi (train) | fusion vs wav2vec2-vi head trained the same way | +0.012 ± 0.004 | +0.007 / +0.014 / +0.014 | 3 / 3 / 3 |
| B4 − H-ex (train) | fusion vs ExHuBERT head trained the same way | +0.029 ± 0.010 | +0.038 / +0.032 / +0.018 | 3 / 3 / 3 |
| B3r − B2r (train) | probability averaging vs wav2vec2-vi (recomputed, fp16 weights) | +0.014 ± 0.010 | +0.003 / +0.016 / +0.022 | 3 / 3 / 3 |
| H-vi − B2r (train) | retrained head vs step-3 head, wav2vec2-vi | −0.002 ± 0.009 | −0.005 / +0.008 / −0.008 | 1 / 2 / 1 |
| B4 − B3r (val) | feature fusion vs probability averaging | −0.021 ± 0.002 | −0.020 / −0.021 / −0.023 | 0 / 0 / 0 |
| B4 − B2r (val) | fusion vs wav2vec2-vi, step-3 head | −0.007 ± 0.008 | −0.017 / −0.005 / −0.001 | 0 / 0 / 1 |
| B4 − H-vi (val) | fusion vs wav2vec2-vi head trained the same way | +0.013 ± 0.006 | +0.008 / +0.013 / +0.019 | 3 / 3 / 3 |
| B4 − H-ex (val) | fusion vs ExHuBERT head trained the same way | +0.018 ± 0.015 | +0.017 / +0.033 / +0.003 | 3 / 3 / 3 |
| H-vi − B2r (val) | retrained head vs step-3 head, wav2vec2-vi | −0.021 ± 0.004 | −0.025 / −0.017 / −0.020 | 0 / 0 / 0 |
| A1 − B3 (pilot_ab) |  | +0.004 ± 0.004 | +0.002 / +0.009 / +0.001 |  |
| A2 − B3 (pilot_ab) |  | −0.003 ± 0.006 | +0.003 / −0.002 / −0.010 |  |
| A3 − B3 (pilot_ab) |  | −0.004 ± 0.005 | +0.001 / −0.006 / −0.007 |  |
| B3-sn − B3 (pilot_ab) |  | −0.071 ± 0.001 | −0.072 / −0.070 / −0.070 |  |
| B4-sn − B3 (pilot_ab) |  | −0.047 ± 0.006 | −0.042 / −0.045 / −0.054 |  |
| B4 − B3 (pilot_ab) |  | −0.004 ± 0.012 | −0.001 / +0.006 / −0.017 |  |
| A1 − B2 (pilot_ab) |  | +0.018 ± 0.011 | +0.005 / +0.025 / +0.023 |  |
| A2 − B2 (pilot_ab) |  | +0.011 ± 0.004 | +0.006 / +0.014 / +0.012 |  |
| A3 − B2 (pilot_ab) |  | +0.010 ± 0.005 | +0.004 / +0.010 / +0.015 |  |
| B2-sn − B2 (pilot_ab) |  | −0.063 ± 0.000 | −0.063 / −0.063 / −0.062 |  |
| B3-sn − B2 (pilot_ab) |  | −0.057 ± 0.011 | −0.069 / −0.054 / −0.048 |  |
| B1-sn − B1 (pilot_ab) |  | −0.068 ± 0.006 | −0.066 / −0.064 / −0.075 |  |
| H-vi-sn − H-vi (pilot_ab) |  | −0.037 ± 0.008 | −0.032 / −0.046 / −0.034 |  |
| B4-sn − B4 (pilot_ab) |  | −0.043 ± 0.007 | −0.041 / −0.051 / −0.037 |  |
| B4-sn − H-vi-sn (pilot_ab) |  | +0.005 ± 0.007 | −0.003 / +0.009 / +0.010 |  |

## 8. Checks

- D and its CI equal ensemble_vs_ensemble.md (script 49) on all three views (4 decimals).
- Δ = +0.010 [+0.004, +0.024] and mean g_cross = +0.013 [+0.005, +0.025] equal delta_5seeds.md (script 47); A⊕B − B (B fixed) = +0.0127 [+0.0049, +0.0289] equals script 49.
- Δ_en point estimates (+0.005 / +0.020 / +0.001) equal delta_5seeds.md §3.
- Single-run UA of A and B equal step5_seed_systems_s42-1-2-3-4.csv (B1, B2), 5 seeds × 3 views.
