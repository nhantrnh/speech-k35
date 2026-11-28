# Emotion-Oriented and Vietnamese-Pretrained Speech Representations Are Complementary, but Single-Seed Evaluation Can Hide It

*Draft 1, 28/11/2026, revised after an external review the same day. Sections 3–5 written; 1, 2 and the abstract are outlines. Numbers come from `code/results/step5_*.csv` and `error_analysis_*.csv`; see [OUTLINE.md](OUTLINE.md) and [PROPOSAL.md](PROPOSAL.md) §5.*

## Abstract (outline)

Vietnamese SER; two kinds of pretraining (emotion-oriented ExHuBERT, Vietnamese wav2vec 2.0); speaker-independent 5-fold, 3 seeds, speaker bootstrap. Findings: combining beats the stronger single encoder by 1–1.5 UA points at prediction and embedding level; probability averaging suffices; correct padding/pooling changes representations but not UA consistently; seed variance is as large as the effects, and one seed alone would have reversed three conclusions.

## 1. Introduction (outline)

- Low-resource Vietnamese SER; two readily available encoders with different pretraining: emotion-oriented (ExHuBERT) and language-specific (wav2vec2-base-vi).
- Combining SSL encoders for SER is established [Wang 2022; Atmaja & Sasou 2023; PARROT 2025; Wu 2023 TODO], including an emotion-tuned encoder with language-specific ones under speaker-independent evaluation [Atmaja & Sasou 2023]. We do not claim the combination is new.
- What is missing: (i) probability averaging vs feature fusion on the *same* frozen checkpoints; (ii) the effect of zero-padding and frame pooling on representations and on conclusions; (iii) separate reporting of speaker-sampling and training (seed) uncertainty; (iv) a tonal language, speaker-independent, with a dominant speaker.
- Definition: *We operationalize complementarity as a measurable improvement from combining representations beyond the stronger individual encoder, under matched speaker-independent evaluation.*
- Contributions (investigate/evaluate, not propose).

## 2. Related work (outline)

TODO after reading Wu et al. 2023. Multi-SSL fusion for SER; Vietnamese SER on ViSEC; speaker-independent evaluation and seed variance.

## 3. Experimental setup

### 3.1 Data and folds

We use ViSEC [TODO cite], 5,280 Vietnamese utterances from 147 speakers labelled with four emotions (angry 1,466, happy 1,228, neutral 1,507, sad 1,079). The speaker distribution is extremely skewed: speaker 0 contributes 2,217 utterances (42% of the data and 58% of the angry class), the median speaker has 10, and 35 speakers have a single class. We split speakers into five folds with stratified group k-fold; speaker 0 necessarily forms fold 0 alone, and folds 1–4 hold 763–772 utterances each. The fold assignment is fixed and shared by every system. Within each training split, 15% of the speakers are held out as validation speakers; which speakers are drawn depends on the seed (Section 3.5).

### 3.2 Encoders and fine-tuning

**ExHuBERT** [TODO cite] is a HuBERT-large model extended with 24 additional transformer layers and fine-tuned for emotion on a large multi-corpus collection; its convolutional feature encoder uses layer normalisation. We freeze the feature encoder and the 24 original layers and train the 24 extension layers, the projector and a new four-class linear head. **wav2vec2-base-vi** [TODO cite `nguyenvulebinh/wav2vec2-base-vi`] is a wav2vec 2.0 base model pretrained on about 13k hours of Vietnamese; its feature encoder uses group normalisation. We freeze the feature encoder and train all transformer layers and a linear head on the mean-pooled last hidden state. An architecture-matched English model (facebook/wav2vec2-base, LibriSpeech 960 h) serves as a control (Section 4.5).

Both encoders share one recipe: random 3 s training crops (shorter clips zero-padded), class-weighted cross-entropy, AdamW (weight decay 0.01) with a one-cycle schedule (10% warm-up), learning rate 2·10⁻⁵ for the encoder and 10⁻³ for the head, batch size 8. Test utterances are scored whole. The number of epochs is fixed per encoder, 4 for ExHuBERT and 9 for wav2vec2-base-vi, and the last epoch is kept. Validation UA did not predict test UA in a pilot (correlation −0.06 for ExHuBERT and −0.68 for wav2vec2-base-vi), so we do not select checkpoints on it. The epoch counts were chosen on fold-1 validation in that pilot, during which fold-1 test UA was also displayed; we therefore treat fold 1 as used for configuration and report every comparison also on folds 0, 2, 3, 4, on which no hyperparameter was chosen. The later analysis plan (the fusion design and the seed runs) was, however, written after the seed-42 results of the single systems had been seen, so these four folds are a sensitivity view rather than a fully untouched test set.

### 3.3 Padding and frame pooling

The original recipe mean-pools over all frames, including those produced by zero-padding (B0, B0'). We compare it with pooling over real frames only, adapted to each normalisation type:
- **ExHuBERT (layer norm):** pass the attention mask and average the projected frames that the mask marks as valid (B1). With pretrained weights this reproduces the unpadded vector exactly (cosine 1.000 on three 1.3–1.5 s utterances padded to 3 s).
- **wav2vec2 (group norm):** the feature encoder normalises over the whole input, padding included, so a mask cannot undo it (cosine to the unpadded vector 0.89–0.96 even with the mask, 0.08–0.31 for the original pooling). We therefore run every clip unpadded, one forward pass per clip, and average its frames (B2).

### 3.4 Combining the encoders

**Probability averaging.** B2' averages the class probabilities of B0 and B0'; B3 averages those of B1 and B2.

**Feature fusion.** To compare fusion strategies on identical encoders, we freeze the fine-tuned B1 and B2 encoders of each fold and extract, for every utterance, the pooled vector that the encoder's own head receives, together with that head's probabilities. Re-running the stored fold checkpoints reproduces the original test predictions (argmax agreement ≥ 99.87% in every fold and seed, maximum probability difference 0.006). On these vectors we train, per fold, a small head: per-encoder z-scoring, concatenation, Linear(d, 256)–ReLU–Dropout(0.3)–Linear(256, 4), class-weighted cross-entropy, AdamW (learning rate 10⁻³, weight decay 10⁻²), batch 64. **B4** uses both encoders; **H-ex** and **H-vi** are the same head on one encoder, trained identically, so that B4 − H-vi isolates combining from re-training a head. B1r, B2r and B3r denote the original heads and their average recomputed from the same stored checkpoints. The number of head epochs was fixed to 1 on fold-1 validation of seed 42 before any test result was computed. In the sensitivity analysis below, the fold-1 head of seed 42 is trained on the same validation speakers that fixed this number; the other 14 fold–seed combinations are unaffected. The design, controls and comparisons were recorded before the first result.

The heads are trained on the training speakers' utterances (main analysis). Because the encoders were fine-tuned on exactly these utterances, the embeddings are in-sample; as a sensitivity analysis we train the heads on the held-out validation speakers instead (a few hundred utterances per fold, 191–473 for seed 42), which the encoders never saw.

| ID | Encoder(s) | Pooling | Combination |
|---|---|---|---|
| B0 / B1 | ExHuBERT | padded mean / masked mean | — |
| B0' / B2 | wav2vec2-base-vi | padded mean / unpadded mean | — |
| B2' / B3 | B0 + B0' / B1 + B2 | as the members | probability average |
| H-ex / H-vi | frozen B1 / B2 encoder | masked / unpadded mean | new MLP head |
| B4 | frozen B1 + B2 encoders | masked / unpadded mean | concatenation + MLP head |

### 3.5 Evaluation protocol

The primary metric is unweighted accuracy (UA, mean per-class recall) pooled over all out-of-fold predictions. Every comparison is the difference in pooled UA between two systems on the same utterances, reported on three views: all data, without speaker 0, and on folds 0, 2, 3, 4. We separate two sources of uncertainty. *Speaker sampling:* a paired bootstrap over speakers gives a 95% interval per seed. Each replicate draws the 147 speakers with replacement, includes all utterances of every drawn speaker, and computes the UA of both systems on that same replicate and then their difference; the interval is the 2.5th–97.5th percentile of the 1,000 differences. No replicate lacked a class (the smallest class count in any replicate is 248), so UA is always the mean of four recalls. The interval describes the uncertainty due to which speakers were observed, given fixed checkpoints and a fixed fold assignment; it is not the total uncertainty of a system. *Training:* we repeat every fine-tuning run with three seeds (42, 1, 2) and report the mean ± SD of each difference. A seed changes the head initialisation, the batch order and the validation speakers, and therefore the training speakers. Seed 42 is the seed of the pilot runs; seeds 1 and 2 were added afterwards. Three seeds give only a rough estimate of training variability, so we report every seed rather than relying on the SD.

The decision rule was fixed before the seed runs: we write "A outperforms B" only if the difference is positive in every seed on all three views. Otherwise we write "trend" or "no difference" and give the numbers. The number of seeds whose interval excludes zero is reported as a description of consistency, not as a test.

## 4. Results

**Table 1.** Pooled UA per seed (42 / 1 / 2) and mean ± SD over seeds.

| System | All data | Mean ± SD | Without speaker 0 | Folds 0, 2, 3, 4 |
|---|---|---|---|---|
| B0 ExHuBERT, padded | 0.577 / 0.558 / 0.559 | 0.565 ± 0.011 | 0.607 ± 0.011 | 0.554 ± 0.014 |
| B1 ExHuBERT, masked | 0.581 / 0.571 / 0.577 | 0.576 ± 0.005 | 0.616 ± 0.006 | 0.569 ± 0.006 |
| B0' wav2vec2-vi, padded | 0.594 / 0.583 / 0.588 | 0.588 ± 0.005 | 0.613 ± 0.001 | 0.582 ± 0.005 |
| B2 wav2vec2-vi, unpadded | 0.611 / 0.588 / 0.577 | 0.592 ± 0.017 | 0.625 ± 0.009 | 0.584 ± 0.019 |
| B2' = B0 + B0' | 0.606 / 0.601 / 0.603 | 0.603 ± 0.003 | 0.640 ± 0.003 | 0.595 ± 0.003 |
| B3 = B1 + B2 | 0.614 / 0.604 / 0.599 | **0.606 ± 0.008** | **0.645 ± 0.005** | **0.599 ± 0.009** |
| H-ex (frozen B1 encoder, new head) | 0.575 / 0.578 / 0.565 | 0.573 ± 0.007 | 0.621 ± 0.009 | 0.563 ± 0.008 |
| H-vi (frozen B2 encoder, new head) | 0.607 / 0.596 / 0.569 | 0.591 ± 0.019 | 0.626 ± 0.017 | 0.582 ± 0.017 |
| B4 (frozen B1 + B2, concatenation) | 0.613 / 0.610 / 0.583 | 0.602 ± 0.017 | 0.643 ± 0.010 | 0.594 ± 0.020 |

H-ex, H-vi and B4: heads trained on the training speakers (`step5_fusion_seed_systems.csv`).

**Table 2.** Differences in pooled UA (all data) per seed, mean ± SD, number of seeds whose 95% speaker-bootstrap interval lies above zero, and the verdict of the pre-registered rule (all seeds positive on all three views).

| Comparison | Seed 42 / 1 / 2 | Mean ± SD | CI > 0 | Verdict |
|---|---|---|---|---|
| B1 − B0 (masking, ExHuBERT) | +0.004 / +0.012 / +0.018 | +0.012 ± 0.007 | 1/3 | trend (one seed negative without speaker 0) |
| B2 − B0' (unpadded, wav2vec2-vi) | +0.018 / +0.005 / −0.011 | +0.004 ± 0.014 | 1/3 | no difference |
| B3 − B2' (padding fix, ensemble) | +0.008 / +0.003 / −0.003 | +0.002 ± 0.006 | 0/3 | no difference |
| B2' − B0' (combining, padded) | +0.013 / +0.018 / +0.014 | +0.015 ± 0.003 | 2/3 | **outperforms** |
| B3 − B2 (combining, unpadded) | +0.003 / +0.016 / +0.022 | +0.014 ± 0.010 | 2/3 | **outperforms** |
| B4 − H-vi (combining embeddings) | +0.007 / +0.014 / +0.014 | +0.012 ± 0.004 | 2/3 | **outperforms** |
| B4 − B2r | +0.002 / +0.022 / +0.005 | +0.010 ± 0.011 | 1/3 | outperforms (small) |
| H-vi − B2r (re-training the head only) | −0.005 / +0.008 / −0.008 | −0.002 ± 0.009 | 0/3 | no difference |
| B4 − B3r (feature fusion vs averaging) | −0.001 / +0.006 / −0.016 | −0.004 ± 0.011 | 0/3 | no difference |

### 4.1 Padding and pooling

Removing padding from the pooled representation changes the representation substantially, especially for the group-normalised wav2vec2 encoder (Section 3.3), but it does not change UA consistently after fine-tuning. For wav2vec2-base-vi the difference changes sign across seeds (B2 − B0' = +0.018 / +0.005 / −0.011, mean +0.004 ± 0.014). For ExHuBERT the difference is positive in every seed on all data (+0.012 ± 0.007) but negative for one seed without speaker 0, a trend under our rule. Inside the ensemble the fix makes no difference (B3 − B2' = +0.002 ± 0.006). The fine-tuned models appear to adapt to the padding they were trained with.

### 4.2 Complementarity at the prediction level

Averaging the probabilities of the two encoders outperforms the stronger single encoder in both pooling configurations: +0.015 ± 0.003 with padded pooling (B2' − B0') and +0.014 ± 0.010 with correct pooling (B3 − B2). Both differences are positive in every seed, without speaker 0 (+0.026 ± 0.002 and +0.020 ± 0.004) and on folds 0, 2, 3, 4 (+0.013 ± 0.002 and +0.015 ± 0.010). Correct pooling therefore leaves the complementarity intact. The gain over the weaker encoder (B3 − B1 = +0.030 ± 0.006) is larger but, by our definition, only shows that combining does no harm.

![Figure 1](figures/fig1_seed_differences.png)

**Figure 1.** Pooled-UA differences per seed with 95% speaker-bootstrap intervals, on all data, without speaker 0 and on folds 0, 2, 3, 4. Fusion heads trained on the training speakers.

### 4.3 Feature-level fusion

Concatenating the frozen embeddings also outperforms the stronger single model. Against a head trained identically on the wav2vec2-vi embedding alone, B4 gains +0.012 ± 0.004, positive in every seed and view. Re-training a head by itself changes nothing (H-vi − B2r = −0.002 ± 0.009), so the gain comes from the second encoder. Feature fusion, however, does not outperform probability averaging of the same checkpoints (B4 − B3r = −0.004 ± 0.011, sign changing across seeds). When the heads are trained on the unseen validation speakers, the comparison with the matched single-encoder head is unchanged (B4 − H-vi = +0.013 ± 0.006, positive in every seed), so the embedding-level gain is not an artefact of in-sample features. With so little training data, though, every head is weaker (H-vi − B2r = −0.021 ± 0.004), and averaging is clearly better than fusion (B4 − B3r = −0.021 ± 0.002, interval below zero in every seed). We did not try gated or cross-attention fusion: since concatenation extracts nothing beyond what averaging already obtains, we see no evidence of headroom that a more expressive fusion would exploit.

### 4.4 Where the gain comes from

The two encoders disagree on 34% of the utterances in every seed. An oracle that picks whichever encoder is right would reach an accuracy of 0.70–0.73, against 0.57–0.61 for wav2vec2-vi; averaging recovers only 1.5–2 points of this gap. Averaging changes wav2vec2-vi's answer on about 1,000 utterances, correcting 400–440 and breaking 320–375 of them, so the net gain is a small difference between two large flows, which explains its sensitivity to the seed.

By class, averaging raises recall for angry (+0.022 on average; positive in 3/3 seeds, interval above zero in 2/3), happy (+0.025; 2/3, 1/3) and neutral (+0.018; 3/3, 0/3), and lowers it for sad (−0.011; never positive, but no interval excludes zero). The class-level changes are thus mostly within speaker-sampling uncertainty; only the angry gain is reasonably consistent. The direction is interpretable: wav2vec2-vi over-predicts sad, and averaging with ExHuBERT reduces neutral→sad confusions by 3.1 points at the cost of 1.7 points more sad→neutral. Feature fusion moves the same confusions but is less stable by class (for example angry −0.079 in seed 2 against +0.012 and +0.042 in the others).

The gain is not driven by the dominant speaker. Counting correctly classified utterances, the 146 other speakers gain +57 / +68 / +74 over wav2vec2-vi across seeds, while speaker 0 contributes −32 / +26 / +43. About twice as many speakers improve as get worse (54–61 vs 28–34). Speaker 0 also explains why seed 42 shows almost no gain on all data (+0.003) while showing +0.016 without speaker 0. The gain is similar across accents once speaker 0 is excluded (about +0.025 each). A post-hoc look by gender suggests a larger gain for male speakers (+0.032, vs +0.009 for female speakers without speaker 0; difference positive in all seeds, interval excluding zero in one); we report it as a hypothesis only. Gender and accent labels are inconsistent for 8 speakers.

### 4.5 Vietnamese vs English wav2vec 2.0

Seed 42 only; seeds 1 and 2 pending (TODO). As a single encoder, Vietnamese pretraining outperforms the architecture-matched English model by +0.060 [+0.025, +0.077]. As a partner of ExHuBERT, the Vietnamese model is better by +0.021 [−0.004, +0.033] with probability averaging and +0.039 [+0.011, +0.053] with feature fusion. Since the single-model gap is larger than either, these numbers mostly reflect the stronger partner, not a language-specific complementarity.

### 4.6 What a single seed would have concluded

The two additional seeds changed three conclusions suggested by the pilot seed (seed 42): that unpadded pooling helps the group-normalised encoder (B2 − B0' = +0.018, interval above zero), that complementarity disappears once pooling is corrected (B3 − B2 = +0.003), and that feature fusion brings no gain over the stronger single model (B4 − B2r = +0.002). In all three cases seed 42 is the seed in which the wav2vec2-vi model happens to be strongest (0.611, against 0.588 and 0.577). The seed-to-seed spread of a single system's UA (SD up to 0.017) is as large as every effect we measure (0.004–0.015), and the speaker-bootstrap interval of one seed does not capture it. This illustrates how a single run can give a misleading picture of relative effects; with three seeds we cannot estimate how often this happens in general.

## 5. Discussion and limitations

The gain from combining emotion-oriented and Vietnamese-pretrained representations is real but small, 1–1.5 UA points over the stronger encoder. It survives correct pooling, the removal of the dominant speaker and the exclusion of the fold used for configuration. Probability averaging, which needs no additional training, captures all of it; a fusion head on the same frozen embeddings adds nothing. The two encoders disagree on a third of the utterances, but a simple combination converts little of that disagreement into accuracy, and the net gain is the small difference of large opposing flows.

Methodologically, two additional seeds were enough to change three conclusions suggested by the pilot seed. Reporting seed variance separately from speaker-sampling uncertainty, and fixing the decision rule before the seed runs, is what kept these conclusions out of the paper.

Limitations: three seeds are a minimum and say little about stability, and the pilot seed is not a random draw independent of the configuration choices; a single dataset (no second public Vietnamese corpus of comparable size); one encoder pair; a dataset dominated by one speaker; epochs fixed on fold 1, whose test score had been seen; in-sample embeddings for the main fusion analysis; the English control has one seed (TODO); inconsistent gender and accent labels.

## 6. Conclusion (outline)

## References (TODO)

ViSEC; ExHuBERT; wav2vec 2.0; HuBERT; wav2vec2-base-vi; Wang et al. 2022; Atmaja & Sasou 2023; PARROT 2025; Wu et al. 2023.
