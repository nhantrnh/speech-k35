*Draft 7, 30/11/2026*
*Thay Draft 6 (theo ba review): (1) câu chủ đạo không còn "mostly / three quarters / most of that gain": phép so bản ghép cùng cỡ **không phân biệt được** (D = +0.003, tức +0.0035 ở 4 chữ số, [−0.004, +0.021]; KTC chứa cả 0 lẫn toàn bộ +0.013), còn mốc "model tốt hơn" bị lệch; Abstract, đóng góp, §5, §6 sửa theo. (2) Thêm Eq. 4, Δ = D + b_B − ½[ḡ_same(A) − ḡ_same(B)], kiểm bằng số (+0.010 = +0.003 + 0.009 − 0.002); sửa câu "b_B biases Δ". (3) D trả lời câu hỏi thực dụng (encoder khác hay thêm một lần chạy), không phải "ExHuBERT không có thông tin riêng"; thêm bất đồng 34% so với 19% và tương quan lỗi 0.46 so với 0.70. (4) §4.4 đếm lại với cùng tiêu chí cho một seed và năm seed: dấu 11/35, KTC 10/35 (seed 42 không còn nổi bật; bỏ câu "regression to the mean"), ghi rõ hậu kiểm và danh sách 7 so sánh. (5) Fusion: −0.021 (head val) là do head train trên ít người nói (head đơn cũng −0.021); chuẩn hoá người nói ghi rõ mốc (−0.071 so với averaging, −0.043 = B4-sn − B4); "8% (accuracy)"; "3 seeds" ở abstract. (6) Bảng 2: KTC của dòng g_cross chọn lại model tốt hơn (như §3.4), 3 chữ số; Bảng 1 đủ SD, thêm EN ⊕ EN. (7) §3.3: log fold 0 của seed 3, 4 đã in UA trước khi chốt quy tắc; "chốt trước" chỉ bảo vệ tối đa 2/5 seed. (8) THAI-SER: phép so cùng cỡ chốt trước seed 1, 2; 939/4.579 câu ứng tác trong test, 80% test là kịch bản; giải thích mốc 0.626 (CNN-LSTM trên filterbank); baseline kịch bản 0.31 (hiệu chỉnh tần suất lớp); Conclusion chỉ nói lộ ở phần ứng tác. (9) Trích dẫn: [1], [5], [7], [12] thêm trang/doi; [7] "nine feature extractors"; [10] doi ứng viên cần xác minh; bỏ "one or two points [4–7]"; định vị là một phép đo trong SER của hiện tượng đã biết. Mọi số mới: `code/results/paper_numbers.md` (script 50).*

# Is It the Encoder or the Ensemble? A Fair Control for Encoder Complementarity in Speech Emotion Recognition

*Ghi chú: Interspeech 2027, regular paper: 4 trang nội dung, 2 cột, + tối đa 2 trang tài liệu tham khảo; template LaTeX kèm .bib; double-blind; bắt buộc mục "Generative AI Use Disclosure" trước References. Số THAI-SER 3 seed (42, 1, 2) đã điền ngày 06/12 từ `code/results/thaiser_equal_size.md` (script 52) và `thaiser_results.md` (script 48). Tiêu đề, hai lựa chọn: (a) "Is It the Encoder or the Ensemble? A Fair Control for Encoder Complementarity in Speech Emotion Recognition" (đang dùng); (b) "Encoder or Ensemble? Equal-Size Controls and Seed Variance When Combining Speech Emotion Encoders on Vietnamese and Thai". **Hình 1 phải vẽ lại** theo câu chuyện mới: từng seed / từng cặp seed của ba đại lượng (ghép khác encoder − 1 lần chạy vi; 2 lần chạy vi − 1 lần chạy; ghép khác encoder − 2 lần chạy vi), kèm KTC; thêm THAI-SER khi đủ seed. Nguồn của từng số: comment HTML cuối file. Trước khi nộp, nhóm tự viết lại theo giọng của mình.*

---

## Abstract

Speech emotion recognition (SER) systems often combine an emotion-oriented encoder with a general self-supervised one and report a gain over the best single model. We ask how much of that gain any two-model ensemble would give. On Vietnamese (ViSEC, 147 speakers, speaker-independent cross-validation, five seeds), averaging ExHuBERT and a Vietnamese wav2vec 2.0 beats the stronger encoder in every seed, by 1.3 unweighted-accuracy (UA) points on average. Two runs of the wav2vec 2.0 gain 0.9 points, and the equal-size comparison cannot separate the two ensembles: +0.3 points [−0.4, +2.1], an interval containing both zero and the whole gain. A same-encoder control fixed in advance passed its rule (+1.0 [+0.4, +2.4]), but its reference, each pair's better member, is biased, since the better of two runs is the luckier one; we relate the two controls exactly. Over three seeds, fusion, stacking, routing and speaker normalisation do not beat averaging. With one seed, 10–11 of 35 verdicts differ from five seeds under the same criterion. On Thai (THAI-SER), session-grouped folds, including the benchmark's, leave improvised speech predictable from its role without audio (UA 0.935); on a split that also separates situations, single encoders reach 0.92 UA, and over three seeds averaging them is indistinguishable from two runs of the stronger one (+0.1 points [−0.4, +0.7]).

## 1. Introduction

Labelled emotional speech is scarce outside English, so SER builds on pretrained encoders: emotion-oriented models fine-tuned on multi-corpus emotion collections, such as ExHuBERT [1], and general self-supervised (SSL) models, such as wav2vec 2.0 [2], sometimes pretrained in the target language [3]. Combining encoders is reported to improve SER [4, 5, 7], and the gain over the best single model is read as evidence that the encoders carry complementary information.

That reading skips a confound. Averaging two independently trained runs of the *same* network also beats a single run [13] *[TODO [13]]*, so a gain over the best single model mixes encoder-specific information with the generic benefit of ensembling. Moreover, the best of several runs overestimates a typical run *[TODO: trích dẫn cho thiên lệch chọn best-of-n]*; we measure what this does to the usual comparison in SER. With few speakers, the variance between training runs can also match a one-to-two-point effect [8, 9], and a speaker-bootstrap interval for one trained model does not reveal it.

We re-examine ExHuBERT combined with wav2vec 2.0 base under speaker-independent cross-validation with several seeds, on Vietnamese and Thai. We propose no combination method. Contributions:
1. On ViSEC, averaging ExHuBERT with a Vietnamese wav2vec 2.0 beats the stronger encoder in every seed (+0.013), but two runs of the stronger encoder gain +0.009, and the equal-size comparison cannot tell the two ensembles apart (D = +0.003 [−0.004, +0.021]). Over three seeds, more complex combiners do not beat averaging.
2. The usual reference, an ensemble's better member, favours cross-encoder pairs. Our pre-registered control used it and passed its rule; we report it as fixed, relate it exactly to the equal-size comparison (Eq. 4) and recommend the latter.
3. With one seed, verdicts on gains of this size change with the seed; we count how often, with the same criterion for one and five seeds.
4. On THAI-SER, session-grouped folds, including the corpus paper's, leave improvised recordings predictable from their role; we give a split that separates situations too.

## 2. Related work

*Multi-encoder SER.* Wang et al. [4] fuse pretrained representations with multi-gating on randomly split corpora and compare with earlier published results; PARROT [5] fuses a Mamba-based and a Transformer-based SSL encoder, gaining about 3.8 points over the best single encoder on CREMA-D but none on MESD, against concatenation only; Wu et al. [6] ensemble SSL models; Atmaja and Sasou [7] average nine feature extractors, including an emotion-tuned wav2vec 2.0, under speaker-independent evaluation, scoring emotion-share regression by Spearman correlation. None of [4, 5, 7] controls for same-encoder ensembling or reports variance across training runs. *[TODO: một câu về Wu et al. [6] sau khi đọc PDF; chỉ thêm [6] vào câu trên nếu PDF xác nhận.]*

*Corpora.* ViSEC [10] is the largest public Vietnamese SER corpus; its original evaluation splits utterances randomly, so speakers overlap between training and test. THAI-SER [11] has 200 actors in 100 sessions, 80 of them in a studio, with session-grouped benchmark folds. Neither is among the 37 corpora ExHuBERT was fine-tuned on, which include CREMA-D, RAVDESS, IEMOCAP and ESD (list in the supplementary material on the model's Hugging Face page [1]).

## 3. Experimental setup

### 3.1 Data and folds

**ViSEC** [10]: 5,280 utterances (3.2 h), 147 speakers, four classes (angry 1,466, happy 1,228, neutral 1,507, sad 1,079). One speaker contributes 2,217 utterances (42% of the data, 58% of the angry class); 35 speakers have a single class. Five speaker-grouped folds (stratified group k-fold) put the dominant speaker alone in fold 0 (42% of utterances); folds 1–4 hold about 14.5% each. In each fold, 15% of the training speakers, drawn with the seed, are held out as validation.

**THAI-SER** [11]: following the corpus benchmark, the 80 studio sessions (160 actors, two per session), the listeners' majority label with agreement ≥ 0.71, and four emotions: 8,375 utterances (neutral 3,339, happy 2,185, angry 1,588, sad 1,263). They are *scripted* (3,796; three sentences, each read with every emotion) or *improvised* (4,579; 15 situations with two roles each, repeated across sessions).

*Content leakage.* The scripted text barely predicts the label (no-audio sentence baseline, corrected for class frequency: UA 0.31), but an improvised role nearly fixes it: on the corpus paper's eight session-grouped folds, the training-set majority label of the role gives pooled UA 0.935 on improvised test utterances without audio (situation alone: 0.770). Improvised-part results under that protocol can partly reflect content; we did not measure this for published numbers. The leak does not explain why our linear probes on frozen embeddings exceed the corpus baseline (0.626 [11]; ExHuBERT probe on scripted utterances alone: 0.894): that baseline is a CNN-LSTM on filterbanks, our encoders are pretrained, which we take, untested, as the reason. We ran the check because of those probe scores and changed the split after it, before any fine-tuning.

*Our split.* Five session-grouped folds; the 15 situations are divided into five parts using labels and metadata only. Fold k tests on the scripted and part-k improvised utterances of session group k and trains on the scripted and other-part improvised utterances of the other sessions. Test and training share no actor, session or situation, and the role and situation baselines fall to 0.250. An improvised utterance is tested only if its situation's part matches its session group, so the test union (4,735 utterances) holds 939 of the 4,579 improvised utterances and is 80% scripted. Data selection, split, encoders, recipe, seeds and decision rules (carried over from ViSEC, not retuned; no validation set) were fixed before any fine-tuning run, and pipeline checks fixed in advance passed (probes 0.808 and 0.841 ≥ 0.50; shuffled labels 0.251 and 0.250).

### 3.2 Encoders and fine-tuning

**ExHuBERT** [1] extends HuBERT-large [12] with 24 Transformer blocks fine-tuned on emotion corpora; we train the extension blocks, the projector and a new four-class head. The partner is **wav2vec 2.0 base** [2]: on ViSEC, `nguyenvulebinh/wav2vec2-base-vi` (about 13k h of Vietnamese) [3] and, as a secondary partner, the English `facebook/wav2vec2-base`; on THAI-SER, the English model only, since no Thai base-size SSL checkpoint is available. All its Transformer layers and a linear head on the mean-pooled last layer are trained; both feature encoders stay frozen. The two are not fine-tuned to the same extent, so encoder differences are not attributed to pretraining alone.

Shared recipe: random 3 s training crops, class-weighted cross-entropy, AdamW with a one-cycle schedule, learning rates 2·10⁻⁵ (encoder) and 10⁻³ (head), batch 8, 4 epochs (ExHuBERT) and 9 (wav2vec 2.0), last epoch kept. Epoch counts were chosen on ViSEC fold-1 validation with seed 42, while fold-1 test accuracy was visible. Pooling uses real frames only (attention mask for ExHuBERT; unpadded passes for wav2vec 2.0, whose group normalisation includes padding in its statistics); on ViSEC we also run the original padded pooling.

### 3.3 Combinations and quantities

Let U(·) be pooled UA, A_s and B_s the runs of ExHuBERT and of the stronger partner with seed s, and X ⊕ Y the equal-weight average of two runs' class probabilities. The gains over the better member are

(1) g_cross(s) = U(A_s ⊕ B_s) − max{U(A_s), U(B_s)},  g_same(E; s, t) = U(E_s ⊕ E_t) − max{U(E_s), U(E_t)},

for each encoder E and seed pair s < t; ḡ_same(E) is their mean over pairs. **Pre-registered control.** Before seeds 3 and 4 of ViSEC were analysed and before any THAI-SER run, but after three ViSEC seeds had been seen, we fixed

(2) Δ = mean_s g_cross(s) − mean_{E, s<t} g_same(E; s, t),

with E ranging over both encoders (20 pairs), and the rule: cross-encoder averaging "adds more than same-encoder ensembling" only if Δ > 0 on every view and its all-data interval lies above zero. By then the fold-0 logs (42% of the utterances) of seeds 3 and 4 had printed UA, though nothing had been computed from them: advance fixing protects at most two of five seeds, and those only partly. **Equal-size control (post hoc),** defined after that analysis:

(3) D = mean_s U(A_s ⊕ B_s) − mean_{s<t} U(B_s ⊕ B_t).

If B is the better member in every seed (on ViSEC, in every seed and view), the definitions give exactly

(4) Δ = D + b_B − ½[ḡ_same(A) − ḡ_same(B)],  b_B = mean_{s<t} max{U(B_s), U(B_t)} − mean_s U(B_s) ≥ 0.

The cross-encoder gain is measured against a typical run of B, the same-encoder gain against the luckier of two; b_B is that difference, and Δ exceeds D by b_B less half the difference of the same-encoder gains. D answers a practical question, whether a run of a different encoder is worth more than another run of the stronger one; it does not test whether the other encoder carries information of its own. Since A_s and B_s share validation speakers while two seeds do not (Sec. 3.4), we also report D and Δ with A and B from different seeds (20 pairs).

**Other combiners (ViSEC, seeds 42, 1, 2).** An MLP on the z-scored concatenation of the pooled vectors the fine-tuned heads receive (feature fusion), compared with single-encoder heads trained identically (*matched heads*); heads are trained in-sample on the training folds' embeddings, or only on validation speakers. We also test cross-fitted weighted log-probability averaging, stacking, a router on disagreements, and per-speaker centring of log-probabilities or embeddings (without labels).

### 3.4 Evaluation

The metric is UA pooled over out-of-fold predictions; comparisons are differences on the same utterances. ViSEC has three views: all data, without the dominant speaker, and the folds not used for configuration (0, 2, 3, 4); THAI-SER decisions use the full test union. Brackets give 95% intervals from a paired speaker bootstrap (1,000 resamples, the same resamples for every system) that recomputes every quantity, including the better member, on each resample; they measure speaker sampling for fixed trained models and fixed folds, not retraining. A seed changes head initialisation, crops, batch order and, on ViSEC, the validation speakers withheld from training. "A improves over B" means positive in every seed on every view: a consistency criterion, not a significance test. With three seeds (†), a null difference with symmetric sign passes it with probability 1/8 per view.

## 4. Results

**Table 1.** Pooled UA, mean ± SD over seeds (ViSEC: 5 seeds; † seeds 42, 1, 2) or over seed pairs (‡: 10 pairs; 3 pairs if †). THAI-SER: seeds 42, 1, 2 (3 seed pairs for ‡).

| System | ViSEC all | ViSEC w/o spk 0 | THAI-SER |
|---|---|---|---|
| ExHuBERT (A) | 0.576 ± 0.004 | 0.617 ± 0.006 | 0.925 ± 0.004 |
| wav2vec 2.0, Vietnamese (B) | 0.596 ± 0.014 | 0.629 ± 0.009 | – |
| wav2vec 2.0, English (EN)† | 0.544 ± 0.007 | 0.601 ± 0.011 | 0.920 ± 0.004 |
| A ⊕ B | **0.609 ± 0.008** | **0.648 ± 0.006** | – |
| B ⊕ B‡ | 0.605 ± 0.008 | 0.639 ± 0.004 | – |
| A ⊕ A‡ | 0.582 ± 0.003 | 0.623 ± 0.006 | 0.927 ± 0.001 |
| A ⊕ EN† | 0.588 ± 0.005 | 0.640 ± 0.001 | **0.928 ± 0.001** |
| EN ⊕ EN†‡ | 0.560 ± 0.005 | 0.614 ± 0.005 | 0.921 ± 0.001 |
| Feature fusion A + B† | 0.602 ± 0.017 | 0.643 ± 0.010 | – |

**Table 2.** ViSEC differences in pooled UA, mean over seeds or seed pairs [95% speaker-bootstrap interval; rows with a better member re-pick it on each resample]. † seeds 42, 1, 2; ∗ post hoc.

| Comparison | All data | W/o speaker 0 |
|---|---|---|
| A ⊕ B − better member (Eq. 1; per seed +0.003 / +0.016 / +0.022 / +0.011 / +0.011) | +0.013 [+0.005, +0.025] | +0.019 [+0.008, +0.027] |
| B ⊕ B − B | +0.009 [+0.007, +0.012] | +0.009 [+0.006, +0.013] |
| D = A ⊕ B − B ⊕ B (Eq. 3) ∗ | +0.003 [−0.004, +0.021] | +0.010 [−0.001, +0.022] |
| D, A and B from different seeds ∗ | +0.005 [−0.003, +0.022] | +0.012 [+0.000, +0.025] |
| Δ, pre-registered (Eq. 2) | +0.010 [+0.004, +0.024] | +0.016 [+0.007, +0.025] |
| b_B (Eq. 4) ∗ | +0.009 [+0.004, +0.011] | +0.006 [+0.003, +0.010] |
| Δ_en (Eq. 2, English partner)† ∗ | +0.005 [−0.008, +0.026] | +0.020 [+0.005, +0.029] |
| D_en = A ⊕ EN − A ⊕ A† ∗ | +0.007 [−0.006, +0.030] | +0.018 [+0.001, +0.034] |

### 4.1 Is it the encoder or the ensemble?

The Vietnamese wav2vec 2.0 is the stronger encoder (+0.020 over ExHuBERT, positive in every seed on every view), hence the better member of every cross-encoder pair. Averaging it with ExHuBERT improves over it in every seed on every view (Table 2; +0.014 on folds 0, 2, 3, 4), which a single-model comparison would read as complementarity. But two runs of the Vietnamese model gain +0.009 over one run, with a tight interval, and the equal-size comparison cannot tell the two ensembles apart: D = +0.003 (+0.0035 to four decimals) [−0.004, +0.021] on all data, +0.005 [−0.001, +0.020] on folds 0, 2, 3, 4. The interval contains both zero and the whole +0.013 gain. Without the dominant speaker D is larger (+0.010); with members from different seeds its interval just clears zero there and on folds 0, 2, 3, 4 (+0.012 [+0.000, +0.025]; +0.006 [+0.000, +0.023]), but not on all data.

### 4.2 Why the pre-registered control passed

By its fixed rule, the pre-registered control concludes that cross-encoder averaging adds more than same-encoder ensembling: Δ is positive on all views (+0.012 on folds 0, 2, 3, 4) and its all-data interval lies above zero. We report this verdict as fixed. Eq. (4) shows why it disagrees with D: on all data, +0.010 = +0.003 + 0.009 − ½(0.004 − 0.000). The better of two Vietnamese runs exceeds a typical run by b_B = +0.009 because this encoder's UA varies strongly with the seed (SD 0.014; 0.577–0.611); for ExHuBERT, b_A = +0.002. Against the luckier run, two Vietnamese runs appear to gain +0.000 (ExHuBERT +0.004), while the cross-encoder ensemble keeps its +0.013. Pairing cross-encoder runs from different seeds does not change this (Δ = +0.012 [+0.005, +0.025]). Any "ensemble minus best member" comparison has this asymmetry when one side's reference is chosen among several runs.

### 4.3 English partner (ViSEC, seeds 42, 1, 2)

With the English wav2vec 2.0, ExHuBERT is the better member. Averaging the two gains +0.012 over ExHuBERT in each seed; two English runs gain as much over their better member (+0.012; +0.016 over one run). Δ_en (Eq. 2 with 3 ExHuBERT and 3 English pairs) does not meet the rule, applied post hoc, and the all-data interval of D_en, against two ExHuBERT runs, contains zero (Table 2; both +0.001 on folds 0, 2, 3, 4); as with the Vietnamese partner, only the view without the dominant speaker leans positive. Over these seeds the Vietnamese model exceeds the English one by +0.048 alone and +0.018 after averaging with ExHuBERT; as the English model is the weakest and its runs disagree most (26–30% of utterances vs 17.5–21.8% for the other encoders), we do not attribute this to pretraining language.

### 4.4 What a single seed would have concluded∗

We count how often one seed's verdict differs from five seeds' for the seven ViSEC comparisons with five seeds: unpadded vs padded pooling for ExHuBERT, for the Vietnamese model and for their ensemble; padded and unpadded ensemble vs the stronger member; unpadded ensemble vs the weaker member; Vietnamese model vs ExHuBERT (35 seed-comparison cases). Each criterion is applied identically to one and five seeds. *Sign:* "+" if the difference is positive on every view (one seed: its three views; five seeds: all 15 values), "−" if negative on every view, otherwise mixed. *Interval:* whether the all-data interval (of one seed's difference, or of the five-seed mean) lies above zero, below it or contains it. By sign, 11 of 35 differ (seeds 42, 1, 2, 3, 4: 3, 3, 0, 3, 2), all pooling comparisons that one seed shows as consistent gains and five seeds as mixed (Vietnamese model, seed 42: +0.018 [+0.006, +0.031]; over seeds +0.006 ± 0.011, negative in one). By interval, 10 of 35 differ (4, 0, 1, 4, 1): in seven, one seed's interval contains zero where the five-seed interval does not; in three, the reverse. The two five-seed criteria themselves disagree twice: unpadded pooling for ExHuBERT (interval above zero, signs mixed) and the Vietnamese model vs ExHuBERT (positive everywhere, interval [−0.002, +0.031]). Seed 42, used to choose the recipe, is not an outlier under either criterion. *[Hình 1: vẽ lại theo ghi chú đầu file.]*

### 4.5 Other combiners (ViSEC, seeds 42, 1, 2)†

Feature fusion improves over a matched head on the stronger encoder (+0.012 ± 0.004 in-sample; +0.013 ± 0.006 validation-trained), while retraining a head alone changes nothing (−0.002 ± 0.009). It does not improve on averaging the same checkpoints: −0.004 ± 0.011 in-sample, positive in one seed of three. Validation-trained fusion is lower (−0.021 ± 0.002), but so is a validation-trained single head against the original one (−0.021 ± 0.004): the deficit comes from training heads on few speakers, not from fusion. Cross-fitted weighted averaging gains +0.004 over averaging, not consistently, recovering at most 8% (accuracy) of the gap to an oracle that picks the correct encoder; stacking (−0.003) and the router (−0.004) do not help. Per-speaker centring lowers UA: centred probabilities by 0.071 against averaging, fusion on centred embeddings by 0.043 against uncentred fusion, plausibly because ViSEC's label distribution differs strongly between speakers.

### 4.6 THAI-SER

On the content-disjoint split, over seeds 42, 1 and 2, ExHuBERT reaches UA 0.925 ± 0.004, the English wav2vec 2.0 0.920 ± 0.004 and their average 0.928 ± 0.001; averaging beats the better single run by +0.005, +0.006 and −0.000 (mean +0.003 [−0.001, +0.007]). THAI-SER tests only the English pair. Before seeds 1 and 2 were run, we fixed the equal-size comparison D_TH (Eq. 3 with B replaced by the encoder M of higher mean UA) and its rule: cross-encoder averaging beats two runs of M only if D_TH > 0 with its interval above zero, otherwise "not distinguishable"; Δ is reported as fixed. M is ExHuBERT (0.925 vs 0.920). Two ExHuBERT runs gain +0.002 [+0.000, +0.004] over one, and D_TH = +0.001 [−0.004, +0.007]: not distinguishable. Against two runs of the weaker encoder the cross-encoder average is ahead (+0.007 [+0.002, +0.011]). Δ is +0.004 [−0.000, +0.008], so the pre-registered rule is not met either. Scores are near a ceiling: 80% of the test union is scripted, acted speech with high agreement, and ExHuBERT's UA rises with agreement (0.71–0.8 vs 0.9–1), from 0.889 to 0.980 on scripted and from 0.790 to 0.851 on the 939 improvised utterances; a duration-only baseline reaches 0.379. Little room is left for a combination gain.

## 5. Discussion and limitations

On ViSEC, the evidence for an encoder-specific benefit is weaker than the usual comparison suggests: a second run of the stronger encoder gives 0.9 points, and the equal-size comparison (−0.4 to +2.1 points) contains both no benefit and the whole 1.3-point gain. This does not mean ExHuBERT carries no information of its own: its errors overlap less with the Vietnamese model's than two Vietnamese runs' errors do (disagreement 34% vs 19% of utterances; correlation of error indicators 0.46 vs 0.70), but averaging does not turn this into a measurably larger gain. Averaging with ExHuBERT changes the stronger encoder's answer on 952–1,010 utterances per seed, correcting 389–439 and breaking 321–375: a small difference of large flows. Equal-size ensembles of the stronger encoder are a cheap control: a multi-seed study already has the runs, and no reference is chosen among them.

Limitations. D, the main contrast, was defined after the pre-registered analysis, and advance fixing covers at most two of five ViSEC seeds (Sec. 3.3). Ten seed pairs from five seeds are not independent. THAI-SER has three seeds and is near ceiling. We study one emotion-oriented encoder and one partner architecture.

## 6. Conclusion

Averaging an emotion-oriented and a Vietnamese SSL encoder beat the stronger one in every seed, but two runs of the stronger encoder gained 0.9 points and an equal-size comparison could not separate the ensembles; on Thai, over three seeds, it could not either. Small ensemble gains should be checked against equal-size same-encoder ensembles over several seeds. THAI-SER's session-grouped folds leak content in improvised speech.

## Generative AI Use Disclosure

*[Bắt buộc, đặt trước References. Nhóm tự viết, khai báo đúng việc đã dùng AI (ví dụ: hỗ trợ viết code phân tích, soạn bản nháp, rà soát), và khẳng định các tác giả chịu trách nhiệm toàn bộ nội dung.]*

## References (kiểm tra lại từng mục; chuyển sang .bib)

[1] S. Amiriparian, F. Packań, M. Gerczuk, B. W. Schuller, "ExHuBERT: Enhancing HuBERT through block extension and fine-tuning on 37 emotion datasets," in *Proc. Interspeech*, 2024, pp. 2635–2639, doi: 10.21437/Interspeech.2024-280. Corpus list: supplementary material on the Hugging Face model card `amiriparian/ExHuBERT`.
[2] A. Baevski, Y. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," in *Proc. NeurIPS*, 2020.
[3] Nguyen Vu Le Binh, "wav2vec2-base-vi," Hugging Face model card. *[TODO: cách trích dẫn tác giả đề nghị.]*
[4] Z. Wang, Q. Meng, H. Lan, X. Zhang, K. Guo, A. Gupta, "Multilingual speech emotion recognition with multi-gating mechanism and neural architecture search," arXiv:2211.08237, 2022. *[TODO: kiểm tra venue.]*
[5] O. C. Phukan et al., "PARROT: Synergizing Mamba and attention-based SSL pre-trained models via parallel branch Hadamard optimal transport for speech emotion recognition," in *Proc. Interspeech*, 2025, pp. 4468–4472, doi: 10.21437/Interspeech.2025-2233.
[6] Y. Wu, P. Yue, C. Cheng, T. Li, "Investigation of ensemble of self-supervised models for speech emotion recognition," in *Proc. APSIPA ASC*, 2023, pp. 988–995.
[7] B. T. Atmaja, A. Sasou, "Ensembling multilingual pre-trained models for predicting multi-label regression emotion share from speech," in *Proc. APSIPA ASC*, 2023, pp. 1026–1029, doi: 10.1109/APSIPAASC58517.2023.10317109.
[8] J. Dodge et al., "Fine-tuning pretrained language models: Weight initializations, data orders, and early stopping," arXiv:2002.06305, 2020.
[9] X. Bouthillier et al., "Accounting for variance in machine learning benchmarks," in *Proc. MLSys*, 2021.
[10] ViSEC, in *Proc. ICASSP*, 2024. Candidate doi: 10.1109/ICASSP48485.2024.10448373 *[cần xác minh; TODO: tên bài, tác giả.]*
[11] J. Wongpithayadisai, C. Chaksangchaichot, et al., "THAI Speech Emotion Recognition (THAI-SER) corpus," arXiv:2507.09618, 2025.
[12] W.-N. Hsu et al., "HuBERT: Self-supervised speech representation learning by masked prediction of hidden units," *IEEE/ACM TASLP*, vol. 29, pp. 3451–3460, 2021.
[13] *[TODO: trích dẫn cho "ensemble nhiều lần chạy của cùng mạng là chuẩn quen thuộc" (ví dụ bài deep ensembles); repo chưa có trích dẫn hợp lệ, nhóm tự tìm và kiểm, không điền theo trí nhớ.]*

<!--
Nguồn số (đường dẫn trong code/results/ trừ khi ghi khác). Ký hiệu file: A = ExHuBERT = B1, B = wav2vec2-vi = B2, A ⊕ B = B3, English = EN, A ⊕ EN = B3-en, feature fusion = B4. "PN §k" = paper_numbers.md mục k (script 50_paper_numbers.py, cùng mẫu bootstrap với script 47 và 49; các số trùng đã assert khớp).
- Abstract / §1 / Bảng 2 dòng 1–4 / §4.1 / §5: PN §2. A⊕B − better member (TB g_cross, chọn lại model tốt hơn mỗi lần lấy mẫu) +0.0127 [+0.0048, +0.0253] toàn bộ, +0.0191 [+0.0084, +0.0266] bỏ spk 0, +0.0137 fold 0234 (= delta_5seeds.md §1); với B cố định KTC [+0.0049, +0.0289] (ensemble_vs_ensemble.md). B⊕B − B +0.0092 [+0.0067, +0.0118], +0.0092 [+0.0056, +0.0128]. D +0.00347 [−0.0043, +0.0205] (3 chữ số: +0.003; 4 chữ số: +0.0035), +0.0099 [−0.0014, +0.0224], fold 0234 +0.0047 [−0.0013, +0.0204]; D khác seed +0.0052 [−0.0027, +0.0223], +0.0120 [+0.0004, +0.0247], fold 0234 +0.0063 [+0.0001, +0.0225] (PN §2 = ensemble_vs_ensemble.md). Từng seed g_cross và "dương mọi seed mọi góc nhìn": PN §2 dòng dưới bảng, delta_5seeds.md §1.
- Eq. 4 và §4.2: PN §3 (đẳng thức đúng tới 1e−12 ở cả ba góc nhìn vì B tốt hơn A ở mọi seed mọi góc nhìn): toàn bộ Δ +0.0104 = D +0.0035 + b_B +0.0088 − ½(ḡ_same(A) +0.0041 − ḡ_same(B) +0.0004). b_A +0.0022 (5 seed). Bảng 2 dòng b_B: PN §2 (+0.0088 [+0.0038, +0.0110]; bỏ spk 0 +0.0056 [+0.0031, +0.0097]); b_E ≥ 0 theo định nghĩa nên KTC luôn dương. SD của B 0.014 và UA từng seed 0.577–0.611: PN §1. B − A +0.020, dương mọi seed mọi góc nhìn: step5_seed_pairs_s42-1-2-3-4.csv (beats=True); KTC TB 5 seed [−0.002, +0.031]: PN §2.
- Δ, Δ khác seed (+0.012 [+0.005, +0.025]), Δ fold 0234 (+0.012): delta_5seeds.md §1–2 và PN §2. Quy tắc: paper/PLAN_C.md, "Quy tắc báo cáo đối chứng…" (gồm ghi nhận log fold 0 seed 3, 4). Phát hiện thiên lệch: PLAN_C.md, "Phát hiện sau review Draft 5".
- Bảng 1 ViSEC: PN §1 (mọi dòng, kể cả SD; A, B khớp step5_seed_systems_s42-1-2-3-4.csv). Feature fusion†: step5_fusion_seed_systems.csv (train, B4: 0.602 ± 0.017; 0.643 ± 0.010).
- §4.3 English: PN §2 (TB g_cross(A, EN) +0.0122; từng seed +0.012; ḡ_same(EN) +0.0115; EN⊕EN − EN +0.0161; Δ_en +0.0054 [−0.0078, +0.0262], +0.0201 [+0.0051, +0.0293], fold 0234 +0.0012; D_en +0.0068 [−0.0063, +0.0297], +0.0178 [+0.0009, +0.0343], fold 0234 +0.0012; B − EN +0.0485; A⊕B − A⊕EN +0.0175); đẳng thức Δ_en = D_en + b_A − ½[ḡ_same(EN) − ḡ_same(A)]: PN §3. Bất đồng: PN §4 (B 17.5–20.4%, A 18.2–21.8%, EN 26.2–29.7%).
- §4.4: PN §5 (7 dòng của step5_seed_pairs_s42-1-2-3-4.csv; tiêu chí dấu 11/35: 3/3/0/3/2; tiêu chí KTC 10/35: 4/0/1/4/1; danh sách từng seed trong PN §5; cách đếm của Draft 6 — KTC một seed so với dấu 5 seed — cho lại 12/35, seed 42 4/7). B2 − B0' seed 42 +0.018 [+0.006, +0.031], TB +0.006 ± 0.011, dương 4/5: step5_seed_pairs_s42-1-2-3-4.csv. KTC TB 5 seed của B2 − B1 [−0.002, +0.031] và B1 − B0 +0.012 [+0.002, +0.019]: PN §5.
- §5: bất đồng 34% (A vs B cùng seed 0.338–0.357) vs 19% (hai lần chạy B, TB 0.190), phi 0.459 vs 0.699: PN §4. Câu bị đổi: 952–1,010, sửa đúng 389–439, làm sai 321–375 (5 seed): PN §4 (thay số 3 seed của PROPOSAL §5.7). "0.9 points" = B⊕B − B.
- §4.5: PN §7 (chép từ step5_fusion_seed_pairs.csv và pilot_ab_pairs.csv): B4 − H-vi train +0.012 ± 0.004, val +0.013 ± 0.006; H-vi − B2r train −0.002 ± 0.009; B4 − B3r train −0.004 ± 0.011 (dương 1/3 seed trên toàn bộ), val −0.021 ± 0.002 (0/3 ở cả ba góc nhìn); H-vi − B2r val −0.021 ± 0.004 (0/3); A1 +0.004, A2 −0.003, A3 −0.004; B3-sn − B3 −0.071 (mức xác suất, so với averaging); B4-sn − B4 −0.043 (mức embedding, so với fusion không chuẩn hoá). 8% oracle tính theo accuracy (A1 2–8%): paper/PILOT_AB.md. A1 dương 3/3 seed trên toàn bộ nhưng seed 42 bỏ spk 0 −0.0005, nên "not consistently".
- ViSEC dữ liệu (3.18 giờ từ data/manifest.csv; 42.0% speaker 0; 58.3% câu angry; 35 người nói một lớp; fold 0 = chỉ speaker 0 = 41.99%; fold 1–4 14.45–14.62%): PN §6.
- THAI-SER 3 seed (Bảng 1 cột THAI-SER, §4.6, câu cuối Abstract, Kết luận): mean ± SD từ file preds đã gộp (45); g_cross từng seed +0.0045/+0.0057/−0.0003 (48, `thaiser_results.md`); M, D_TH = +0.0012 [−0.0035, +0.0067], A⊕A − A = +0.0021 [+0.0002, +0.0040], cross − EN⊕EN = +0.0066 [+0.0018, +0.0112], g_cross TB +0.0033 [−0.0010, +0.0065], Δ = +0.0040 [−0.0005, +0.0076]: script 52, `thaiser_equal_size.md`/`.csv`.
- THAI-SER: 200 diễn viên / 100 session và 160 diễn viên / 80 session studio, 8.375 câu và phân bố lớp: paper/PLAN_C.md (protocol bước 1). Baseline kịch bản có hiệu chỉnh tần suất lớp 0.31 (0.309 trên 8 fold của paper, 0.313 trên cách chia của nhóm; nhãn đa số 0.250): PN §6. Test 4.735 câu, 3.796 kịch bản (80.2%), 939/4.579 câu ứng tác: PN §6. Lộ nội dung (0.935, 0.770; cách chia mới 0.250; probe ExHuBERT kịch bản 0.894): thaiser_leakage.md. Probe 0.808 / 0.841, xáo nhãn 0.251 / 0.250: thaiser_probe_summary.csv. Seed 42 (0.923 / 0.918 / 0.927, +0.005 [−0.001, +0.009], kịch bản / ứng tác, theo độ đồng thuận, thời lượng 0.379): thaiser_results.md. Quy tắc D_TH: PLAN_C.md, "Phép so bản ghép cùng cỡ cho THAI-SER, chốt 29/11". Mốc 0.626 (CNN-LSTM trên filterbank, 4 lớp): paper THAI-SER [11] theo PLAN_C (kiểm lại trong PDF).
- §2: PARROT CREMA-D 73.68 vs model đơn tốt nhất 69.91 (+3.8), MESD không fusion nào hơn MMS; Atmaja: Spearman; Wang: so với kết quả đã công bố: paper/related_work_notes.md.
- Tiến trình (không cần đưa vào bài): bản kiểm lộ nội dung đầu tiên đọc nhãn từ tên file và kết luận sai về phần kịch bản; đã đính chính trước khi chốt cách chia (PLAN_C, "Đính chính").
-->
