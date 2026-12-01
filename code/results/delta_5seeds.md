# Đại lượng Δ của PLAN_C trên ViSEC, 5 seed

Nguồn: [47_delta.py](../scripts/47_delta.py). Quy tắc: kế hoạch đối chứng của nhóm (PLAN_C), mục "Quy tắc báo cáo đối chứng 'ensemble cùng encoder'" (chốt 29/11, trước khi phân tích seed 3, 4), cài đúng như ghi. File: `exhubert_finetune_pool_masked_mean_last[_seed<s>]_preds.csv` và `w2v2_vi_finetune_pool_masked_mean_last[_seed<s>]_preds.csv`, seed 42, 1, 2, 3, 4, ghép theo `idx`. Mức tăng = UA gộp của trung bình xác suất (trọng số bằng nhau) − UA gộp của model tốt hơn trong cặp, trên đúng tập câu của góc nhìn. KTC 95%: bootstrap ghép cặp theo người nói, 1.000 lần, `default_rng(0)`, người nói theo `np.unique`, một rng lần lượt cho ba góc nhìn (như `29_seeds_compare.py`); mỗi lần lấy mẫu tính lại mọi mức tăng (chọn lại model tốt hơn) rồi mới tính Δ. KTC đo độ bất định do chọn người nói, không đo độ bất định do train lại.

## 1. Đại lượng chính

| Góc nhìn | TB g_cross (5 seed) | TB g_same (20 cặp) | Δ [KTC 95%] |
|---|---|---|---|
| toàn bộ | +0,013 [+0,005; +0,025] | +0,002 [−0,000; +0,004] | +0,010 [+0,004; +0,024] |
| bỏ speaker 0 | +0,019 [+0,008; +0,027] | +0,003 [−0,002; +0,005] | +0,016 [+0,007; +0,025] |
| fold 0, 2, 3, 4 | +0,014 [+0,007; +0,025] | +0,002 [−0,002; +0,004] | +0,012 [+0,007; +0,025] |

- Δ > 0 trên mọi góc nhìn: **có**; KTC 95% của Δ trên toàn bộ dữ liệu nằm trên 0: **có**.
- **Kết luận theo quy tắc: "khác encoder bổ sung hơn ensemble cùng encoder".**

### g_cross(s): ExHuBERT + wav2vec2-vi cùng seed

| Seed | toàn bộ | bỏ speaker 0 | fold 0, 2, 3, 4 |
|---|---|---|---|
| 42 | +0,003 [−0,010; +0,027] | +0,016 [−0,001; +0,029] | +0,005 [−0,008; +0,030] |
| 1 | +0,016 [+0,006; +0,029] | +0,021 [+0,007; +0,031] | +0,018 [+0,008; +0,031] |
| 2 | +0,022 [+0,012; +0,032] | +0,024 [+0,012; +0,035] | +0,023 [+0,012; +0,035] |
| 3 | +0,011 [+0,002; +0,026] | +0,016 [+0,002; +0,030] | +0,012 [+0,005; +0,026] |
| 4 | +0,011 [+0,001; +0,027] | +0,019 [+0,002; +0,030] | +0,010 [−0,001; +0,024] |

### Phân bố g_same (điểm ước lượng)

| Encoder | toàn bộ: TB (min / trung vị / max) | bỏ speaker 0: TB (min / trung vị / max) | fold 0, 2, 3, 4: TB (min / trung vị / max) |
|---|---|---|---|
| ExHuBERT (10 cặp) | +0,004 (−0,002 / +0,004 / +0,011) | +0,002 (−0,003 / +0,002 / +0,007) | +0,004 (−0,002 / +0,004 / +0,011) |
| wav2vec2-vi (10 cặp) | +0,000 (−0,013 / +0,000 / +0,008) | +0,004 (−0,003 / +0,003 / +0,011) | −0,000 (−0,014 / +0,000 / +0,007) |
| cả hai (20 cặp) | +0,002 (−0,013 / +0,002 / +0,011) | +0,003 (−0,003 / +0,002 / +0,011) | +0,002 (−0,014 / +0,002 / +0,011) |

Từng cặp seed (toàn bộ / bỏ speaker 0 / fold 0, 2, 3, 4):

| Cặp seed | ExHuBERT | wav2vec2-vi |
|---|---|---|
| 42 + 1 | −0,002 / +0,002 / −0,002 | +0,001 / +0,006 / −0,002 |
| 42 + 2 | +0,004 / +0,001 / +0,003 | −0,013 / −0,003 / −0,014 |
| 42 + 3 | +0,001 / −0,003 / +0,002 | +0,005 / −0,000 / +0,004 |
| 42 + 4 | +0,001 / +0,001 / +0,002 | −0,002 / +0,003 / +0,000 |
| 1 + 2 | +0,004 / +0,003 / +0,005 | +0,008 / +0,011 / +0,007 |
| 1 + 3 | +0,001 / −0,003 / +0,001 | −0,000 / +0,002 / −0,002 |
| 1 + 4 | +0,006 / +0,007 / +0,005 | +0,002 / +0,009 / +0,001 |
| 2 + 3 | +0,006 / +0,002 / +0,004 | −0,001 / −0,000 / +0,001 |
| 2 + 4 | +0,009 / +0,004 / +0,008 | −0,003 / +0,001 / −0,002 |
| 3 + 4 | +0,011 / +0,006 / +0,011 | +0,008 / +0,008 / +0,007 |

## 2. Phân tích phụ (hậu kiểm, không thuộc quy tắc chốt trước)

Vì validation rút người nói theo seed, hai seed của cùng encoder train trên hai tập người nói khác nhau, còn ExHuBERT và wav2vec2-vi cùng seed train trên cùng một tập (`matched_control.md`). Ghép khác encoder **khác seed** (ExHuBERT seed s + wav2vec2-vi seed s', s ≠ s', 20 cặp) là phép so ngang hàng với g_same. Δ_matched = TB g_cross khác seed − TB g_same, cùng bootstrap. Phân tích này đặt ra sau khi thấy số 3 seed.

| Góc nhìn | TB g_cross khác seed (20 cặp) | min / trung vị / max | TB g_same (20 cặp) | Δ_matched [KTC 95%] |
|---|---|---|---|---|
| toàn bộ | +0,014 [+0,006; +0,026] | +0,002 / +0,014 / +0,028 | +0,002 [−0,000; +0,004] | +0,012 [+0,005; +0,025] |
| bỏ speaker 0 | +0,020 [+0,010; +0,028] | +0,011 / +0,019 / +0,033 | +0,003 [−0,002; +0,005] | +0,018 [+0,008; +0,026] |
| fold 0, 2, 3, 4 | +0,015 [+0,008; +0,026] | +0,001 / +0,014 / +0,027 | +0,002 [−0,002; +0,004] | +0,013 [+0,008; +0,025] |

## 3. Đối chứng phụ với wav2vec2-en (3 seed: 42, 1, 2; chỉ ước lượng điểm)

Theo PLAN_C (đối chứng phụ). File `w2v2_en_finetune_pool_masked_mean_last[_seed<s>]_preds.csv`.

| Đại lượng | toàn bộ | bỏ speaker 0 | fold 0, 2, 3, 4 |
|---|---|---|---|
| g_same(wav2vec2-en, 42, 1) | +0,015 | +0,004 | +0,011 |
| g_same(wav2vec2-en, 42, 2) | +0,006 | +0,011 | +0,003 |
| g_same(wav2vec2-en, 1, 2) | +0,014 | +0,003 | +0,014 |
| g_cross(ExHuBERT + wav2vec2-en, seed 42) | +0,012 | +0,018 | +0,005 |
| g_cross(ExHuBERT + wav2vec2-en, seed 1) | +0,012 | +0,025 | +0,006 |
| g_cross(ExHuBERT + wav2vec2-en, seed 2) | +0,012 | +0,030 | +0,010 |
| TB g_same(wav2vec2-en) | +0,012 | +0,006 | +0,009 |
| TB g_cross(ExHuBERT + wav2vec2-en) | +0,012 | +0,024 | +0,007 |
| Δ_en = TB g_cross(ExH + en) − TB g_same(ExH, en; 6 cặp) | +0,005 | +0,020 | +0,001 |

## 4. Phép kiểm khớp (assert trong script)

- g_cross(s) = B3 − model tốt hơn trong `step5_seed_pairs_s42-1-2-3-4.csv` ở cả 5 seed × 3 góc nhìn (chênh < 1e−9); ví dụ toàn bộ: seed 42 +0,003, seed 3 +0,011, seed 4 +0,011.
- Δ chỉ với seed 42, 1, 2: toàn bộ +0,013 [+0,005; +0,026], bỏ speaker 0 +0,017, fold 0, 2, 3, 4 +0,016, khớp `report_recheck.md` (+0,013 [+0,005; +0,026], +0,017, +0,016).
- 3 seed, ExHuBERT + wav2vec2-vi khác seed (6 cặp), toàn bộ: TB +0,014; g_same(wav2vec2-en) TB +0,012; g_cross(ExHuBERT + en) TB +0,012 (so với `matched_control.md`: +0,014, +0,012, +0,012).
- Các file preds khớp `idx`, nhãn, fold, speaker; cột `pred` = argmax xác suất ở mọi file.

CSV đủ số: `delta_5seeds.csv` (mọi mức tăng, mọi góc nhìn, điểm và KTC; đối chứng en không có KTC).
