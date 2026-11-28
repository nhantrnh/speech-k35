# Thử nghiệm A và B (CPU), ghi trước khi chạy, 28/11/2026

Mục tiêu: xem có cách nào khai thác được nhiều hơn tính bổ sung giữa ExHuBERT và wav2vec2-vi so với trung bình xác suất (B3). Hai model bất đồng ở 34% số câu; oracle (biết chọn model đúng) đạt accuracy 0,70–0,73, B3 chỉ khoảng 0,61 (PROPOSAL 5.7).

## Dữ liệu vào
- **A và B-a:** xác suất out-of-fold của B1 (ExHuBERT, `masked_mean`) và B2 (wav2vec2-vi, không đệm) trong `code/results/*_last[_seed<s>]_preds.csv`. Không cần GPU; seed 3, 4 tự vào khi có file.
- **B-b:** embedding trong `code/results/features/` (seed 42, 1, 2), như script 27.

## Các hệ thống
**A. Ghép tốt hơn trung bình xác suất.** Cross-fitting theo fold: bộ ghép dùng cho fold k chỉ được fit trên dự đoán out-of-fold của 4 fold còn lại (các fold không chung người nói), rồi áp lên fold k. Không dùng siêu tham số nào chọn trên fold k.
- **A1 trung bình có trọng số:** `w·log p_ex + (1−w)·log p_vi`, w ∈ {0; 0,1; …; 1}, chọn w theo UA gộp trên 4 fold còn lại.
- **A2 stacking:** LogisticRegression đa lớp (C = 1, `class_weight="balanced"`) trên 8 log-xác suất.
- **A3 router:** chỉ xét câu hai model bất đồng; LogisticRegression (C = 1, cân bằng lớp) đoán model nào đúng, từ: hai vector log-xác suất, xác suất lớn nhất, entropy, khoảng cách top-1 − top-2 của mỗi model, và log độ dài câu. Câu hai model đồng ý giữ nguyên đáp án.
- Báo cáo thêm: phần trăm khoảng cách oracle mà mỗi cách lấy lại được, `(acc − acc_B3) / (acc_oracle − acc_B3)`.

**B. Chuẩn hoá theo người nói** (transductive: cần mọi câu của người nói ở tập test, không dùng nhãn; ghi rõ trong paper).
- **B-a, mức xác suất:** với mỗi model, trừ trung bình log-xác suất của từng người nói, rồi lấy argmax (B1-sn, B2-sn) và trung bình hai model (B3-sn).
- **B-b, mức embedding:** trừ trung bình embedding của từng người nói (chỉ centering, không chia độ lệch chuẩn, vì nhiều người nói có ít câu), rồi train H-ex, H-vi, B4 y như script 27 (1 epoch, không chọn lại).
- Lưu ý trước: 35 người nói chỉ có một lớp; centering xoá phần lớn thông tin của họ, nên B có thể làm hại nhóm này. Báo cáo riêng UA của nhóm người nói một lớp và nhóm còn lại.

## Cách đánh giá và tiêu chí (chốt trước)
- Như PROPOSAL 3.6: UA gộp; chênh lệch so với **B3** (mốc chính) và B2; bootstrap theo người nói 1.000 lần, mỗi seed; 3 góc nhìn (toàn bộ, bỏ speaker 0, fold 0, 2, 3, 4); mean ± SD qua seed.
- **Thành kết quả chính của paper** chỉ khi: chênh lệch so với B3 **≥ +0,03 trung bình**, dương ở **mọi seed** trên **cả 3 góc nhìn**.
- Dương ở mọi seed nhưng < +0,03: kết quả phụ ("cải thiện nhỏ").
- Còn lại: kết quả âm, vẫn báo cáo ("khoảng cách oracle không khai thác được bằng các cách ghép phổ biến").
- Không thêm biến thể mới sau khi xem kết quả mà không ghi lại là hậu kiểm.

## Ghi chú môi trường
Máy mới (28/11): chạy lại script 27 cho seed 42 với torch 2.14.1 ra B4 lệch 1/5.280 dự đoán so với file đã commit (UA in ra 0,614 so với 0,613); B1r/B2r/B3r y hệt. Các so sánh B-b dùng đầu train lại trên máy mới cho cả hệ thống gốc và hệ thống chuẩn hoá.

## Kết quả (28/11, seed 42, 1, 2; script [33_pilot_ab.py](../code/scripts/33_pilot_ab.py), bảng `pilot_ab_*.csv`)

**Không hệ thống nào đạt tiêu chí.** Đầu H-vi, B4 train lại trong script cho cùng UA với script 27 (0,607 / 0,596 / 0,569 và 0,613 / 0,610 / 0,583).

| So với B3 (UA gộp) | Seed 42 / 1 / 2 | Mean | Kết luận theo tiêu chí |
|---|---|---|---|
| A1 trung bình có trọng số | +0,002 / +0,009 / +0,001 | +0,004 | dương ở toàn bộ dữ liệu nhưng âm 1 seed khi bỏ spk 0; không khác biệt |
| A2 stacking | +0,003 / −0,002 / −0,010 | −0,003 | không khác biệt |
| A3 router | +0,001 / −0,006 / −0,007 | −0,004 | không khác biệt |
| B3-sn (chuẩn hoá người nói, xác suất) | −0,072 / −0,070 / −0,070 | −0,071 | **kém hơn rõ** |
| B4-sn (chuẩn hoá người nói, embedding) | −0,042 / −0,045 / −0,054 | −0,047 | **kém hơn rõ** |

- **A lấy lại được rất ít khoảng cách oracle:** A1 2–8%, A2 và A3 âm. Độ tự tin của hai model và độ dài câu không cho biết model nào đúng khi chúng bất đồng.
- **B làm hại cả người nói có nhiều lớp** (B3-sn −0,055 trên nhóm này; −0,48 trên nhóm người nói một lớp). Trên ViSEC, cảm xúc gắn chặt với người nói (phân bố nhãn của từng người rất lệch), nên trừ trung bình theo người nói xoá luôn thông tin cảm xúc. Mẹo chuẩn hoá theo người nói phổ biến trong SER không dùng được ở đây.

**Hậu kiểm (không nằm trong kế hoạch): khoảng cách oracle có phải tính bổ sung thật?** So với hai lần chạy khác seed của **cùng** một encoder:

| Cặp | Bất đồng | Oracle acc | Trung bình xác suất − model mạnh hơn (UA) |
|---|---|---|---|
| Cùng encoder, khác seed (6 cặp) | 0,189 | 0,653 | +0,000 |
| ExHuBERT + wav2vec2-vi, cùng seed (3 cặp) | 0,340 | 0,711 | +0,014 |

- Một nửa khoảng cách oracle (0,65 so với accuracy khoảng 0,59) có ngay cả giữa hai seed của cùng model, tức là nhiễu train, không khai thác được. Phần vượt lên do khác encoder (bất đồng gấp đôi, oracle +0,06) mới là tính bổ sung, và trung bình xác suất lấy được +0,014 từ đó, trong khi ensemble hai seed cùng encoder lấy được 0.
- Đây là một **đối chứng có giá trị cho paper**: mức tăng của việc ghép không phải hiệu ứng ensemble đơn thuần. Cần chốt cách báo cáo (ví dụ ensemble hai seed của B2 làm mốc) trước khi đưa vào.
