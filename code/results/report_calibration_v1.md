# Hiệu chỉnh nhiệt độ và app v1 trên 304 câu (script 51)

## 1. Hiệu chỉnh nhiệt độ (temperature scaling), 1 seed, 5 fold theo người nói
T của fold k được chọn (NLL nhỏ nhất) trên dự đoán của 4 fold còn lại, tức là trên người nói khác, rồi áp vào fold k. Argmax không đổi nên UA không đổi.

| Hệ thống | T (5 fold) | ECE trước → sau | NLL trước → sau | Độ tin cậy TB trước → sau | Accuracy | Sai với độ tin cậy > 0,8 (% mọi câu) trước → sau | UA gộp |
|---|---|---|---|---|---|---|---|
| ExHuBERT | 1.51–2.46 | 0.178 → **0.090** | 1.277 → 1.118 | 0.753 → 0.597 | 0.576 | 14.6% → 6.1% | 0.576 |
| wav2vec2-vi | 1.59–1.68 | 0.139 → **0.021** | 1.045 → 0.961 | 0.734 → 0.610 | 0.595 | 10.3% → 2.0% | 0.594 |
| wav2vec2-en | 2.27–2.65 | 0.243 → **0.023** | 1.407 → 1.065 | 0.796 → 0.573 | 0.552 | 19.5% → 1.5% | 0.550 |
| Bản ghép ExHuBERT + vi | 1.23–1.52 | 0.089 → **0.033** | 0.984 → 0.955 | 0.697 → 0.621 | 0.608 | 7.0% → 3.0% | 0.608 |

- T > 1 nghĩa là model tự tin quá mức; chia log-xác suất cho T làm phân phối phẳng hơn.

**Áp T = 2.23 (trung bình 5 fold của ExHuBERT) cho model v2 của app**, 304 câu < 3 giây của speaker 2 và 15 (model app khác model 5 fold: 3 epoch, không validation):

| | ECE | NLL | Độ tin cậy TB | Sai với độ tin cậy > 0,8 |
|---|---|---|---|---|
| v2, chưa hiệu chỉnh | 0.122 | 0.911 | 0.739 | 9.5% |
| v2, T = 2.23 | 0.085 | 0.906 | 0.537 | 0.0% |
- Accuracy của v2 trên 304 câu: 0.622. Chỉ 2 người nói, nên đây là kiểm tra sơ bộ.

## 2. App v1 trên cùng 304 câu (embedding nguyên câu, như cách đo v2)

| Chế độ | UA | Accuracy | ECE | Sai với độ tin cậy > 0,8 |
|---|---|---|---|---|
| v1 (emotion2vec + LogisticRegression) | 0.540 | 0.523 | 0.063 | 1.3% |
| v2 (ExHuBERT fine-tune, input A) | 0.616 | 0.622 | 0.122 | 9.5% |

- v2 − v1 = +0.077 UA, KTC 95% [+0.007; +0.150] (bootstrap theo câu, ghép cặp; chỉ 2 người nói nên khoảng này lạc quan).
- 77/304 câu dài hơn 2 giây; app v1 sẽ chấm các câu này bằng cửa sổ 2 giây rồi lấy trung bình embedding, ở đây chấm nguyên câu.
- Recall theo lớp, v1 / v2: angry 0.64 / 0.62 (n = 39), happy 0.42 / 0.58 (n = 76), neutral 0.51 / 0.66 (n = 116), sad 0.59 / 0.62 (n = 73)

**Recall angry của app v1 trên mọi câu của hai người nói mẫu** (không giới hạn độ dài):
- speaker 2: 23/28 câu angry; UA trên 107 câu của người này 0.476 (trung bình recall các lớp người này có: angry, happy, neutral, sad)
- speaker 15: 2/18 câu angry; UA trên 253 câu của người này 0.382 (trung bình recall các lớp người này có: angry, happy, neutral, sad)

## 2b. Chế độ ghép của app: trung bình xác suất v1 và v2, cùng 304 câu

| Chế độ | UA | Accuracy | ECE | Sai với độ tin cậy > 0,8 |
|---|---|---|---|---|
| v1 | 0.540 | 0.523 | 0.063 | 1.3% |
| v2 | 0.616 | 0.622 | 0.122 | 9.5% |
| v2, T = 2.23 | 0.616 | 0.622 | 0.085 | 0.0% |
| **ghép v1 + v2**, như app | 0.660 | 0.658 | 0.083 | 0.7% |
| ghép v1 + v2 (T = 2.23), dự định ban đầu | 0.628 | 0.628 | 0.144 | 0.0% |

- Dự định ban đầu là ghép v1 với v2 đã hiệu chỉnh. Trên 304 câu này, ghép với v2 chưa hiệu chỉnh tốt hơn cả UA lẫn ECE (v2 đã hiệu chỉnh quá phẳng nên trung bình thành thiếu tự tin), nên app dùng bản ghép thường. Lựa chọn này đưa ra sau khi thấy chính 304 câu này, nên số của bản ghép là lạc quan.
- Ghép (như app) − v1 = +0.120 UA, KTC 95% [+0.056; +0.188] (bootstrap theo câu, ghép cặp; 2 người nói nên lạc quan).
- Ghép (như app) − v2 = +0.043 UA, KTC 95% [+0.012; +0.078] (bootstrap theo câu, ghép cặp; 2 người nói nên lạc quan).
- Recall theo lớp của bản ghép (như app): angry 0.69, happy 0.64, neutral 0.67, sad 0.63
- Chưa đo trên ghi âm thật.

## 3. ExHuBERT zero-shot: tỉ lệ câu bị đoán kích động cao (angry hoặc happy) theo độ dài câu

| Độ dài | Mọi câu: n, % kích động cao | Câu neutral: n, % kích động cao |
|---|---|---|
| ≤ 1,5 s | 1577, 82.6% | 304, 63.8% |
| 1,5–2 s | 1330, 81.6% | 289, 65.4% |
| 2–3 s | 1561, 84.2% | 698, 80.4% |
| 3–5 s | 681, 75.9% | 189, 68.3% |
| > 5 s | 131, 73.3% | 27, 48.1% |
| Tất cả | 5280, 81.7% | 1507, 72.1% |
