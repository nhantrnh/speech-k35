# Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC

**Đồ án cuối kỳ môn Xử lý tiếng nói, MS HCMUS** · Nhóm: Trương Thành Nhân (MSHV 25C15053, trưởng nhóm), Trần Ngọc Vỹ (MSHV 25C15069), Trần Đình Quang (MSHV 25C11060) · Bản sửa 30/11/2026 (bản nộp đầu tiên: 15/11/2026)

> **Bố cục:** Phần 1 (5 bài báo, 30%) nằm ở [literature/report_part1_papers.md](../literature/report_part1_papers.md) và sẽ được ghép vào giữa Phần 0 và Phần 2 khi xuất bản cuối. File này gồm các phần 0, 2, 3, 4, 5.
>
> **Truy vết số liệu:** script và file kết quả của từng mục được liệt kê ở Phụ lục C.

---

## Phần 0. Mở đầu

### 0.1 Bài toán
Nhận dạng cảm xúc tiếng nói (Speech Emotion Recognition, SER): từ một đoạn âm thanh, đoán người nói đang ở cảm xúc nào. Đồ án làm SER cho **tiếng Việt** với 4 lớp: giận (angry), vui (happy), trung tính (neutral), buồn (sad).

Tiếng Việt có hai đặc điểm làm bài toán khó hơn tiếng Anh:
- **Thanh điệu:** cao độ giọng mang nghĩa từ vựng, nên một phần dao động cao độ không liên quan đến cảm xúc.
- **Ít dữ liệu:** bộ dữ liệu cảm xúc tiếng Việt công khai lớn nhất là ViSEC, khoảng 3 giờ.

### 0.2 Dữ liệu: ViSEC
- **Nguồn:** bộ dữ liệu của Pitch-fusion [8], bản trên [Hugging Face](https://huggingface.co/datasets/Dennis290/ViSEC), CC-BY-4.0.
- **Quy mô:** 5.280 câu, 147 người nói, 3,18 giờ, độ dài trung vị 1,94 giây.
- **Phân bố lớp** (Hình 1): neutral 1.507, angry 1.466, happy 1.228, sad 1.079.
- **Đặc điểm cần lưu ý:**
  - **Speaker 0 chiếm 2.217 câu (42%)**, toàn nữ, giọng miền Nam. 58% số câu angry mang mã người nói này. Chưa xác minh được đây là một người hay nhiều người bị gộp chung một mã (mục 5.2); báo cáo gọi chung là "speaker 0".
  - **75/147 người nói chỉ có 1–2 cảm xúc;** 35 người chỉ có đúng một cảm xúc.

![Hình 1. Số câu theo cảm xúc trong ViSEC.](build/figures/classes.png)

### 0.3 Cách đánh giá
- **Chia dữ liệu** (Hình 2): 5 fold **theo người nói** (StratifiedGroupKFold). Người nói ở tập test không xuất hiện khi train. Cách chia được lưu cố định và dùng chung cho mọi thí nghiệm.
  - **Fold 0 chỉ gồm speaker 0** (2.217 câu, một mã người nói; chưa xác minh là một người, mục 0.2). Vì vậy model của fold 0 chỉ train trên 2.590 câu (496 câu angry), còn model của các fold khác train trên khoảng 4.300 câu (khoảng 1.260 câu angry).
  - Epoch được chọn trên validation là 15% số người nói tách từ tập train, không dùng tập test.
  - Một số lựa chọn khác được đưa ra **sau khi đã thấy kết quả test** và được ghi rõ tại chỗ: tầng emotion2vec (3a.1), quyết định ghép hai model (3a.7), số epoch cố định (mục 4.5, chốt sau khi đã chạy thử trên fold 1). Các kết quả này là hồi cứu, có thể lạc quan.

- **Chỉ số chính:** UA (unweighted accuracy, trung bình recall của 4 lớp; đoán bừa đạt 0,25). WA (weighted accuracy) là tỉ lệ câu đoán đúng, phụ thuộc phân bố lớp.
- **Độ tin cậy của dự đoán:** ECE (expected calibration error) chia các câu theo độ tin cậy của model (10 khoảng), rồi lấy trung bình có trọng số của |độ tin cậy - tỉ lệ đúng|. ECE = 0 nghĩa là model nói "chắc 80%" thì đúng 80%.
- **Hai cách tính UA:**
  - **UA trung bình fold** (cột "UA" trong các bảng, kèm ± độ lệch chuẩn theo fold): mỗi fold nặng như nhau, nên speaker 0 chiếm 1/5 trọng số.
  - **UA gộp:** tính trên mọi câu của 5 fold, nên speaker 0 chiếm 42% trọng số. UA gộp thường thấp hơn UA trung bình fold.
- **So sánh hai hệ thống:** ghi chênh lệch **UA gộp**, kèm khoảng tin cậy (KTC) 95% bằng bootstrap theo người nói (1.000 lần, ghép cặp), và số fold thắng.
  - KTC này chỉ đo độ bất định khi gặp người nói mới, **không đo độ dao động khi train lại** với seed khác.
  - Bootstrap rút 147 người nói với xác suất như nhau, trong khi speaker 0 chiếm 42% số câu. Khoảng (146/147)^147^ ≈ 37% số lần rút không có speaker 0, các lần khác có thể có nó 2–3 lần. Vì vậy KTC của UA gộp phần lớn phản ánh việc có hay không có speaker 0; báo cáo báo thêm số khi bỏ speaker 0 để bù.
  - Với 5 fold, kể cả thắng 5/5 fold thì kiểm định dấu cũng chỉ cho p = 0,0625. Vì vậy báo cáo viết "KTC không chứa 0" thay cho "có ý nghĩa thống kê".
  - Từ Phần 2 đến 4.4 và ở 4.6, mỗi cấu hình chạy **1 seed** (seed 42). Mục 4.5 chạy lại các so sánh chính với 3 seed (42, 1, 2); một số đối chứng dùng thêm seed 3 và 4 (5 seed).
- Các bài đã công bố trên ViSEC chia **theo câu** hoặc không nói rõ cách chia, nên nhóm chạy thêm cách chia theo câu để so sánh (mục 3a.3).

![Hình 2. Đánh giá theo người nói: 5 fold, fold 0 chỉ gồm speaker 0; mỗi lượt train trên 4 fold, test trên fold còn lại.](build/figures/protocol.png)

### 0.4 Đóng góp của đồ án
**Thông điệp chính.** Tài liệu thế giới (Phần 1) đi theo ba hướng để làm SER khi ít dữ liệu: model pretrain cho cảm xúc, đưa cao độ vào tường minh, và ghép nhiều encoder. Các số đã công bố trên ViSEC đều chia theo câu và chạy một lần. Nhóm đem ba hướng này sang tiếng Việt và đánh giá trên người nói chưa gặp, nhiều seed, có đối chứng. Kết quả: các kỹ thuật cho mức tăng nhỏ hơn nhiều so với cách báo cáo thường thấy, còn cách đánh giá làm thay đổi bức tranh nhiều nhất.
- Chia theo câu cao hơn chia theo người nói +0,117 UA gộp: hiệu ứng lớn nhất trong đồ án (3a.3).
- Nhánh cao độ (F0 thô) không thấy cải thiện (3a.5); encoder pretrain tiếng Việt không kém model cảm xúc lớn hơn khoảng 7 lần (3a.6, 4.5).
- Ghép hai encoder hơn model đơn ở mọi seed, nhưng chưa phân biệt được với tác dụng của việc lấy trung bình hai model (4.5).
- Model tự tin quá mức; hiệu chỉnh nhiệt độ sửa được phần lớn (4.6). Model tốt nhất trên ViSEC chưa chắc tốt nhất trên ghi âm thật (3b).

**Kết quả chính** (đánh giá theo người nói; UA gộp trung bình 3 seed, trừ khi ghi khác):

| Hệ thống hoặc câu hỏi | Kết quả | Mục |
|---|---|---|
| emotion2vec + LogisticRegression (baseline, 1 seed) | UA 0,502 (trung bình fold) | 2.1 |
| ExHuBERT fine-tune | 0,576 ± 0,005 | 2.2, 4.5 |
| wav2vec2 pretrain tiếng Việt, fine-tune | 0,592 ± 0,017 | 3a.6, 4.5 |
| Ensemble ExHuBERT + wav2vec2-vi (trung bình xác suất) | **0,606 ± 0,008** | 3a.7, 4.5 |
| Chia theo câu so với theo người nói (ExHuBERT, 1 seed) | +0,117 UA gộp (+0,062 khi bỏ speaker 0) | 3a.3 |
| Hiệu chỉnh nhiệt độ (ExHuBERT, 1 seed) | ECE 0,178 → 0,090, UA không đổi | 4.6 |

1. Tổng hợp và phân tích 5 + 1 bài báo về SER, chọn theo quy tắc có ghi rõ (Phần 1).
2. Chạy và so sánh hai model pretrain hướng cảm xúc (emotion2vec, ExHuBERT) trên ViSEC theo cách chia người nói (Phần 2).
3. Sáu ablation (tầng emotion2vec, cách dùng ExHuBERT, cách chia dữ liệu, nhánh cao độ, dữ liệu pretrain, ghép model), cùng một phân tích chẩn đoán về thiên lệch kích động trên giọng đọc trung tính (Phần 3a). Ba ablation cuối (cao độ, pretrain, ghép model) có so sánh theo cặp và khoảng tin cậy; ba ablation đầu chưa có khoảng tin cậy.
4. Web app vẽ đường cảm xúc theo thời gian, có tab thời gian thực (Phần 3b).
5. Phân tích sâu ExHuBERT: lỗi nằm ở đâu, nguyên nhân nào đã kiểm được và nguyên nhân nào bị dữ liệu bác, và cải tiến (Phần 4).
   - **Các cải tiến đều là kỹ thuật có sẵn:** lấy trung bình xác suất hai model, nhánh cao độ theo PCM [4], hiệu chỉnh nhiệt độ [24]. Đóng góp của nhóm là áp dụng và kiểm chứng chúng trên ViSEC theo người nói, có đối chứng và nhiều seed, không phải đề xuất phương pháp mới. Bảng tóm tắt ở mục 4.7.
   - **Con số chính của bản ghép ExHuBERT + wav2vec2 tiếng Việt là 0,606 ± 0,008 UA gộp** (3 seed, cách gộp frame đã sửa, 4.5). Số 1 seed (0,622 trung bình fold, 0,608 UA gộp; 3a.7) chỉ dùng để so trong Phần 3a. Ở 1 seed, bản ghép chỉ hơn model đơn mạnh hơn (wav2vec2-vi) +0,014 UA gộp, và KTC chứa 0.
   - Chạy lại với 3 seed (mục 4.5): bản ghép hơn model đơn mạnh hơn ở cả 3 seed (trung bình +0,014). Nhưng cùng so với một lần chạy wav2vec2-vi (5 seed), bản ghép khác encoder tăng +0,013, còn ghép hai lần chạy của **chính** wav2vec2-vi đã tăng +0,009.
   - So thẳng hai bản ghép cùng cỡ (hậu kiểm), bản ghép khác encoder chỉ hơn +0,004 [-0,004; +0,021]: KTC chứa cả 0 lẫn toàn bộ mức tăng, nên **chưa phân biệt được** phần do hai encoder khác nhau với tác dụng của việc lấy trung bình. Đối chứng chốt trước (Δ, 5 seed) qua quy tắc (+0,010 [+0,004; +0,024]), nhưng nó so với "model mạnh hơn trong cặp", một mốc bị lệch (mục 4.5).
   - Phát hiện phần đệm làm biểu diễn của câu ngắn khác đi (4.3). Khi sửa phần đệm và chạy 3 seed: ExHuBERT có xu hướng tăng, wav2vec2-vi đổi dấu theo seed (4.5).
   - **Cải tiến về độ tin cậy:** ExHuBERT tự tin quá mức. Hiệu chỉnh nhiệt độ [24], chọn T trên người nói khác, giảm ECE từ 0,178 xuống 0,090 và giảm số câu sai với độ tin cậy trên 0,8 từ 14,6% xuống 6,1% số câu, không đổi UA (4.6). Mới đo trên ViSEC, chưa đo trên ghi âm thật.

### 0.5 Nhóm và phân công
- **Trương Thành Nhân** (MSHV 25C15053, trưởng nhóm): Phần 0, 1, 5; ghép báo cáo.
- **Trần Ngọc Vỹ** (MSHV 25C15069): Phần 2, 3b (web app).
- **Trần Đình Quang** (MSHV 25C11060): Phần 3a, 4.
- Các thay đổi so với bản nộp 15/11/2026 được liệt kê ở Phụ lục A.

### 0.6 Thuật ngữ và viết tắt
Báo cáo giữ nguyên các thuật ngữ tiếng Anh quen dùng: train, fine-tune, model, fold, seed.

| Thuật ngữ | Nghĩa |
|---|---|
| SER | Nhận dạng cảm xúc tiếng nói (speech emotion recognition) |
| UA, WA | Trung bình recall của các lớp; tỉ lệ câu đoán đúng (0.3) |
| UA gộp, UA trung bình fold | UA tính trên mọi câu của 5 fold; trung bình UA của từng fold (0.3) |
| Fold | Một phần của dữ liệu trong cross-validation 5 phần; mỗi lượt một fold làm test |
| Seed | Số khởi tạo ngẫu nhiên; đổi seed là train lại với khởi tạo, thứ tự batch và tập validation khác |
| KTC | Khoảng tin cậy 95%, tính bằng bootstrap theo người nói: rút lại người nói có hoàn lại 1.000 lần |
| ECE | Sai lệch giữa độ tin cậy model báo và tỉ lệ đúng thật (0.3) |
| NLL | Negative log-likelihood, dùng để chọn nhiệt độ T ở 4.6 |
| Zero-shot | Dùng model có sẵn, không train thêm trên ViSEC |
| Linear probe | Đóng băng encoder, chỉ train một lớp phân loại tuyến tính trên embedding |
| Kích động (arousal) | Mức năng lượng của cảm xúc: angry, happy là kích động cao; neutral, sad là thấp |
| Ensemble (bản ghép) | Lấy trung bình xác suất đầu ra của hai model |
| Hậu kiểm | Phân tích đặt ra sau khi đã thấy kết quả, có thể lạc quan |
| v1, v2 | Hai model của app: emotion2vec + LogisticRegression (v1), ExHuBERT fine-tune (v2) (3b.2) |

---

## Phần 2. Chạy demo trên ViSEC (20%)

Nhóm dùng code và checkpoint công khai của hai model pretrain hướng cảm xúc, chạy trên ViSEC theo cùng cách chia người nói.

### 2.1 emotion2vec+base, embedding + LogisticRegression
- **Model:** emotion2vec+base [6], tải qua FunASR/ModelScope.
- **Cách chạy:** trích embedding 768 chiều của từng tầng, train LogisticRegression cân bằng lớp, đánh giá 5 fold theo người nói.

| Đặc trưng (5 fold theo người nói; trung bình fold) | WA | UA | F1 macro |
|---|---|---|---|
| Đoán luôn lớp đông nhất | 28,5 | 25,0 | — |
| Tầng cuối (tầng 8) | 49,52 ± 4,31 | 50,17 ± 5,39 | 49,13 ± 5,49 |
| Tầng 7 (cao nhất trên test) | 51,31 ± 4,91 | 51,79 ± 5,28 | 50,94 ± 5,94 |
| **Trung bình 8 tầng** | **52,33 ± 3,74** | **52,94 ± 4,23** | **52,16 ± 4,72** |

- Mọi dòng cùng cấu hình LogisticRegression (C = 0,1, cân bằng lớp). Baseline ban đầu với C = 1, không cân bằng lớp, đạt UA 48,90 ± 4,99. Nguồn số liệu của Phần 2: Phụ lục C.
- Dòng "tầng 7" và "trung bình 8 tầng" được chọn sau khi nhìn kết quả trên chính 5 fold test, nên là số lạc quan. Kết quả dò theo tầng chỉ lưu trung bình và độ lệch chuẩn, không lưu UA từng fold, nên không so theo cặp được (mục 3a.1).
- Lỗi chính của baseline: happy và neutral nhầm qua lại (373 câu happy bị đoán thành neutral, 383 câu neutral bị đoán thành happy).

### 2.2 ExHuBERT
- **Model:** ExHuBERT [1], checkpoint amiriparian/ExHuBERT trên Hugging Face, ghim phiên bản. Đây là HuBERT-large [16] được mở rộng lên 48 tầng và fine-tune trên 37 bộ dữ liệu cảm xúc. Đầu ra 6 ô: 2 mức kích động (thấp/cao) × 3 mức cảm xúc (tiêu cực/trung tính/tích cực).
- **Sửa để chạy được:** code gốc không tương thích với thư viện transformers bản mới (lỗi ở lớp attention, và lỗi import phần DeepSpeed đã bị bỏ khỏi transformers). Nhóm sửa hai chỗ này để nạp được model.

![Hình 3. ExHuBERT fine-tune trên ViSEC: giữ nguyên 24 tầng gốc, train 24 tầng mở rộng, projector và đầu 4 lớp. Khung vàng: nhánh cao độ, chỉ dùng ở ablation 3a.5.](build/figures/exhubert.png)

- **Bốn cách dùng, tăng dần mức thích nghi với tiếng Việt** (Hình 4):

| Cách dùng ExHuBERT (5 fold theo người nói) | UA 4 lớp (trung bình fold) | UA kích động (2 lớp) |
|---|---|---|
| Zero-shot (ánh xạ 6 ô → 4 lớp) | 0,387 | 0,579 |
| Trừ độ lệch trung bình của đầu ra, không dùng nhãn | 0,424 | 0,614 |
| Embedding + LogisticRegression (trung bình 25 tầng) | 0,545 | 0,713 |
| **Fine-tune 24 tầng mở rộng (giữ nguyên 24 tầng gốc)** | **0,595 ± 0,058** | **0,739** |

- **UA kích động (2 lớp):** gộp angry và happy thành "kích động cao", neutral và sad thành "kích động thấp", rồi tính UA 2 lớp.
- UA gộp: zero-shot 0,379, fine-tune 0,576. Hai dòng giữa chỉ có UA theo fold.
- Fine-tune hơn emotion2vec (trung bình 8 tầng) ở cả 5/5 fold, trung bình +6,6 điểm UA theo fold. Số này lấy từ ghi chép thí nghiệm của nhóm, không có file kết quả riêng. Không có dự đoán từng câu của emotion2vec 8 tầng nên không tính được chênh lệch UA gộp.
- Fine-tune chạy trên GPU của Kaggle.

![Hình 4. UA 4 lớp (trung bình 5 fold theo người nói) của các cách chạy demo ở Phần 2. Cột nhạt: emotion2vec + LogisticRegression; cột đậm nhất: ExHuBERT fine-tune. Cấu hình "TB 8 tầng" được chọn sau khi đã thấy kết quả test (3a.1).](build/figures/demo.png)

---

## Phần 3a. Ablation (Phần 3 chiếm 30%, gồm 3a và 3b)

Mỗi ablation trả lời một câu hỏi. Trừ khi ghi khác, mọi kết quả là 5 fold chia theo người nói, 1 seed. Cột UA là trung bình fold ± độ lệch chuẩn; cột chênh lệch là UA gộp kèm KTC theo người nói (mục 0.3). Mục 3a.4 là phân tích chẩn đoán trên dữ liệu ngoài ViSEC, không phải ablation.

### 3a.1 Tầng nào của emotion2vec tốt nhất?
- Tầng 1 (UA 51,6) và tầng 7 (51,8) cao hơn tầng cuối (50,2). Trung bình 8 tầng cao nhất (52,9), hơn tầng cuối 2,8 điểm (trung bình fold). Cùng cấu hình classifier (2.1).
- **Kết luận (dấu hiệu, chưa chắc chắn):** thông tin cảm xúc có vẻ nằm rải rác ở nhiều tầng.
  - Tầng và cách gộp được chọn trên chính các fold test.
  - Mức chênh 1,4–2,8 điểm nhỏ hơn độ lệch chuẩn theo fold (4–5 điểm), và chưa có so sánh theo cặp.
  - Muốn chắc chắn cần chọn tầng bằng cross-validation lồng nhau và lưu UA từng fold.

### 3a.2 Nên dùng ExHuBERT thế nào?
Bảng ở mục 2.2.
- **Zero-shot đoán 61% câu là giận.** Model zero-shot đánh giá quá cao mức kích động của các câu ViSEC: 81,7% câu bị đoán kích động cao (angry hoặc happy), trong khi thực tế là 51,0%. Trên ViSEC, lỗi này **không nặng hơn ở câu ngắn**: 82,6% với câu ≤ 1,5 giây, 81,6% với câu 1,5–2 giây, 84,2% với câu 2–3 giây; câu dài hơn 3 giây giảm nhẹ (75,9% với 3–5 giây, 73,3% với trên 5 giây) nhưng vẫn rất cao. Vậy độ dài câu không giải thích được phần lớn lỗi này; mục 3a.4 cho thấy cũng chưa quy được cho riêng tiếng Việt. Thứ tự xếp hạng vẫn đúng: xác suất ô "kích động cao, tiêu cực" trung bình 0,86 với câu angry, khoảng 0,5 với các lớp khác.
- **Trừ độ lệch trung bình của đầu ra, không cần nhãn,** tăng UA từ 0,387 lên 0,424. Trừ độ lệch theo từng người nói lại làm kết quả xấu đi (0,382), vì người nói ở ViSEC có tỉ lệ cảm xúc rất lệch.
- **Dò theo tầng:** tầng giữa (cặp 9–14) tốt nhất, các tầng cuối giảm dần. Tầng cuối có lẽ đã bị fine-tune quá sát vào 6 ô của dữ liệu nước ngoài.
- **Fine-tune** cho kết quả tốt nhất. Phải chạy fp32: chạy fp16 thì loss thành NaN ngay epoch 1.

### 3a.3 Chia theo người nói hay theo câu?
Cùng công thức fine-tune ExHuBERT, chỉ đổi cách chia (Hình 5):

| Cách chia | UA trung bình fold | UA gộp | UA bỏ speaker 0 | UA riêng speaker 0 |
|---|---|---|---|---|
| Theo người nói | 0,595 ± 0,058 | 0,576 | 0,615 | 0,516 |
| Theo câu | 0,694 ± 0,026 | 0,694 | 0,677 | 0,708 |

- Chia theo câu cho UA gộp cao hơn **+0,117** (+0,099 theo trung bình fold). Khi chia theo câu, 99,8% câu test là của người nói đã có trong tập train.
- **Speaker 0 chỉ giải thích tối đa 47% chênh lệch.** Bỏ speaker 0 thì chênh lệch vẫn còn +0,062, nên đây là ước lượng chính.
- **Biến gây nhiễu:** khi chia theo người nói, model của fold 0 train trên 2.590 câu (496 câu angry), vì speaker 0 nằm hết ở tập test. Khi chia theo câu, mọi fold train trên khoảng 3.800 câu. Vì vậy mức tăng 0,516 → 0,708 của speaker 0 gồm cả tác dụng "đã nghe giọng người này" lẫn tác dụng có nhiều dữ liệu train hơn.
- **Baseline chỉ dùng nhãn theo người nói:** với mỗi câu test, đoán cảm xúc phổ biến nhất của người nói đó trong tập train, **không nghe âm thanh**.
  - Chia theo câu: đạt **UA 0,453**.
  - Chia theo người nói: chỉ đạt 0,25 theo trung bình fold (0,189 UA gộp), tức bằng hoặc dưới mức đoán bừa, vì người nói ở tập test chưa từng xuất hiện. Với người nói chưa thấy, baseline lùi về cảm xúc phổ biến nhất của cả tập train; nếu không lùi thì không đoán được gì.
- **Kết luận:**
  - Chia theo câu cho kết quả lạc quan hơn. Có hai cách giải thích, chưa tách được: model tận dụng thông tin người nói, hoặc câu test và câu train cắt từ cùng một clip, cùng cảnh (chung kênh thu, nhạc nền, bối cảnh). ViSEC không có mã clip hay mã cảnh nên nhóm không kiểm được cách thứ hai; chia theo người nói cũng không khử được nó nếu một cảnh có nhiều người nói.
  - Khi so với các bài đã công bố (72,7 và 77,4, chia theo câu hoặc không công bố cách chia; mục 1.6), phải dùng kết quả chia theo câu của nhóm (69,4). Kết quả này vẫn thấp hơn 3–8 điểm, nhưng khác fold, khác seed và khác model, nên chỉ cho biết các số đó cùng cỡ với kết quả chia theo câu, không cho biết cách nào tốt hơn.
  - Kết quả 59,5 khi chia theo người nói phản ánh đúng hơn khả năng với người nói mới.

![Hình 5. Chia theo người nói và theo câu (UA trung bình 5 fold). Cặp cột bên phải: đoán cảm xúc phổ biến nhất của người nói, không nghe âm thanh.](build/figures/split.png)

### 3a.4 Thí nghiệm giọng đọc trung tính (E1): ExHuBERT có nghe giọng đọc thành "kích động" không?
- **Cách làm:** chạy ExHuBERT zero-shot trên giọng **đọc trung tính**:
  - VIVOS [18] test: 760 câu, 19 người đọc tiếng Việt;
  - FLEURS [19]: 361–400 bản đọc mỗi ngôn ngữ (tiếng Việt, tiếng Anh, tiếng Quan Thoại); trong đó **149 câu có ở cả ba ngôn ngữ** được dùng để so theo cặp.
- **Kết quả** (Hình 6):
  1. **Trên FLEURS, độ dài đoạn nghe ảnh hưởng mạnh nhất.** Nghe nguyên câu (khoảng 10 giây) thì chỉ 2–4% câu bị xem là kích động; cắt còn 3 giây thì lên 13–27%. Trên VIVOS (câu ngắn hơn, trung vị 3,5 giây) mức thay đổi nhỏ hơn nhiều: 51,6% khi nghe nguyên câu, 57,0% khi cắt 3 giây.
  2. **Chênh lệch giữa các ngôn ngữ chỉ xuất hiện ở đoạn 3 giây.** Cùng câu, cắt 3 giây: tiếng Việt cao hơn tiếng Anh +0,10 [+0,04; +0,16], tiếng Quan Thoại cao hơn +0,13. Nghe nguyên câu thì gần như bằng 0: tiếng Việt - tiếng Anh +0,004 [-0,015; +0,022].
  3. **Người nói và bộ dữ liệu ảnh hưởng lớn.** Ở đoạn 3 giây, VIVOS 57% so với FLEURS-vi 24%. Trong VIVOS, từng người đọc dao động 15–98%.
- Số liệu và KTC được tính lại từ kết quả đã lưu; nguồn số liệu của Phần 3a: Phụ lục C.
- **Kết luận:**
  - Model zero-shot đánh giá quá cao mức kích động của đoạn ngắn. Ở đoạn ngắn, hai ngôn ngữ có thanh điệu bị đẩy lên nhiều hơn tiếng Anh.
  - Đây chưa phải bằng chứng về thanh điệu: mỗi ngôn ngữ trong FLEURS do người đọc khác nhau thu âm, và chênh lệch biến mất khi nghe nguyên câu.
  - E1 đo model **zero-shot**. Sau khi fine-tune trên ViSEC, ExHuBERT đoán 49,6% số câu là kích động cao, gần đúng tỉ lệ thật 51,0%. Nên E1 không giải thích được lỗi của model đã fine-tune (mục 4.2).

![Hình 6. Tỉ lệ câu đọc trung tính bị ExHuBERT zero-shot xem là kích động cao, khi nghe nguyên câu và khi cắt đoạn 3 giây.](build/figures/e1.png)

### 3a.5 Nhánh cao độ (theo PCM [4])
- **Cách làm** (Hình 3, khung vàng): thêm đường cao độ (Praat qua Parselmouth [20], 10 ms) vào ExHuBERT qua cross-attention, ghép với vector gộp trước lớp phân loại. Thử 3 biến thể: tuyến tính hoặc CNN, chuẩn hoá theo câu hoặc theo người nói.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| ExHuBERT fine-tune (mốc) | 0,595 ± 0,058 | — | — |
| + cao độ tuyến tính, chuẩn hoá theo câu (như PCM) | 0,595 ± 0,063 | -0,003 [-0,013; +0,010] | 3/5 |
| + cao độ CNN, chuẩn hoá theo câu | 0,595 ± 0,042 | -0,002 [-0,016; +0,013] | 2/5 |
| + cao độ CNN, chuẩn hoá theo người nói | 0,603 ± 0,050 | +0,005 [-0,005; +0,023] | 4/5 |

- **Kết luận:** nhánh cao độ dùng F0 thô, train 4 epoch, **không cải thiện** UA: cả ba KTC đều chứa 0. Kết quả này không cho biết cao độ có ích hay không với SER tiếng Việt, vì nhánh này chưa tách phần cao độ do thanh điệu khỏi phần do cảm xúc.
  - Bản chuẩn hoá theo người nói nhích lên, nhưng 3 trong 4 fold thắng của nó chỉ hơn dưới 0,005.
  - Bản này dùng toàn bộ âm thanh (không dùng nhãn) của người nói test để chuẩn hoá, tức là transductive.
- **Giới hạn:**
  - Chưa kiểm tra module có thật sự dùng cao độ hay không (ví dụ xáo trộn F0 lúc test), và chưa thử train lâu hơn 4 epoch. Vì vậy kết quả "không cải thiện" chưa loại trừ được khả năng nhánh cao độ chưa học đủ.
  - Pitch-fusion [8] báo nhánh cao độ có ích trên ViSEC, nhưng chia theo câu và dùng model nền khác (mục 1.6). Hai kết quả không so trực tiếp được.

### 3a.6 Ngôn ngữ pretrain: tiếng Việt hay tiếng Anh?
- **Cách làm:** fine-tune hai model cùng kiến trúc wav2vec2-base (95M), cùng công thức (tối đa 6 epoch, chọn epoch theo validation): nguyenvulebinh/wav2vec2-base-vi [17] (13.000 giờ tiếng Việt) và facebook/wav2vec2-base [15] (960 giờ LibriSpeech, tiếng Anh). Hai checkpoint khác nhau cả về ngôn ngữ, lượng dữ liệu (khoảng 13,5 lần), miền dữ liệu và quy trình pretrain.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| wav2vec2-base tiếng Anh | 0,568 ± 0,055 | -0,026 [-0,046; -0,009] | 0/5 |
| wav2vec2-base tiếng Việt | 0,599 ± 0,038 | +0,018 [-0,022; +0,036] | 3/5 |

- **Kết luận:**
  - Bản pretrain tiếng Việt hơn bản tiếng Anh **+0,044 [+0,008; +0,062], thắng 5/5 fold**.
  - Vì hai checkpoint khác nhau nhiều mặt, kết quả này nói được rằng "encoder pretrain 13.000 giờ tiếng Việt tốt hơn encoder pretrain 960 giờ tiếng Anh". Nó chưa tách được tác dụng của riêng ngôn ngữ.
  - **Ở 1 seed, wav2vec2-vi ngang ExHuBERT:** +0,018 [-0,022; +0,036] UA gộp, chỉ +0,004 theo trung bình fold, và -0,006 khi bỏ speaker 0. Khi chạy 3 seed với cách gộp frame đã sửa (4.5), wav2vec2-vi hơn ExHuBERT ở 2 seed và gần như hoà ở seed còn lại (+0,030 / +0,018 / +0,000). ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu, nhưng được train tối đa 4 epoch, còn wav2vec2 tối đa 6 epoch, nên hai bên không cùng ngân sách train.

### 3a.7 Ghép hai model
- **Vì sao ghép:**
  - ExHuBERT và wav2vec2-vi ngang nhau về UA (0,595 và 0,599) nhưng khác bản chất. ExHuBERT pretrain tiếng Anh và đã học cảm xúc trên 37 bộ dữ liệu; wav2vec2-vi pretrain 13.000 giờ tiếng Việt, chưa học cảm xúc.
  - Vì khác nguồn tri thức, hai model có thể sai ở các câu khác nhau: 11,5% số câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng. Đây là giả thuyết để thử, chưa phải bằng chứng: cặp ExHuBERT + wav2vec2-en còn bất đồng nhiều hơn (38% so với 32% số câu, mục 4.4).
  - Lấy trung bình xác suất là cách đơn giản nhất: không train thêm và không có trọng số phải chỉnh. Nhóm không có tập validation riêng cho bước ghép, nên chỉnh trọng số dễ vô tình chỉnh theo tập test.
- **Cách làm** (Hình 7): lấy trung bình xác suất của ExHuBERT và wav2vec2-vi, không chỉnh trọng số.

![Hình 7. Ghép hai model bằng trung bình xác suất (3a.7), rồi hiệu chỉnh nhiệt độ (4.6).](build/figures/ensemble.png)

- **Kết quả:** **UA 0,622 ± 0,050**, cao nhất trong các hệ thống 1 seed của Phần 3a (mục 4.5 có số 3 seed). Cần so với cả hai model thành phần:

| So sánh (1 seed) | Chênh lệch UA gộp [KTC 95%] | Fold thắng | Theo fold (0 / 1 / 2 / 3 / 4) |
|---|---|---|---|
| Bản ghép - ExHuBERT | +0,032 [+0,012; +0,043] | 5/5 | +0,033 / +0,009 / +0,002 / +0,042 / +0,047 |
| **Bản ghép - wav2vec2-vi** (model đơn mạnh hơn theo UA gộp) | **+0,014 [-0,001; +0,041]** | **4/5** | -0,014 / +0,043 / +0,024 / +0,021 / +0,037 |

  - Mốc so sánh đúng là model đơn mạnh hơn. So với wav2vec2-vi thì bản ghép chỉ hơn +0,014, thua ở fold 0 (speaker 0), và KTC chứa 0. **Ở 1 seed, chưa đủ để kết luận bản ghép tốt hơn model đơn tốt nhất.**
- **Đối chứng: ghép với wav2vec2 tiếng Anh.** Cùng cách lấy trung bình, ExHuBERT + wav2vec2-en hơn ExHuBERT (model tốt hơn trong cặp này) +0,007 [-0,008; +0,021], thắng 3/5 fold.
  - Ở 1 seed, cặp với wav2vec2-vi có vẻ tăng nhiều hơn cặp với wav2vec2-en.
  - Nhưng khi chạy 3 seed với cách gộp frame đã sửa (mục 4.5), hai cặp tăng tương đương nhau (+0,014 và +0,012 so với model tốt hơn). Vì vậy chênh lệch giữa hai cặp ở 1 seed có thể chỉ là nhiễu.
- **Còn thiếu ở bản 1 seed:**
  - Chưa có đối chứng ghép hai lần chạy (hai seed) của **cùng** một model. Thiếu nó thì không phân biệt được "hai model bổ sung cho nhau" với "trung bình hai lần chạy giảm nhiễu".
  - Mục 4.5 bổ sung đối chứng này. Kết quả: ghép hai lần chạy của cùng wav2vec2-vi đã tăng gần ngang ghép khác encoder. So hai bản ghép cùng cỡ thì chưa phân biệt được (+0,004, KTC chứa 0); đối chứng chốt trước cho +0,010 nhưng dùng mốc bị lệch (4.5).
- **Lưu ý:** quyết định ghép hai model này được đưa ra sau khi đã thấy kết quả từng model, nên đây là phân tích hậu kiểm, không phải giả thuyết đặt trước. Phép đối chứng với wav2vec2-en cũng được tính sau.

### 3a.8 Tóm tắt ablation

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Dùng tầng nào của emotion2vec? | Có dấu hiệu trung bình nhiều tầng tốt hơn tầng cuối; tầng được chọn trên test | +2,8 UA (trung bình fold) |
| Zero-shot có dùng được cho tiếng Việt? | Không; cần ít nhất train lại phần phân loại | 0,387 → 0,545 → 0,595 |
| Chia theo câu có làm điểm cao hơn? | Có: +0,117 UA gộp; +0,062 khi bỏ speaker 0 | 3a.3 |
| Model zero-shot có nghe giọng đọc thành "kích động"? | Có, nhất là đoạn ngắn 3 giây; chênh lệch giữa các ngôn ngữ chỉ có ở đoạn ngắn, chưa chứng minh được do thanh điệu | E1 (3a.4) |
| Thêm nhánh cao độ (F0 thô, 4 epoch) có giúp? | Không thấy cải thiện (KTC chứa 0). Chưa tách cao độ do thanh điệu, chưa loại trừ khả năng nhánh này chưa học đủ, nên không kết luận được về vai trò của cao độ | 3a.5 |
| Pretrain 13.000 giờ tiếng Việt có giúp? | Có, +0,044 UA gộp so với 960 giờ tiếng Anh; chưa tách được riêng tác dụng của ngôn ngữ | 3a.6 |
| Ghép model có giúp? | Ở 1 seed: +0,032 so với ExHuBERT nhưng chỉ +0,014 (KTC chứa 0) so với wav2vec2-vi. Hơn model đơn ở mọi seed, nhưng chưa phân biệt được với tác dụng lấy trung bình: so hai bản ghép cùng cỡ chỉ +0,004 (KTC chứa 0) | 3a.7, 4.5 |

---

## Phần 3b. Web app (thuộc Phần 3)

### 3b.1 Chức năng
Người dùng tải file lên, ghi âm, hoặc nói trực tiếp vào micro. App vẽ hai panel chung trục thời gian:
- **Panel 1:** đường cao độ giọng thật (F0), tô màu theo cảm xúc của từng đoạn. App **không thêm dao động giả**: giọng giận vốn có cao độ dao động mạnh nên đường tự nhấp nhô.
- **Panel 2:** mỗi cảm xúc một đường xác suất. Người dùng chọn hiển thị nhiều cảm xúc cùng lúc.

App viết bằng Gradio và Plotly. Chạy: `cd code && python app.py`, rồi mở http://127.0.0.1:7860.
- Micro (ghi âm, tab thời gian thực) chỉ dùng được khi mở app qua localhost hoặc HTTPS. Mở bằng http qua IP mạng LAN thì trình duyệt chặn micro (cách xử lý ghi trong hướng dẫn chạy của repo).

### 3b.2 Các chế độ model

| Chế độ | Model | Cửa sổ / bước | Cảm xúc tổng của cả đoạn |
|-------|--------------------|----|--------|
| **4 cảm xúc, v1 (mặc định)** | emotion2vec+base (tầng cuối) + LogisticRegression (C = 0,1, cân bằng lớp), train trên mọi người nói trừ speaker 2 và 15 (hai người dùng làm câu mẫu). Cùng cấu hình khi đánh giá 5 fold: UA 0,502 (dòng "tầng cuối" ở 2.1) | 2 giây / 0,25 giây | Phân loại **embedding trung bình** của các cửa sổ được chấm |
| Angry / không angry, v1 | Cùng encoder, cùng cách train, 2 lớp | 2 giây / 0,25 giây | Như trên |
| 4 cảm xúc, v2 | ExHuBERT fine-tune theo cách ở 2.2, train một lần riêng cho app. Giữ nguyên 24 tầng gốc; train 24 tầng mở rộng, projector và đầu phân loại 4 lớp. Train trên 4.920 câu của mọi người nói trừ speaker 2 và 15. 3 epoch, không có validation nên giữ epoch cuối (model đánh giá 5 fold: 4 epoch, chọn epoch theo validation, UA 0,595) | 3 giây / 1 giây | **Trung bình xác suất** của các cửa sổ được chấm |
| 4 cảm xúc, v2 hiệu chỉnh độ tin cậy | Model v2, xác suất = softmax(logit / T), T = 2,23 (mục 4.6). Cùng cảm xúc được đoán như v2, chỉ bớt tự tin | 3 giây / 1 giây | Như v2 |
| 4 cảm xúc, ghép v1 + v2 | Mỗi cửa sổ 3 giây được chấm bằng cả classifier 4 lớp của v1 và model v2 (chưa hiệu chỉnh), lấy trung bình hai vector xác suất. Cần tải cả hai model | 3 giây / 1 giây | Trung bình của cảm xúc tổng theo cách của v1 và của v2 |

- Câu ngắn thì mọi chế độ tự giảm bước, tối thiểu 0,25 giây.
- Hai cách tính cảm xúc tổng khác nhau. Với v1, cảm xúc tổng có thể khác trung bình các đường ở panel 2.
- v2 cần file trọng số đã train (674 MB, không đưa lên repo). Thiếu file thì app chỉ có hai chế độ v1; ba chế độ dùng v2 bị ẩn.

**Vì sao mặc định v1: bằng chứng yếu.**
- Trên ViSEC, v2 có UA cao hơn (0,595 so với 0,502).
- Trên ghi âm thật của nhóm (mục 3b.6) chỉ có 2 câu có nhãn. v2 sai cả 2 câu, và sai rất tự tin.
- v1 đúng câu 76. Câu 75 thì v1 gần như hoà: happy 0,281, neutral 0,267, sad 0,260, angry 0,192 (chấm mọi cửa sổ). Trong 16 cửa sổ, chỉ 1 cửa sổ ra happy.
- Đây là dấu hiệu yếu: 2 câu, một câu gần như hoà. Chưa đủ để nói v1 tốt hơn v2 ngoài ViSEC. Trên 304 câu ViSEC của hai người nói app chưa thấy, v2 hơn v1 (UA 0,616 so với 0,540), nhưng sai mà rất chắc chắn nhiều hơn hẳn (9,5% so với 1,3% số câu; mục 3b.6). App mặc định v1 để tránh lỗi tự tin của v2; v2 vẫn chọn được. Hiệu chỉnh nhiệt độ (4.6) là cách giảm lỗi tự tin này mà không phải bỏ v2.
- **Hai chế độ thêm ngày 30/11, chưa làm mặc định.** Trên 304 câu đó, bản ghép v1 + v2 đạt UA 0,660, cao hơn cả v1 và v2 (3b.6). Nhóm chưa đổi mặc định vì chưa đo trên ghi âm thật, và lựa chọn cách ghép được đưa ra sau khi thấy chính 304 câu này. Bước tiếp theo là thu một tập ghi âm thật có nhãn rồi so cả năm chế độ trên đó.

### 3b.3 Pipeline
![Hình 8. Pipeline của app: mỗi cửa sổ có tiếng nói được chấm riêng; đường xác suất được làm mượt; cao độ tính song song để vẽ panel 1.](build/figures/app.png)

Các bước xử lý (Hình 8):

1. Âm thanh được chuyển về 16 kHz, một kênh. File dài hơn 120 giây chỉ được phân tích 120 giây đầu.
2. Cắt cửa sổ trượt. **Mỗi cửa sổ được encode riêng.** Nếu cửa sổ cuối chưa chạm cuối file thì thêm một cửa sổ khớp với cuối file.
3. Bỏ các cửa sổ không có tiếng nói (xem dưới).
4. Model cho xác suất từng cửa sổ.
   - Đường xác suất được **làm mượt 3 điểm**: mỗi điểm là trung bình của chính nó và hai cửa sổ kề bên, bỏ qua cửa sổ không được chấm.
   - Đầu và cuối file giữ giá trị của cửa sổ được chấm gần nhất.
5. Cao độ tính bằng thuật toán pYIN của thư viện librosa (65–600 Hz). Chỉ giữ frame có tiếng, bỏ điểm lệch quá 0,4 quãng tám so với trung vị cục bộ, bỏ các đoạn ngắn hơn 5 frame.
6. Vẽ bằng Plotly.

**Lọc im lặng và tiếng ồn.** Một cửa sổ được chấm khi đạt cả hai điều kiện:
- Ít nhất 40% khung 25 ms có RMS trên ngưỡng tương đối của file: 10% mức của các khung to (phân vị 95), nhưng không thấp hơn -50 dBFS.
- **Ngưỡng tuyệt đối:** phân vị 95 của RMS các khung trong cửa sổ đạt từ -42 dBFS trở lên.

Hai trường hợp biên:
- Không cửa sổ nào đạt cả hai điều kiện (thường là một câu ngắn có khoảng lặng): app chấm các cửa sổ đạt ngưỡng tuyệt đối. Dòng thông tin ghi rõ điều này.
- Không cửa sổ nào đạt ngưỡng tuyệt đối: app **không trả nhãn** mà báo "Không phát hiện tiếng nói".

Đây chỉ là lọc theo năng lượng. Tiếng ồn to hơn -42 dBFS (quạt, nhạc nền) vẫn được chấm như tiếng nói.

**Tab thời gian thực:**
- Micro gửi âm thanh mỗi 0,5 giây. Cứ mỗi 1 giây âm thanh mới, app chấm cửa sổ gần nhất (2 giây với v1, 3 giây với v2). Giữ tối đa 120 giây.
- Lúc đầu cửa sổ chưa đầy: lần chấm ở giây thứ 1 dùng 1 giây âm thanh, ở giây thứ 2 dùng 2 giây (v2). Không đệm.
- Cùng bộ lọc tiếng nói như trên. Ngưỡng tương đối tính trên phần đã nghe. Nhờ ngưỡng tuyệt đối, những giây đầu chỉ có tiếng ồn nhỏ không được chấm.
- Không làm mượt.
- Phần cuối chưa đủ 1 giây khi dừng ghi thì không được chấm.
- **Độ trễ chưa đo.** Ước lượng: mỗi điểm được đặt ở giữa cửa sổ, nên hiện ra muộn ít nhất nửa cửa sổ (1 giây với v1, 1,5 giây với v2), cộng thời gian chạy model. v2 chạy trên CPU chậm hơn v1; chưa đo cụ thể.

### 3b.4 Bài học thiết kế
- **Thử cách nhanh hơn và bỏ:** chạy emotion2vec một lần trên cả file rồi lấy trung bình frame theo cửa sổ. Cách này nhanh hơn, nhưng mỗi frame thấy ngữ cảnh của cả file và bước chuẩn hoá tính trên cả file, khác lúc train.
  - Ghi chép kế hoạch của nhóm có ghi một lần thử trên câu ghép của speaker 2: P(angry) ở đoạn giận thấp hơn hẳn khi encode cả file.
  - Lần thử đó không còn code hay kết quả được lưu, nên báo cáo không dẫn số. Muốn dùng làm bằng chứng thì phải đo lại.
- **Cửa sổ 3 giây của v2** bằng độ dài đoạn cắt ngẫu nhiên khi fine-tune ExHuBERT. Đây là lý do chọn 3 giây.
  - E1 không phải lý do. E1 đo ExHuBERT **zero-shot**, không phải model đã fine-tune. Trong E1, ngay cả đoạn 3 giây cũng bị xem là kích động nhiều hơn hẳn nguyên câu khoảng 10 giây (FLEURS tiếng Việt: 24,1% so với 2,8%).
  - App **không ép** cửa sổ 3 giây ở mọi chỗ. File ngắn hơn 3 giây được chấm nguyên đoạn (mục 3b.6). Tab thời gian thực chấm 1 giây, rồi 2 giây ở đầu (mục 3b.3).
- **Cửa sổ 2 giây của v1** gần độ dài thường gặp của câu ViSEC (khoảng 2 giây, mục 0.2). Chưa so với độ dài cửa sổ khác.

### 3b.5 Ca thành công và ca thất bại
Hai câu mẫu đi kèm app, ghép neutral → angry → neutral. Hai người nói này không có trong dữ liệu train của app.

| Câu mẫu | v1 (emotion2vec) | v2 (ExHuBERT) |
|---|---|---|
| Speaker 2 | Bắt được đoạn giận | Bắt được đoạn giận |
| Speaker 15 (ca thất bại) | **Bỏ sót đoạn giận** | Bắt được đoạn giận |

- Với speaker 15, probe emotion2vec của đánh giá 5 fold chỉ nhận đúng 3/18 câu angry.
- Số này là của **baseline ban đầu ở 2.1** (C = 1, không cân bằng lớp). Classifier của app (C = 0,1, cân bằng lớp, không train trên hai người này) cũng chỉ nhận đúng **2/18** câu angry của speaker 15, so với 23/28 câu angry của speaker 2, khi chấm nguyên câu. Vậy ca thất bại khớp với điểm yếu của v1 trên người nói này, không phải do cách cắt cửa sổ.

### 3b.6 Giới hạn
- Câu mẫu thành công được **chọn**, không đại diện cho mọi người nói.
- **Ranh giới cảm xúc bị trễ và mờ (ước lượng, chưa đo).**
  - Mỗi điểm phụ thuộc một cửa sổ 2–3 giây. Làm mượt 3 điểm nới thêm một bước mỗi bên.
  - Vùng âm thanh ảnh hưởng tới một điểm: khoảng 2,5 giây với v1 (2 + 2 × 0,25) và 5 giây với v2 (3 + 2 × 1).
  - Nên ranh giới có thể lệch hoặc mờ cỡ nửa vùng đó: khoảng ±1,25 giây với v1, ±2,5 giây với v2. Chưa đo trên câu ghép có mốc ranh giới đã biết.
- UA trên ViSEC chỉ 0,502 (v1) và 0,595 (v2), nên đường xác suất còn nhiễu, nhất là giữa happy và neutral.
- Đoạn ghi âm ngắn hơn cửa sổ được chấm nguyên trạng, **không đệm số 0**, vì phần đệm làm thay đổi biểu diễn (mục 4.3). Đo bằng v2 trên các câu ngắn hơn 3 giây của speaker 2 và 15 (304 câu, model app chưa thấy hai người này), với ba cách dựng input:

| Cách dựng input | UA |
|---|---|
| A: chuẩn hoá, không đệm (app hiện tại) | 0,616 |
| B: chuẩn hoá rồi đệm lên 3 giây (giống lúc train) | 0,585 |
| C: đệm sóng âm thô lên 3 giây rồi chuẩn hoá (app trước 03/11) | 0,602 |

  - B - A = -0,032, KTC 95% [-0,075; +0,010] (bootstrap theo câu; chỉ có 2 người nói nên khoảng này còn lạc quan). Chưa kết luận được cách nào tốt hơn; không đệm ít nhất là không tệ hơn.
  - Nguồn số liệu của Phần 3b: Phụ lục C.
  - **v1 trên cùng 304 câu** (chấm nguyên câu như v2 ở dòng A):

| Chế độ, 304 câu | UA | ECE | Sai với độ tin cậy > 0,8 |
|---|---|---|---|
| v1 (emotion2vec) | 0,540 | 0,063 | 1,3% |
| v2 (ExHuBERT), dòng A | 0,616 | 0,122 | 9,5% |
| v2 hiệu chỉnh, T = 2,23 | 0,616 | 0,085 | 0,0% |
| **Ghép v1 + v2** (như app) | **0,660** | 0,083 | 0,7% |
| Ghép v1 + v2 hiệu chỉnh (dự định ban đầu) | 0,628 | 0,144 | 0,0% |

  - v2 - v1 = +0,077 UA, KTC 95% [+0,007; +0,150] (bootstrap theo câu, chỉ 2 người nói nên còn lạc quan). v2 hơn ở happy và neutral, ngang ở angry và sad.
  - Nhưng v2 sai mà rất chắc chắn ở 9,5% số câu, v1 chỉ 1,3%. Đây là cùng kiểu lỗi đã thấy trên ghi âm thật (dưới).
  - 77/304 câu dài hơn 2 giây; trong app, v1 chấm các câu này bằng cửa sổ 2 giây, ở đây chấm nguyên câu.
  - **Bản ghép v1 + v2** (Hình 9) hơn v1 +0,120 UA [+0,056; +0,188] và hơn v2 +0,043 [+0,012; +0,078] (cùng bootstrap). Dự định ban đầu là ghép v1 với v2 đã hiệu chỉnh, để v2 tự tin quá mức không lấn át. Nhưng v2 đã hiệu chỉnh quá phẳng, nên trung bình thành thiếu tự tin (ECE 0,144) và UA thấp hơn. Vì vậy app dùng bản ghép thường. Lựa chọn này được đưa ra sau khi thấy 304 câu này, nên số 0,660 là lạc quan.

![Hình 9. UA của các chế độ app trên 304 câu ViSEC ngắn hơn 3 giây của speaker 2 và 15 (app chưa thấy hai người này). Chưa đo trên ghi âm thật.](build/figures/appmodes.png)

- **Cửa sổ không có tiếng nói không được chấm** (cách lọc ở mục 3b.3). Lý do: mỗi cửa sổ được chuẩn hoá riêng, nên nếu chấm thì tiếng ồn bị khuếch đại và bị phân loại như tiếng nói.
  - Trước 29/11, điều này chỉ đúng một phần. Khi không cửa sổ nào đủ tiếng nói, app chấm hết mọi cửa sổ, nên file toàn im lặng hay toàn tiếng ồn vẫn ra một cảm xúc. App cũng chưa có ngưỡng tuyệt đối. Đã sửa (Phụ lục B).
- **Giọng thu thật (ngoài ViSEC).** Nhóm thử ba đoạn ghi âm bằng micro:

| Đoạn ghi âm | Nhãn | v2 (ExHuBERT) | v1 (emotion2vec, 4 lớp) |
|---|---|---|---|
| 73 (1,8 giây) | chưa gán | sad 0,927 | angry 0,56 |
| 75 (5,9 giây) | happy | **angry 0,667** (sai) | happy 0,281 (đúng, gần như hoà với neutral 0,267 và sad 0,260) |
| 76 (10,3 giây) | sad | **happy 0,823** (sai) | sad 0,395 (đúng) |

Số trong bảng là khi chấm mọi cửa sổ, không bỏ cửa sổ im lặng. File ghi âm là ghi âm cá nhân nên không đưa lên repo.

  - **Nhãn:** được nhập tay, kèm đường dẫn từng file, khi chấm các đoạn ghi âm. Repo không ghi ai gán nhãn, và gán theo ý định của người nói hay do người nghe gán. Không có người gán thứ hai. Nên coi đây là nhãn chưa kiểm.
  - **File kết quả có lỗi đã biết.** Cột ghi nhãn từng cửa sổ ghi nhầm cửa sổ không được chấm thành angry. Code chấm đã sửa (ghi dấu gạch ngang cho cửa sổ không được chấm), nhưng file kết quả chưa tạo lại, vì phải nạp model. Nhãn từng cửa sổ trong file là sau khi làm mượt 3 điểm. File cũng được tạo trước khi app có ngưỡng tuyệt đối.
  - **v2 sai và rất tự tin,** nhưng số cửa sổ không phải số quan sát độc lập. Cả 9 cửa sổ của đoạn 75 ra angry, cả 9 cửa sổ của đoạn 76 ra happy. Cửa sổ 3 giây chồng lên nhau: đoạn 75 dài 5,9 giây nên chỉ chứa khoảng 2 cửa sổ không chồng nhau, đoạn 76 (10,3 giây) khoảng 3.
  - **Bỏ cửa sổ im lặng có đổi kết quả của đoạn 75.** Chỉ 12/16 cửa sổ v1 được chấm. P(angry) của v1 4 lớp tăng từ 0,192 lên 0,255 (happy vẫn cao nhất, 0,279). v1 angry / không angry tăng từ 0,399 lên 0,491 (vẫn là "không angry"). Đoạn 73 và 76 không đổi, vì mọi cửa sổ đều được chấm. v2 không đổi ở cả ba đoạn.
  - **Giải thích khả dĩ (chưa kiểm):** v2 giữ nguyên 24 tầng gốc của ExHuBERT, nhưng train 24 tầng mở rộng (bằng số tầng gốc), projector và đầu phân loại trên 4.920 câu ViSEC. Phần được train vẫn rất lớn, đủ để học cả những dấu hiệu riêng của ViSEC (cách thu, cách mix, lối diễn trong phim). v1 giữ nguyên toàn bộ emotion2vec và chỉ học một bộ phân loại tuyến tính, nên ít chỗ để khớp theo miền ViSEC hơn.
  - Các quan sát hợp với giải thích này, nhưng không chứng minh được nó:
    - Model 5 fold của v2 tự tin quá mức ngay trên ViSEC (ECE 0,178, mục 4.1).
    - Model 5 fold của v2 đoán 19,2% câu happy thành angry, chỉ sau nhầm sang neutral (30,5%). Đoạn 75 (happy) cũng bị v2 đoán angry.
    - Không dùng E1 làm bằng chứng ở đây, vì E1 đo ExHuBERT zero-shot, không phải model đã fine-tune.
  - **Giới hạn:** chỉ 3 đoạn ghi âm, 2 đoạn có nhãn, và nhãn chưa kiểm. Cần một bộ vài chục câu thu thật, nhãn do người khác gán độc lập, để đo UA ngoài miền.
- Vì vậy UA trong báo cáo là UA **trên ViSEC** (giọng diễn trong phim). Model tốt nhất trên ViSEC chưa chắc là model tốt nhất ngoài đời.
- App phân tích một người nói. Phân tích hội thoại nhiều người là hướng phát triển (Phần 5).


---

## Phần 4. Phân tích sâu ExHuBERT và cải tiến (20%)

Giải pháp được chọn để phân tích sâu là **ExHuBERT fine-tune** (mục 2.2). Các mục 4.1–4.4 dùng kết quả 1 seed của Phần 3a. Mục 4.5 chạy lại các cải tiến với 3 seed. Số của mục 4.1–4.5 được tính lại bằng một script kiểm tra lại chung; số của mục 4.6 do một script riêng tính. Tên script và file kết quả ở Phụ lục C.

### 4.1 Model sai ở đâu
**Ma trận nhầm lẫn** (Hình 10; hàng là nhãn thật, %, gộp 5 fold; vẽ từ dự đoán từng câu của ExHuBERT 1 seed và của bản ghép ở 3a.7):

![Hình 10. Ma trận nhầm lẫn của ExHuBERT fine-tune (trái) và bản ghép ExHuBERT + wav2vec2-vi (phải).](build/figures/cm.png)

- **Happy là lớp yếu nhất:** 31% câu happy bị đoán thành neutral, 19% thành angry.
- **Neutral bị kéo về cả ba phía**, mỗi phía 16–19%.
- **Lỗi không tập trung ở trục kích động.** 61% lỗi là nhầm mức kích động (kích động cao: angry, happy; thấp: neutral, sad). Nếu sai ngẫu nhiên sang 3 lớp còn lại thì tỉ lệ này đã là 2/3 (67%), nên mức 61% là bình thường, không cho thấy model yếu riêng ở trục kích động.

**Theo độ dài câu** (UA gộp):

| Độ dài | Số câu | Tỉ lệ câu của speaker 0 | UA ExHuBERT | UA ExHuBERT bỏ speaker 0 | UA wav2vec2-vi |
|---|---|---|---|---|---|
| ≤ 1,5 giây | 1.577 | 49% | **0,543** | 0,611 | 0,560 |
| 1,5–2 giây | 1.330 | 39% | 0,596 | 0,611 | 0,584 |
| 2–3 giây | 1.561 | 56% | 0,594 | 0,643 | 0,629 |
| 3–5 giây | 681 | 7% | 0,575 | 0,586 | 0,618 |
| > 5 giây | 131 | 0% | 0,559 | 0,559 | 0,546 |

- Câu ≤ 1,5 giây có UA thấp nhất, nhưng gần một nửa số câu này là của speaker 0. Bỏ speaker 0 thì nhóm ≤ 1,5 giây chỉ kém nhóm 1,5–3 giây -0,015 [-0,060; +0,029]: không còn khác biệt rõ.

**Theo người nói** (recall từng lớp của ExHuBERT):

| Tập test | angry | happy | neutral | sad | UA |
|---|---|---|---|---|---|
| Fold 0 (chỉ speaker 0) | 0,703 | **0,328** | **0,417** | 0,617 | 0,516 |
| Fold 1–4 (mọi người nói khác) | 0,763 | 0,465 | 0,531 | 0,699 | 0,615 |

- Speaker 0 thấp chủ yếu vì **happy và neutral**, không phải vì angry, dù 58% số câu angry của bộ dữ liệu là của người này.

**Theo giới tính và vùng miền** (UA gộp):

| Nhóm | ExHuBERT | ExHuBERT, bỏ speaker 0 | Bản ghép, bỏ speaker 0 |
|---|---|---|---|
| Nữ | 0,569 | 0,625 | 0,643 |
| Nam | 0,593 | 0,593 | 0,617 |
| Bắc | 0,609 | 0,609 | 0,633 |
| Trung (326 câu) | 0,619 | 0,619 | 0,604 |
| Nam (miền) | 0,555 | 0,601 | 0,629 |

- Speaker 0 là nữ, giọng miền Nam, nên nhóm "nữ" và "miền Nam" khi còn speaker 0 chủ yếu phản ánh speaker 0. Bỏ speaker 0 thì nữ cao hơn nam và chênh lệch vùng miền nhỏ lại. Nhóm miền Trung chỉ có 326 câu, 22 người nói.

**Độ tin cậy của dự đoán:**
- ExHuBERT **tự tin quá mức**: độ tin cậy trung bình 0,75 nhưng accuracy chỉ 0,58 (ECE 0,178). 14,6% số câu bị đoán sai với độ tin cậy trên 0,8.
- wav2vec2-vi đỡ hơn (ECE 0,139). Bản ghép có ECE 0,089, nhưng một phần là hệ quả cơ học: lấy trung bình hai phân phối xác suất thì độ tin cậy giảm. Ghép ExHuBERT với wav2vec2-en cũng giảm ECE còn 0,121. Sau khi hiệu chỉnh nhiệt độ cho từng model (4.6), bản ghép không còn ECE thấp nhất.

### 4.2 Vì sao: các nguyên nhân và mức bằng chứng
Mỗi nguyên nhân được ghi rõ: **đã kiểm**, **bị dữ liệu làm yếu**, hoặc **chưa kiểm được**.

1. **Dữ liệu lệch về người nói (quan sát được, chưa tách được nguyên nhân).**
   - Speaker 0 chiếm 42% dữ liệu và 58% số câu angry. Fold 0 (chỉ speaker 0) thấp nhất: UA 0,516 so với 0,615.
   - Nhưng speaker 0 thấp vì happy và neutral (recall 0,33 và 0,42), còn angry vẫn đạt 0,70 (4.1). Ở fold 0, model chỉ train trên 2.590 câu và 496 câu angry, vì speaker 0 nằm hết ở tập test. Vì vậy câu "model học giận qua một giọng" không được dữ liệu ủng hộ. Điều quan sát được là: model của fold 0 yếu với happy và neutral của speaker 0. Chưa tách được đây là do thiếu giọng speaker 0 lúc train hay do tập train của fold 0 nhỏ hơn hẳn (2.590 so với khoảng 4.300 câu).
2. **Model nghe tiếng Việt thành "kích động" (bị dữ liệu bác đối với model đã fine-tune).**
   - Lệch kích động chỉ rõ ở model **zero-shot**: 81,7% câu bị đoán kích động cao, trong khi thực tế là 51,0%.
   - Sau fine-tune, ExHuBERT đoán 49,6%, gần đúng tỉ lệ thật. Tỉ lệ lỗi nhầm kích động (61%) cũng không cao hơn mức ngẫu nhiên (4.1). Nên E1 không phải nguyên nhân gây lỗi của model đã fine-tune.
3. **Chọn epoch trên tập validation nhỏ (chưa kiểm được).**
   - Validation chỉ có 16–21 người nói. Tương quan giữa UA validation và UA test theo fold là -0,06 (ExHuBERT) và -0,68 (wav2vec2-vi), nhưng đây là tương quan giữa 5 fold. Nó chỉ phản ánh fold nào khó hơn, không trả lời được câu hỏi chọn epoch có giúp hay không.
   - Phép thử đúng là so, trong cùng một fold, epoch được chọn với một số epoch cố định. File kết quả không lưu UA test của từng epoch nên chưa làm được. Mục 4.5 dùng số epoch cố định cho các lần chạy mới.
4. **Câu ngắn bị đệm số 0 (cơ chế có thật, nhưng chưa thấy tác động lên UA).**
   - Khi train và test, câu ngắn hơn 3 giây được đệm số 0 theo hướng dẫn của model card ExHuBERT, rồi lấy trung bình **cả frame đệm** và không truyền attention mask. Mục 4.3 cho thấy cách này làm biểu diễn của câu ngắn khác đi.
   - Nhưng bỏ speaker 0 thì câu ≤ 1,5 giây không còn yếu hơn câu dài hơn (4.1).
   - Phép thử trực tiếp (sau ngày nộp, 3 seed): sửa phần đệm cho ExHuBERT (truyền mask) thay đổi UA của câu ≤ 1,5 giây +0,011 / 0,000 / +0,038, nhưng câu dài hơn 3 giây, vốn không bị đệm, cũng dao động -0,015 / +0,018 / +0,006. Nhiễu do train lại cùng cỡ với tác dụng cần đo, nên chưa thấy tác động của phần đệm lên UA.

### 4.3 Kiểm chứng điểm yếu về phần đệm
Chạy forward với trọng số pretrain thật trên 3 câu ViSEC dài 1,3–1,5 giây, rồi so vector gộp khi đệm lên 3 giây với khi không đệm (cosine; 1,0 là giống hệt):

| Encoder | Code hiện tại (đệm, trung bình mọi frame) | Đệm + mask, trung bình frame thật |
|---|---|---|
| ExHuBERT (layer norm) | 0,49 / 0,87 / 0,97 | **1,000** |
| wav2vec2-base-vi (group norm) | **0,08 / 0,18 / 0,31** | 0,89 / 0,96 / 0,96 |

Phép đo còn có cách thứ ba, đệm nhưng không truyền mask, không đưa vào bảng.

- Với câu ngắn, phần đệm làm biểu diễn **khác đi**, nhất là với wav2vec2-vi.
- **ExHuBERT:** chỉ cần truyền mask là vector gộp giống hệt bản không đệm.
- **wav2vec2-vi:** mask không đủ, vì group norm tính thống kê trên cả phần đệm. Cách đúng là chạy từng câu riêng, không đệm.
- **Giới hạn của phép thử:**
  - Chỉ đo trên 3 câu, với trọng số pretrain chưa fine-tune. Thứ đo được là biểu diễn *khác đi*, chưa phải biểu diễn *kém đi*.
  - Model card của ExHuBERT yêu cầu đệm đủ 3 giây, nên với đầu phân loại gốc thì bản đệm mới là đầu vào giống lúc train. Model đã fine-tune trên ViSEC cũng được train với cùng kiểu đệm nên có thể đã thích nghi.
  - Tác động lên UA chỉ biết được khi chạy lại (mục 4.5).
- **So sánh giữa các model trong Phần 3a:** mọi model dùng cùng cách đệm, nhưng phần đệm tác động khác nhau theo encoder (cosine 0,08 so với 0,49). Vì vậy so sánh giữa ExHuBERT và wav2vec2 có thể bị ảnh hưởng. Chỉ cặp wav2vec2-vi/wav2vec2-en (cùng group norm) là chịu cùng một kiểu tác động.

### 4.4 Cải tiến trong bản 1 seed

| Cải tiến | Cơ sở | Kết quả (1 seed, chênh lệch UA gộp) |
|---|---|---|
| Nhánh cao độ (theo PCM) | Giả thuyết thanh điệu | Không cải thiện, KTC chứa 0 (3a.5) |
| Thay ExHuBERT bằng wav2vec2-vi (pretrain tiếng Việt) | Khớp ngôn ngữ | Ngang ExHuBERT: +0,018 [-0,022; +0,036] (3a.6) |
| **Ghép ExHuBERT + wav2vec2-vi** | Hai model có thể sai ở các câu khác nhau | UA 0,622 (trung bình fold; 0,608 gộp). +0,032 [+0,012; +0,043] so với ExHuBERT, nhưng chỉ **+0,014 [-0,001; +0,041]** so với wav2vec2-vi (3a.7) |

- **Recall từng lớp:**

| Recall | angry | happy | neutral | sad |
|---|---|---|---|---|
| ExHuBERT | 0,728 | 0,419 | 0,492 | 0,666 |
| wav2vec2-vi | 0,718 | 0,408 | 0,560 | 0,692 |
| Bản ghép | 0,748 | 0,454 | 0,534 | 0,699 |

  - So với ExHuBERT, bản ghép tăng ở cả 4 lớp.
  - So với wav2vec2-vi, bản ghép tăng ở angry và happy, gần như bằng ở sad, và **giảm ở neutral** (0,534 so với 0,560).
- **Mức bất đồng:** hai model đoán khác nhau ở 32% số câu (cặp với wav2vec2-en: 38%).
- **Giới hạn trên khi biết chọn đúng model cho từng câu** (oracle): accuracy 0,711, UA 0,710. Phải biết nhãn mới chọn được, nên đây không phải hiệu năng đạt được.
  - Cặp ExHuBERT + wav2vec2-en cũng có oracle gần như vậy (0,706 / 0,704), dù ghép cặp này gần như không tăng.
  - Vậy oracle và tỉ lệ bất đồng chỉ đo mức khác nhau giữa hai model, không chứng minh hai model bổ sung cho nhau.

### 4.5 Cải tiến chạy lại với nhiều seed
Sau ngày nộp, nhóm chạy các cải tiến đề xuất ở bản đầu với **3 seed** (42, 1, 2), 5 fold theo người nói, số epoch cố định (ExHuBERT 4, wav2vec2 9), giữ epoch cuối. Kế hoạch và quy tắc kết luận được viết trước khi chạy: "A hơn B" chỉ khi chênh lệch dương ở mọi seed trên ba góc nhìn (toàn bộ câu, bỏ speaker 0, bỏ fold 1 là fold đã dùng để thử trước); KTC chỉ dùng để mô tả. Một số quyết định được đưa ra sau khi đã thấy seed 42, nên đây vẫn là kết quả hồi cứu.

**Quy tắc này lỏng.** Nếu không có khác biệt thật, mỗi seed dương với xác suất khoảng 1/2, nên cả 3 seed cùng dương với xác suất khoảng 1/8 cho mỗi góc nhìn. Ba góc nhìn dùng chung phần lớn số câu nên tương quan với nhau, không cộng thành ba lần kiểm độc lập. Vì vậy "qua quy tắc" chỉ là điều kiện cần; các kết luận dưới đây còn xét độ lớn của chênh lệch và đối chứng.

**Model đơn và bản ghép** (UA gộp; gộp frame đúng: ExHuBERT truyền mask, wav2vec2 chạy từng câu không đệm):

| Hệ thống | Seed 42 / 1 / 2 | Trung bình ± SD |
|---|---|---|
| ExHuBERT | 0,581 / 0,571 / 0,577 | 0,576 ± 0,005 |
| wav2vec2-vi | 0,611 / 0,588 / 0,577 | 0,592 ± 0,017 |
| wav2vec2-en | 0,551 / 0,543 / 0,537 | 0,544 ± 0,007 |
| Bản ghép ExHuBERT + vi | 0,614 / 0,604 / 0,599 | **0,606 ± 0,008** |

**Các câu hỏi và kết quả** (Hình 11 vẽ từng seed kèm KTC):

| Câu hỏi | Seed 42 / 1 / 2 | Kết luận theo quy tắc |
|---|---|---|
| Bản ghép ExHuBERT + vi - model đơn mạnh hơn (wav2vec2-vi) | +0,003 / +0,016 / +0,022 | **Qua quy tắc**: dương ở mọi seed và cả ba góc nhìn; KTC chứa 0 ở seed 42 |
| Bản ghép ExHuBERT + en - model đơn mạnh hơn (ExHuBERT) | +0,012 / +0,012 / +0,012 | **Qua quy tắc**, nhưng KTC chứa 0 ở cả 3 seed; ghép 2 seed của riêng wav2vec2-en cũng tăng +0,012 |
| **Đối chứng:** ghép hai seed của cùng ExHuBERT hoặc cùng wav2vec2-vi - **lần chạy tốt hơn** (6 cặp) | từ -0,013 đến +0,008, trung bình +0,000 | Không tăng so với lần chạy tốt hơn (mốc này bị lệch, xem dưới) |
| **So hai bản ghép cùng cỡ** (5 seed, hậu kiểm): (ExHuBERT + vi) - (2 seed vi) | +0,004 [-0,004; +0,021] | Chưa hơn: khoảng tin cậy chứa 0 |
| Ghép 2 seed wav2vec2-vi - một lần chạy wav2vec2-vi (5 seed) | +0,009 [+0,007; +0,012] | Lấy trung bình hai lần chạy đã tăng rõ |
| **Đối chứng:** ghép hai seed của cùng wav2vec2-en - lần chạy tốt hơn (3 cặp) | +0,015 / +0,006 / +0,014 | **Tăng**, ngang ghép ExHuBERT + en |
| wav2vec2-vi - ExHuBERT (model đơn) | +0,030 / +0,018 / +0,000 (seed 3, 4: +0,031 / +0,021) | Qua quy tắc (dương ở mọi seed), nhưng seed 2 chỉ +0,0002 và KTC chứa 0 ở 3 seed đầu; hai bên train khác số epoch (9 so với 4) |
| Sửa phần đệm, wav2vec2-vi (không đệm - đệm) | +0,018 / +0,005 / -0,011 | Không nhất quán |
| Sửa phần đệm, ExHuBERT (mask - không mask) | +0,004 / +0,012 / +0,018 | Có xu hướng: dương ở cả 3 seed khi tính toàn bộ, nhưng âm ở seed 2 khi bỏ speaker 0 (-0,007), nên chưa qua quy tắc |
| Ghép đặc trưng (nối embedding hai encoder + MLP) - trung bình xác suất | -0,001 / +0,006 / -0,016 | Không hơn |
| Ghép đặc trưng - đầu MLP trên một encoder, train y hệt | +0,007 / +0,014 / +0,014 | Hơn, nhưng mốc này yếu: đầu MLP trên wav2vec2-vi thấp hơn chính model wav2vec2-vi đã fine-tune ở 2/3 seed. Khi train đầu ghép trên tập validation thay vì tập train, ghép đặc trưng vẫn hơn đầu MLP (+0,008 / +0,013 / +0,019) nhưng kém trung bình xác suất rõ (-0,020 / -0,021 / -0,023) |
| Trung bình có trọng số, stacking, router - trung bình xác suất | từ -0,010 đến +0,009 | Không hơn |
| Chuẩn hoá theo người nói - trung bình xác suất | -0,072 / -0,070 / -0,070 | Kém rõ |

![Hình 11. Chênh lệch UA gộp theo seed, KTC 95% theo người nói, trên ba góc nhìn. Từ trên xuống: sửa phần đệm ExHuBERT; sửa phần đệm wav2vec2-vi; bản ghép - model đơn mạnh hơn; ghép đặc trưng - đầu MLP một encoder; ghép đặc trưng - trung bình xác suất.](build/figures/seeds.png)

- **Ghép ExHuBERT với wav2vec2-vi hơn model đơn mạnh hơn** +0,014 UA gộp (trung bình 3 seed), dương ở mọi seed. **Nhưng chưa phân biệt được phần do hai encoder khác nhau với tác dụng của việc lấy trung bình hai model:**
  - So với "lần chạy tốt hơn", ghép hai lần chạy cùng encoder trông như không tăng (khoảng 0). Mốc này bị lệch: khi hai lần chạy ngang nhau, lần tốt hơn chỉ là lần may mắn hơn (với wav2vec2-vi, cao hơn trung bình khoảng +0,009), nên mức tăng của ghép cùng encoder bị kéo xuống.
  - So thẳng hai bản ghép cùng cỡ (5 seed, hậu kiểm): ghép 2 seed wav2vec2-vi đã tăng +0,009 so với một lần chạy; bản ghép khác encoder chỉ hơn bản ghép 2 seed đó +0,004 [-0,004; +0,021] (bỏ speaker 0: +0,010 [-0,001; +0,022]).
  - KTC chứa cả 0 lẫn toàn bộ mức tăng +0,013: phần do khác encoder có thể bằng 0, cũng có thể là toàn bộ. Bỏ speaker 0 thì nghiêng về dương (+0,010 [-0,001; +0,022]) nhưng vẫn chứa 0.
- **Quy tắc chốt trước với 5 seed.** Trước khi xem seed 3 và 4, nhóm chốt một đại lượng: Δ = trung bình mức tăng khi ghép khác encoder (5 seed) trừ trung bình mức tăng khi ghép hai seed của cùng encoder (20 cặp), cả hai so với model mạnh hơn trong cặp. Kết quả Δ = +0,010 [+0,004; +0,024]; bỏ speaker 0: +0,016 [+0,007; +0,025]; fold 0, 2, 3, 4: +0,012 [+0,007; +0,025]. Theo đúng quy tắc đã chốt, kết luận là "ghép khác encoder bổ sung hơn ghép cùng encoder"; nhóm báo nguyên kết luận này. Ghép khác encoder nhưng khác seed (hậu kiểm, so ngang hàng hơn) cho kết quả tương tự: +0,012 [+0,005; +0,025].
- **Vì sao hai phép so khác nhau.** Δ so mức tăng của ghép cùng encoder với lần chạy may mắn hơn trong cặp, còn mức tăng của ghép khác encoder thì so với một lần chạy bình thường của wav2vec2-vi. Chênh lệch giữa hai mốc này khoảng +0,009, đúng bằng phần Δ vượt quá phép so cùng cỡ. Phép so hai bản ghép cùng cỡ không có lệch này nhưng là hậu kiểm. **Kết luận của nhóm:** bản ghép hơn model đơn, nhưng chưa phân biệt được phần do hai encoder khác nhau với tác dụng của việc lấy trung bình.
- **Với cặp ExHuBERT + wav2vec2-en thì chưa tách được:** ghép hai lần chạy của wav2vec2-en đã tăng tương đương (+0,012). wav2vec2-en là model yếu nhất và các lần chạy của nó bất đồng nhiều nhất (26–30% số câu), nên lấy trung bình có lợi hơn.
- **Giới hạn của đối chứng:** nó được tính sau khi đã có kết quả (hậu kiểm), và mốc "lần chạy tốt hơn" được chọn theo UA test, nên kéo mức tăng của ghép cùng encoder xuống và làm ghép khác encoder trông tốt hơn thực tế.
- **Đối chứng chưa ngang hàng, và cách kiểm lại.** Code train chọn người nói validation theo seed, nên hai seed của cùng một model bị bỏ ra những nhóm người nói khác nhau (16–21 người, 4–16% số câu train), tức là train trên hai tập hơi khác nhau. Trong khi đó, bản ghép khác encoder cùng seed dùng chung một tập train. Để so ngang hàng, nhóm ghép thêm ExHuBERT seed s với wav2vec2 seed s' khác:
  - ExHuBERT + wav2vec2-vi khác seed vẫn tăng +0,014 so với model tốt hơn (bỏ speaker 0: +0,020), trong khi ghép hai seed cùng ExHuBERT +0,002 và cùng wav2vec2-vi -0,002 so với lần chạy tốt hơn. Phép so này vẫn dùng mốc bị lệch ở trên; phép so hai bản ghép cùng cỡ cho kết quả yếu hơn (+0,004, khoảng tin cậy chứa 0).
  - So với một lần chạy trung bình thì ghép hai seed đều có tăng với cả ba encoder; mức tăng lớn nhất ở wav2vec2-en, model dao động mạnh nhất giữa các lần chạy.
  - Với cặp ExHuBERT + wav2vec2-en: tính trên toàn bộ câu thì ngang ghép cùng encoder (+0,010 so với +0,012); bỏ speaker 0 thì hơn rõ (+0,021 so với +0,006). Chưa đủ để kết luận cho cặp này.
- **Mức tăng nhỏ** (khoảng 1,2–1,4 điểm). Độ lệch giữa các seed của model đơn cùng cỡ: wav2vec2-vi dao động 0,577–0,611.
- **Hai lần chạy seed 42 khác nhau:** ở 3a.7 (cách gộp frame cũ, chọn epoch theo validation), bản ghép hơn wav2vec2-vi +0,014; ở đây (gộp frame đã sửa, epoch cố định) chỉ +0,003. Cùng seed mà khác công thức train đã cho số khác, nên một lần chạy không đủ để kết luận (3a.7).
- **Ghép với encoder tiếng Việt hay tiếng Anh tăng tương đương** (+0,014 so với +0,012) so với model đơn mạnh hơn, nên kết quả không cho thấy encoder tiếng Việt quan trọng hơn khi ghép.
- **Model đơn:** wav2vec2-vi hơn ExHuBERT ở 2 seed và gần như hoà ở seed còn lại (+0,030 / +0,018 / +0,0002; cùng dấu với 1 seed ở 3a.6), nhưng ở từng seed KTC đều chứa 0 trừ seed 3, và wav2vec2 được train 9 epoch so với 4 của ExHuBERT. Vì vậy chưa tách được khỏi ngân sách train; chỉ nói được là "không kém".
- **Các cách ghép phức tạp hơn không hơn trung bình xác suất.** Sửa phần đệm: ExHuBERT có xu hướng tăng nhưng chưa qua quy tắc; wav2vec2-vi đổi dấu theo seed.

### 4.6 Hiệu chỉnh độ tin cậy
Mục 4.1 cho thấy ExHuBERT **tự tin quá mức**, và đây cũng là lý do app mặc định v1 (3b.2). Cải tiến này không nhằm tăng UA mà nhằm làm độ tin cậy đáng tin hơn.
- **Cách làm:** hiệu chỉnh nhiệt độ (temperature scaling) [24], kỹ thuật có sẵn, nhóm chỉ áp dụng: chia log-xác suất cho một số T rồi softmax lại. T > 1 làm phân phối phẳng hơn. Argmax không đổi nên **UA không đổi**.
- **Chọn T không nhìn tập test:** T của fold k được chọn (NLL nhỏ nhất) trên dự đoán của 4 fold còn lại, tức là trên người nói khác, rồi áp vào fold k. Dùng dự đoán 1 seed đã lưu, không train lại.

| Hệ thống | T (5 fold) | ECE trước → sau | Sai với độ tin cậy > 0,8 (% số câu) trước → sau |
|---|---|---|---|
| ExHuBERT | 1,51–2,46 | 0,178 → **0,090** | 14,6% → **6,1%** |
| wav2vec2-vi | 1,59–1,68 | 0,139 → 0,021 | 10,3% → 2,0% |
| wav2vec2-en | 2,27–2,65 | 0,243 → 0,023 | 19,5% → 1,5% |
| Bản ghép ExHuBERT + vi | 1,23–1,52 | 0,089 → 0,033 | 7,0% → 3,0% |

![Hình 12. ECE trước và sau hiệu chỉnh nhiệt độ (1 seed, T của mỗi fold chọn trên 4 fold còn lại).](build/figures/calib.png)

- **Kết quả** (Hình 12): cả bốn model đều tự tin quá mức (T > 1). Hiệu chỉnh giảm ECE ở mọi model và giảm mạnh số câu sai mà rất chắc chắn.
- **ExHuBERT vẫn lệch nhất sau hiệu chỉnh** (0,090). T chọn được dao động rộng giữa các fold (1,51–2,46), nên một T chung chưa khớp cho mọi nhóm người nói, nhất là speaker 0.
- **Bản ghép:** trước hiệu chỉnh có ECE thấp nhất, sau hiệu chỉnh thì wav2vec2-vi (0,021) thấp hơn bản ghép (0,033). Vậy ECE thấp của bản ghép ở 4.1 chủ yếu là hệ quả cơ học của việc lấy trung bình, không phải dấu hiệu hai model bổ sung cho nhau.
- **Thử chuyển sang model của app:** áp T = 2,23 (trung bình 5 fold của ExHuBERT) cho model v2 của app trên 304 câu của speaker 2 và 15 (3b.6): ECE 0,122 → 0,085, số câu sai với độ tin cậy > 0,8 từ 9,5% xuống 0%. Model app khác model 5 fold (3 epoch, không validation) và chỉ có 2 người nói, nên đây là kiểm tra sơ bộ. App có chế độ "v2 hiệu chỉnh độ tin cậy" từ 30/11, nhưng **chưa đặt làm mặc định** (3b.2).
- **Giới hạn:** chỉ 1 seed; T một tham số cho mọi lớp; chưa thử trên ghi âm thật.

### 4.7 Tóm tắt các cải tiến
Mọi cải tiến đều là kỹ thuật có sẵn, áp dụng lên ExHuBERT trên ViSEC, đánh giá theo người nói.

| Cải tiến | Nhắm vào | Kết quả | Kết luận |
|-----------|------|-------------------|--------------|
| Nhánh cao độ (PCM [4]) | UA | -0,003 đến +0,005, KTC chứa 0 (1 seed; 3a.5) | Không cải thiện |
| Thay bằng wav2vec2-vi [17] | UA | +0,030 / +0,018 / +0,000 (3 seed; 4.5) | Không kém; chưa tách khỏi số epoch (9 so với 4) |
| Ghép trung bình xác suất ExHuBERT + wav2vec2-vi | UA | 0,606 ± 0,008 UA gộp; +0,014 so với model đơn mạnh hơn, dương ở mọi seed. So hai bản ghép cùng cỡ: +0,004 [-0,004; +0,021]; đối chứng chốt trước +0,010 nhưng mốc bị lệch (4.5) | Hơn model đơn; chưa phân biệt được với tác dụng lấy trung bình |
| Sửa phần đệm | UA | ExHuBERT +0,004 / +0,012 / +0,018; wav2vec2-vi đổi dấu (4.5) | Chưa qua quy tắc |
| Ghép đặc trưng, trung bình có trọng số, stacking, router | UA | Không hơn trung bình xác suất (4.5) | Không dùng |
| Hiệu chỉnh nhiệt độ [24] | Độ tin cậy | ECE 0,178 → 0,090; sai với độ tin cậy > 0,8: 14,6% → 6,1% (1 seed; 4.6) | Có tác dụng trên ViSEC; chưa thử trên ghi âm thật |

---

## Phần 5. Thảo luận, giới hạn và hướng phát triển

### 5.1 Thảo luận
- **Đánh giá theo người nói thay đổi bức tranh.** Chia theo người nói là cách đánh giá chuẩn ở các bộ như MSP-Podcast [7] và IEMOCAP (chia theo session) [11]; đóng góp của nhóm chỉ là áp dụng nó cho ViSEC và đo mức chênh. Các số đã công bố trên ViSEC đều chia theo câu hoặc không nói rõ cách chia. Với ExHuBERT, chia theo câu cao hơn +0,117 UA gộp, và vẫn còn +0,062 khi bỏ speaker 0 (3a.3). Vì vậy so sánh với các bài trước chỉ nên dùng kết quả chia theo câu của nhóm (0,694).
- **Một seed là không đủ cho các hiệu ứng cỡ 1–2 điểm.** Ở seed 42, bản ghép hơn wav2vec2-vi chỉ +0,003; ở seed 2 là +0,022. KTC bootstrap theo người nói của một seed không thể hiện độ dao động này (4.5).
- **Model pretrain tiếng Việt không kém model hướng cảm xúc trên ViSEC:** ngang nhau ở 1 seed; với 3 seed, hơn ở 2 seed và gần như hoà ở seed còn lại, dù ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu. Ghép hai model này hơn model đơn ít (+0,014) nhưng ổn định qua các seed; tuy nhiên so với bản ghép 2 seed của riêng wav2vec2-vi thì chỉ +0,004 (KTC chứa 0), nên chưa phân biệt được với tác dụng lấy trung bình.
- **App:** model có UA cao hơn trên ViSEC (v2) chưa chắc tốt hơn trên giọng thu thật. Nhóm mới có 2 ghi âm có nhãn nên chưa kết luận được (3b).

### 5.2 Giới hạn
- **Dữ liệu:**
  - ViSEC nhỏ (3,18 giờ).
  - Speaker 0 chiếm 42%, nên UA trung bình fold và UA gộp khác nhau; nhóm báo cả hai và báo thêm số khi bỏ speaker 0.
  - Chưa xác minh speaker 0 là một người hay nhiều người bị gộp.
  - Nhiều người nói chỉ có 1–2 cảm xúc, nên cảm xúc liên quan chặt với danh tính người nói.
- **Thống kê:**
  - Phần 2 đến 4.4 chỉ có 1 seed; các so sánh ở 4.5 có 3 seed, một số đối chứng có 5 seed.
  - KTC theo người nói đo độ bất định khi gặp người nói mới, không đo độ dao động khi train lại.
  - Với 5 fold, số fold thắng không đủ để kiểm định (5/5 chỉ cho p = 0,0625).
- **Chọn model:** epoch được chọn trên validation nhỏ (16–21 người nói); chưa kiểm được việc chọn epoch có giúp hay không (4.2).
- **Phần đệm:** biểu diễn của câu ngắn khác đi, nhất là với wav2vec2-vi (4.3); sửa phần đệm chưa cho mức tăng UA nhất quán (4.5).
- **So với các bài đã công bố:** không cùng fold, không cùng seed. Chênh lệch dưới khoảng 2 điểm không đủ để kết luận.
- **E1:** trong FLEURS, ngôn ngữ còn lẫn với người đọc, và chênh lệch chỉ có ở đoạn 3 giây, nên chưa tách được tác dụng của thanh điệu.
- **App:** đánh giá trên ghi âm thật mới có 2 câu có nhãn.

### 5.3 Hướng phát triển
1. **Kiểm chứng trên bộ dữ liệu khác,** với protocol viết trước khi chạy. Nhóm đang làm tiếp hướng này với một bộ dữ liệu tiếng Thái, để kiểm tra kết quả ghép hai encoder có lặp lại không.
2. **Thử các cải tiến rút từ tài liệu** theo thứ tự ưu tiên ở mục 1.7: kiểm nhánh cao độ có dùng F0 không và chuẩn hoá cao độ biết thanh điệu (ý tưởng 2), adapter nhẹ thay cho 24 tầng bản sao (ý tưởng 6), tách đặc trưng người nói theo Emo-DNA (ý tưởng 1). Mỗi ý tưởng đánh giá theo người nói, 3 seed, quy tắc chốt trước như mục 4.5.
3. **Encoder tiếng Việt lớn hơn,** như PhoWhisper hoặc wav2vec2-large tiếng Việt. Nhóm mới thử encoder tiếng Việt cỡ base (95M).
4. **Đo các chế độ mới của app trên ghi âm thật:** app đã có chế độ v2 hiệu chỉnh và chế độ ghép v1 + v2 (3b.2), nhưng mới đo trên 304 câu ViSEC.
5. **App:** thu thêm ghi âm thật có nhãn để chọn model mặc định; app nhiều người nói bằng FastDiar ([GitHub](https://github.com/microsoft/fastdiar), Microsoft, 10/2026), tách hội thoại theo người nói rồi nhận cảm xúc cho từng người.

---

## Phụ lục A. Thay đổi so với bản nộp 15/11/2026
Bản này sửa các lỗi nhóm tự rà lại sau ngày nộp. Bản nộp đầu tiên được giữ nguyên trong repo (tên tag ở Phụ lục C).
- **Sửa sai:** mô tả kiến trúc ExHuBERT (1.4, 2.2); mô tả model v2 của app ("fine-tune cả encoder", 3b); một số con số không khớp giữa các mục và giữa báo cáo với slide.
- **Mốc so sánh của bản ghép:** báo cả so với model đơn mạnh hơn, không chỉ so với ExHuBERT (3a.7, 4.4).
- **Phần 4:** dùng ma trận nhầm lẫn của chính ExHuBERT; viết lại mục "Vì sao", mỗi nguyên nhân ghi rõ đã kiểm hay chưa; thêm kết quả 3 seed và đối chứng ghép cùng model (4.5).
- **Phần 1:** sửa khoảng trống nghiên cứu về cao độ, phần trong nước, và vài chỗ đọc bài gốc quá tay.
- **App:** sửa lỗi gán cảm xúc cho đoạn im lặng hoặc tiếng ồn.
- Số liệu được tính lại bằng một script kiểm tra lại chung (Phụ lục C).
- **Bổ sung trong bản 30/11:** họ tên đầy đủ và MSHV; hiệu chỉnh độ tin cậy (4.6); đo v1 trên 304 câu và recall angry của classifier app (3b.5, 3b.6); ghi rõ các lựa chọn hồi cứu (0.3); sửa vài kết luận quá mạnh (3a.2, 4.5) và phần trong nước của Phần 1 (1.6).
- **Tự review theo năm mục (30/11):** nêu rõ các cải tiến là kỹ thuật có sẵn và trích [24] (0.4, 4.6); chốt một con số chính cho bản ghép (0.4); thêm cách giải thích rò rỉ theo clip, cảnh (3a.3), giới hạn của bootstrap khi speaker 0 chiếm 42% (0.3) và của quy tắc "dương ở mọi seed" (4.5); thu hẹp kết luận về nhánh cao độ (3a.5, 3a.8); thêm bảng tóm tắt Phần 4 (4.7); sửa nguồn số của Phần 4 và nguồn Hình 10.
- **App (30/11):** thêm hai chế độ "v2 hiệu chỉnh độ tin cậy" và "ghép v1 + v2", đo trên 304 câu ViSEC; mặc định vẫn là v1 (3b.2, 3b.6).

## Phụ lục B. Sửa app sau bản nộp 15/11
Các lỗi dưới đây được sửa ngày 29/11 trong code của app. Nhóm thử bằng một script giả lập: lấy các hàm xử lý tín hiệu của app, thay model bằng hàm giả, nên không tải model. Không chấm lại các đoạn ghi âm thật (3b.6) và không mở app.

| Trường hợp thử | Trước khi sửa | Sau khi sửa |
|---|---|---|
| File toàn số 0 (3 giây) | Chấm 5/5 cửa sổ, ra một cảm xúc | Báo "Không phát hiện tiếng nói" |
| Chỉ có tiếng ồn -45 dBFS (6 giây) | Chấm mọi cửa sổ (17/17 với v1, 9/9 với v2) | Báo "Không phát hiện tiếng nói" |
| 3 giây im lặng rồi 4 giây tiếng nói giả | Bỏ các cửa sổ im lặng (13/21 với v1) | Như trước |
| File có đúng 1 cửa sổ (ngắn hơn cửa sổ, ví dụ 0,6 giây) | Số mốc thời gian và số dòng xác suất lệch nhau (3 so với 5), bước vẽ báo lỗi | Chạy được |
| File có đúng 2 cửa sổ (2,25 giây với v1, 3,25 giây với v2) | Lỗi ở bước làm mượt 3 điểm | Chạy được |
| Đuôi file 20,9 giây với v2 | Cửa sổ cuối kết thúc ở giây 20,0 | Thêm cửa sổ kết thúc ở giây 20,9 |
| Tab thời gian thực: 2 giây tiếng ồn -45 dBFS rồi nói | Chấm cả 2 giây tiếng ồn | Không chấm 2 giây tiếng ồn |
| Tab thời gian thực: chunk rỗng | Báo lỗi giá trị đầu vào | Bỏ qua chunk |
| Tab thời gian thực: chunk int16 gần im lặng (giá trị -1 đến 1) | Nhận dạng int16 theo biên độ nên không chia 32768, thành tiếng to hết cỡ | Nhận dạng theo kiểu dữ liệu |
| File trọng số của v2 thiếu một tensor đã train | Vẫn nạp, tensor đó giữ giá trị gốc mà không báo | Báo lỗi, liệt kê khoá thiếu |

- **Kiểm tra khi nạp v2:** trước đây app nạp trọng số ở chế độ không chặt, chỉ kiểm khoá thừa. Giờ app đóng băng model đúng như lúc fine-tune (24 tầng gốc của ExHuBERT và khối CNN trích đặc trưng). Mọi tham số còn train được, đúng tập tham số được lưu sau khi train, phải có trong file. Chỉ được thiếu các tensor đóng băng, lấy từ model gốc.
- Dòng thông tin dưới kết quả giờ ghi cách tính cảm xúc tổng, việc làm mượt, và trường hợp phải nới bộ lọc.
- Code chấm các đoạn ghi âm thật giờ ghi dấu gạch ngang cho cửa sổ không được chấm.

## Phụ lục C. Truy vết số liệu và mã nguồn
Toàn bộ code, kết quả và hướng dẫn chạy nằm trong repository của nhóm; cách chạy ghi ở README.md và code/EXHUBERT.md. Bảng dưới liệt kê, cho từng mục, script tạo ra số liệu và file kết quả chứa số đó. Đường dẫn tính từ thư mục gốc của repo; script nằm trong code/scripts/, file kết quả nằm trong code/results/, trừ khi ghi khác.

| Mục | Nội dung | Script | File kết quả |
|---|---|---|---|
| 0.3 | Chia 5 fold theo người nói (dùng chung cho mọi thí nghiệm) | 16_make_folds.py | folds_visec.csv |
| 0.3, 3a.3 | Cỡ tập train theo fold; phần chênh lệch theo câu/theo người nói do speaker 0 | 34_report_recheck.py | report_recheck.md, mục A5 |
| 1.1, 1.2 | Hai lần tìm tài liệu, lọc venue, sàng tiêu đề, gom và đếm bài theo hướng | literature/scripts/, từ 00_isca_interspeech_index.py đến 07_lit_search.py | literature/raw/, literature/candidates.csv, literature/venue_ranks.csv, literature/screened_2024_2026.csv, literature/shortlist.csv, literature/direction_counts_by_year.csv |
| 1.3–1.7 | Quy tắc chọn 5 bài và chấm điểm các hướng; tóm tắt từng bài theo template 8 mục; phân tích chéo | literature/scripts/08_score_directions.py | literature/top5_methods.md, literature/summaries/ (bài 03, 09, 12, 13, 14, 15), literature/analysis_top5.md |
| 2.1, 3a.1 | emotion2vec: trích embedding, baseline LogisticRegression (C = 1), dò theo tầng (C = 0,1) | 02_extract_embeddings.py, 04_cv_eval.py, 05_extract_layer_embeddings.py, 07_layerwise_probe.py | cv_predictions.csv (baseline), layerwise_probe.csv (bảng 2.1) |
| 2.2 | Sửa code ExHuBERT cho transformers mới (lớp attention, import DeepSpeed) | exhubert_common.py | — |
| 2.2, 3a.2 | ExHuBERT zero-shot, hiệu chỉnh không cần nhãn, dò theo tầng | 12_exhubert_zeroshot.py, 13_exhubert_calibration.py, 14_extract_exhubert_layers.py, 15_exhubert_layer_probe.py | exhubert_zeroshot.csv, exhubert_calibration.csv, exhubert_layer_probe.csv |
| 2.2 | ExHuBERT fine-tune 5 fold; UA gộp zero-shot và fine-tune | 17_finetune_exhubert.py, 20_compare_finetune.py, 34_report_recheck.py | exhubert_finetune_preds.csv, finetune_comparison.csv, report_recheck.md mục A7 |
| 2.2 | Fine-tune hơn emotion2vec 5/5 fold, +6,6 điểm UA theo fold | — (ghi chép thí nghiệm, không có file kết quả riêng) | code/EXHUBERT.md §5d |
| 3a.2 | Tỉ lệ zero-shot đoán kích động cao theo độ dài câu | 51_report_calibration_v1.py | report_calibration_v1.md, mục 3 |
| 3a.3 | Chia theo câu (cùng công thức fine-tune, đổi cách chia) | 17_finetune_exhubert.py (chế độ chia theo câu), 34_report_recheck.py | exhubert_finetune_utt_preds.csv, report_recheck.md mục A5, A7 |
| 3a.4, 3b.4 | E1: ExHuBERT zero-shot trên VIVOS và FLEURS; KTC tính lại | 18_exhubert_neutral_reference.py, 34_report_recheck.py | exhubert_neutral_reference.csv, report_recheck.md mục A8 |
| 3a.5 | Nhánh cao độ, 3 biến thể | 17_finetune_exhubert.py (biến thể cao độ), 20_compare_finetune.py, 34_report_recheck.py | exhubert_finetune_pitch_linear_utt_preds.csv, exhubert_finetune_pitch_cnn_utt_preds.csv, exhubert_finetune_pitch_cnn_spk_preds.csv, report_recheck.md mục A3 |
| 3a.6 | wav2vec2-base tiếng Việt và tiếng Anh | 19_finetune_wav2vec2.py, 20_compare_finetune.py, 34_report_recheck.py | w2v2_vi_finetune_preds.csv, w2v2_en_finetune_preds.csv, report_recheck.md mục A4 |
| 3a.7 | Ghép ExHuBERT + wav2vec2-vi; đối chứng ghép với wav2vec2-en | 21_ensemble.py, diagnose_preds.py, diagnose_pairs.py, 34_report_recheck.py | ensemble_exhubert_w2v2vi_preds.csv, diagnose_exhubert_w2v2vi.txt, diagnose_exhubert_w2v2en.txt, diagnose_pairs_vi_en.txt, report_recheck.md mục A1 |
| 3a.8 | Bảng tổng các hệ thống fine-tune 1 seed | 20_compare_finetune.py | finetune_comparison.csv |
| 3b.1, 3b.3 | App: cửa sổ trượt, lọc im lặng và tiếng ồn, làm mượt 3 điểm, cao độ | code/app.py | — |
| 3b.2 | Model v1 của app (emotion2vec + LogisticRegression, 4 lớp và angry/không angry) | 06_train_app_models.py | UA 0,502: layerwise_probe.csv, dòng block 8 |
| 3b.2 | Model v2 của app (train trên mọi người nói trừ speaker 2 và 15, 3 epoch, giữ epoch cuối) | 17_finetune_exhubert.py với FINAL=1 EPOCHS=3 | Danh sách người nói: folds_visec.csv |
| 3b.4 | Lần thử encode cả file (không dẫn số) | — | PLAN.md (ghi chép kế hoạch) |
| 3b.5 | Câu mẫu của app; recall angry của speaker 15 và speaker 2 | 04_cv_eval.py, 51_report_calibration_v1.py | code/examples/ghep_neutral_angry_neutral_spk2.wav, code/examples/ghep_neutral_angry_neutral_spk15_that_bai.wav, cv_predictions.csv (3/18), report_calibration_v1.md mục 2 (2/18 và 23/28) |
| 3b.6 | Ba cách dựng input cho câu ngắn: A, B | measure_short_ua.py | short_ua_A_vs_B.csv |
| 3b.6 | Ba cách dựng input cho câu ngắn: C | 23_app_padding.py | app_padding_spk2_15.csv |
| 3b.6 | v1, v2, v2 hiệu chỉnh và hai bản ghép trên 304 câu | 51_report_calibration_v1.py | report_calibration_v1.md, mục 2 và 2b |
| 3b.6 | Ba đoạn ghi âm thật (nhãn nhập tay theo cặp nhãn=đường_dẫn) | 24_app_recordings.py | app_recordings.csv, dòng skip_silence = False; cột window_preds có lỗi đã nêu ở 3b.6 |
| 3b.6 | v2 đoán 19,2% câu happy thành angry | 17_finetune_exhubert.py | exhubert_finetune_preds.csv |
| 4.1–4.4 | Ma trận nhầm lẫn, theo độ dài, theo người nói, giới tính và vùng miền, độ tin cậy, chọn epoch, oracle | 34_report_recheck.py | report_recheck.md, mục B1, B2, B5 |
| 4.1 | Hình 10 (ma trận nhầm lẫn) | report/build/make_figures.py | exhubert_finetune_preds.csv, ensemble_exhubert_w2v2vi_preds.csv |
| 4.2 | Sửa phần đệm, UA theo nhóm độ dài câu (3 seed) | 34_report_recheck.py, 35_matched_control.py | report_recheck.md mục B2c, matched_control.md mục 2 |
| 4.3 | Cosine giữa vector gộp khi đệm và khi không đệm | 22_padding_cosine.py | padding_cosine.csv (có thêm cột đệm không truyền mask) |
| 4.5 | Kế hoạch và quy tắc kết luận viết trước khi chạy | — | paper/PROPOSAL.md §5.3–5.7, paper/PILOT_AB.md |
| 4.5 | Model đơn và bản ghép, 3 seed, số epoch cố định, giữ epoch cuối, gộp frame đúng | 17_finetune_exhubert.py, 19_finetune_wav2vec2.py (cả hai với KEEP=last, POOL=masked_mean), 25_step3_compare.py, 29_seeds_compare.py, 34_report_recheck.py | exhubert_finetune_pool_masked_mean_last_preds.csv, w2v2_vi_finetune_pool_masked_mean_last_preds.csv, w2v2_en_finetune_pool_masked_mean_last_preds.csv và các file cùng tên có thêm hậu tố seed1 đến seed4; step5_seed_systems.csv, step5_seed_pairs.csv (5 seed: hai file cùng tên có hậu tố s42-1-2-3-4); report_recheck.md mục "Kết quả sau ngày nộp" |
| 4.5 | Ghép đặc trưng (nối embedding + MLP) và đầu MLP một encoder | 26_extract_fold_features.py, 27_fusion.py, 28_step4_compare.py, 30_step4_seeds.py | các file có tên bắt đầu bằng fusion_train (đầu ghép train trên tập train) và fusion_val (train trên tập validation); step5_fusion_seed_systems.csv, step5_fusion_seed_pairs.csv |
| 4.5 | Trung bình có trọng số, stacking, router | 33_pilot_ab.py | pilot_ab_systems.csv, pilot_ab_pairs.csv, pilot_ab_accuracy.csv |
| 4.5 | Đối chứng ngang hàng (ghép khác seed) | 35_matched_control.py | matched_control.md |
| 4.5 | So hai bản ghép cùng cỡ, 5 seed | 49_ensemble_vs_ensemble.py | ensemble_vs_ensemble.md |
| 4.5 | Hình 11 (chênh lệch theo seed) | report/build/make_figures.py | step5_seed_pairs.csv, step5_fusion_seed_pairs.csv (dòng train trên tập train) |
| 4.6 | Hiệu chỉnh nhiệt độ 5 fold; áp T = 2,23 cho model v2 của app | 51_report_calibration_v1.py | report_calibration_v1.md, mục 1 và 2 |
| Phụ lục A | Bản nộp đầu tiên; số liệu tính lại | 34_report_recheck.py | Tag git submitted-2026-11-15; report_recheck.md |
| Phụ lục B | Sửa app ngày 29/11 (nạp v2 kiểm tham số còn train được, đóng băng như lúc fine-tune) | code/app.py | — |
