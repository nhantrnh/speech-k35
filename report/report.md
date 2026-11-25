# Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC

**Đồ án cuối kỳ môn Xử lý tiếng nói, MS HCMUS** · Nhóm: Nhân (trưởng nhóm), Vỹ, Quang · Bản nháp 01/11/2026

> **Bố cục:** Phần 1 (5 bài báo, 30%) nằm ở [literature/report_part1_papers.md](../literature/report_part1_papers.md) và sẽ được ghép vào giữa Phần 0 và Phần 2 khi xuất bản cuối. File này gồm các phần 0, 2, 3, 4, 5.
>
> **Truy vết số liệu:** mọi con số đều lấy từ một file trong [code/results/](../code/results/). Cách chạy ghi ở [README.md](../README.md) và [code/EXHUBERT.md](../code/EXHUBERT.md).

---

## Phần 0. Mở đầu

### 0.1 Bài toán
Nhận dạng cảm xúc tiếng nói (Speech Emotion Recognition, SER): từ một đoạn âm thanh, đoán người nói đang ở cảm xúc nào. Đồ án làm SER cho **tiếng Việt** với 4 lớp: giận (angry), vui (happy), bình thường (neutral), buồn (sad).

Tiếng Việt có hai đặc điểm làm bài toán khó hơn tiếng Anh:
- **Thanh điệu:** cao độ giọng mang nghĩa từ vựng, nên một phần dao động cao độ không liên quan đến cảm xúc.
- **Ít dữ liệu:** bộ dữ liệu cảm xúc tiếng Việt công khai lớn nhất là ViSEC, khoảng 3 giờ.

### 0.2 Dữ liệu: ViSEC
- **Nguồn:** [ViSEC trên Hugging Face](https://huggingface.co/datasets/Dennis290/ViSEC), CC-BY-4.0.
- **Quy mô:** 5.280 câu, 147 người nói, 3,18 giờ, độ dài trung vị 1,94 giây.
- **Phân bố lớp:** neutral 1.507, angry 1.466, happy 1.228, sad 1.079.
- **Đặc điểm cần lưu ý:**
  - **Speaker 0 chiếm 2.217 câu (42%)**, toàn nữ, giọng Nam. 58% số câu angry đến từ người này.
  - **75/147 người nói chỉ có 1–2 cảm xúc;** 35 người chỉ có đúng một cảm xúc.

### 0.3 Cách đánh giá
- **Chia dữ liệu:** 5 fold **theo người nói** (StratifiedGroupKFold). Người nói ở tập test không xuất hiện khi train. File chia cố định: [folds_visec.csv](../code/results/folds_visec.csv).
- **Chỉ số chính:** UA (unweighted accuracy, trung bình recall của 4 lớp; đoán bừa đạt 0,25).
- **So sánh hai hệ thống:** theo cặp trên cùng fold, đếm số fold thắng. Chênh lệch ghi là chênh lệch **UA gộp** (tính trên mọi câu của 5 fold), kèm khoảng tin cậy (KTC) 95% của chính chênh lệch đó, bằng bootstrap theo người nói (1.000 lần). Cột UA trong các bảng là trung bình ± độ lệch chuẩn theo fold.
- Các bài đã công bố trên ViSEC chia **theo câu**, nên nhóm chạy thêm cách chia này để so sánh (mục 3a.3).

### 0.4 Đóng góp của đồ án
1. Tổng hợp và phân tích 5 + 1 bài báo về SER, chọn theo quy tắc có ghi rõ (Phần 1).
2. Chạy và so sánh hai model pretrain hướng cảm xúc (emotion2vec, ExHuBERT) trên ViSEC theo cách chia người nói (Phần 2).
3. Bảy ablation có so sánh theo cặp và khoảng tin cậy, gồm: cách dùng ExHuBERT, cách chia dữ liệu, thiên lệch kích động trên giọng đọc trung tính, nhánh cao độ, ngôn ngữ pretrain, ghép model (Phần 3a).
4. Web app vẽ đường cảm xúc theo thời gian, có tab thời gian thực (Phần 3b).
5. Phân tích sâu ExHuBERT: lỗi nằm ở đâu, vì sao, và cải tiến. Ghép với wav2vec2 tiếng Việt đạt **UA 0,622**, tốt nhất của nhóm. Thêm một điểm yếu về xử lý phần đệm đã được xác nhận trên CPU (Phần 4).

---

## Phần 2. Chạy demo trên ViSEC (20%)

Nhóm dùng code và checkpoint công khai của hai model pretrain hướng cảm xúc, chạy trên ViSEC theo cùng cách chia người nói.

### 2.1 emotion2vec+base, embedding + LogisticRegression
- **Model:** emotion2vec+base (Ma et al., ACL Findings 2024), tải qua FunASR/ModelScope.
- **Cách chạy:** trích embedding 768 chiều, train LogisticRegression cân bằng lớp. Scripts 02, 04, 05, 07 trong [code/scripts/](../code/scripts/).

| Đặc trưng (5 fold theo người nói) | WA | UA | F1 macro |
|---|---|---|---|
| Đoán luôn lớp đông nhất | 28,5 | 25,0 | — |
| Tầng cuối (tầng 8) | 49,52 ± 4,31 | 50,17 ± 5,39 | 49,13 ± 5,49 |
| Tầng tốt nhất (tầng 7) | 51,31 ± 4,91 | 51,79 ± 5,28 | 50,94 ± 5,94 |
| **Trung bình 8 tầng** | **52,33 ± 3,74** | **52,94 ± 4,23** | **52,16 ± 4,72** |

Nguồn: [layerwise_probe.csv](../code/results/layerwise_probe.csv); mọi dòng cùng cấu hình LogisticRegression (C = 0,1, cân bằng lớp). Baseline ban đầu với C = 1, không cân bằng lớp, đạt UA 48,90 ± 4,99 ([cv_predictions.csv](../code/results/cv_predictions.csv)). Lỗi nhiều nhất: happy bị đoán thành neutral.

### 2.2 ExHuBERT
- **Model:** ExHuBERT (Amiriparian et al., Interspeech 2024), checkpoint `amiriparian/ExHuBERT` trên Hugging Face, ghim phiên bản. Đây là HuBERT-large được mở rộng lên 48 tầng và fine-tune trên 37 bộ dữ liệu cảm xúc, đầu ra 6 ô (3 mức kích động × 2 nhóm cảm xúc).
- **Sửa để chạy được:** code gốc không tương thích với transformers mới (lỗi lớp attention, import `deepspeed`). Bản sửa nằm ở [exhubert_common.py](../code/scripts/exhubert_common.py).
- **Bốn cách dùng, tăng dần mức thích nghi với tiếng Việt:**

| Cách dùng ExHuBERT (5 fold theo người nói) | UA 4 lớp | UA kích động (2 lớp) |
|---|---|---|
| Zero-shot (ánh xạ 6 ô → 4 lớp) | 0,387 | 0,579 |
| Hiệu chỉnh đầu ra, không dùng nhãn | 0,424 | 0,614 |
| Embedding + LogisticRegression (trung bình 25 tầng) | 0,545 | 0,713 |
| **Fine-tune 24 tầng mở rộng** | **0,595 ± 0,058** | **0,739** |

- Fine-tune thắng emotion2vec (trung bình 8 tầng) ở **cả 5/5 fold**, trung bình +6,6 điểm UA.
- Chi tiết và cách chạy trên Kaggle: [code/EXHUBERT.md](../code/EXHUBERT.md) §3–5d.

---

## Phần 3a. Ablation (Phần 3 chiếm 30%, gồm 3a và 3b)

Mỗi ablation trả lời một câu hỏi. Trừ khi ghi khác, mọi kết quả là 5 fold chia theo người nói, 1 seed.

### 3a.1 Tầng nào của emotion2vec tốt nhất?
- Tầng 1 (UA 51,6) và tầng 7 (51,8) tốt hơn tầng cuối (50,2). Trung bình 8 tầng tốt nhất (52,9), hơn tầng cuối 2,8 điểm. Cùng cấu hình classifier (2.1).
- **Kết luận:** thông tin cảm xúc nằm rải rác ở nhiều tầng. Chỉ dùng tầng cuối như mặc định là chưa tối ưu.

### 3a.2 Nên dùng ExHuBERT thế nào?
Bảng ở mục 2.2.
- **Zero-shot đoán 61% câu là giận.** Model đánh giá quá cao mức kích động của giọng tiếng Việt. Thứ tự xếp hạng vẫn đúng: xác suất ô "kích động cao, tiêu cực" trung bình 0,86 với câu angry, khoảng 0,5 với các lớp khác.
- **Hiệu chỉnh không cần nhãn** (trừ độ lệch trung bình) tăng UA từ 0,387 lên 0,424. Trừ độ lệch theo từng người nói lại làm kết quả xấu đi (0,382), vì người nói ở ViSEC có tỷ lệ cảm xúc rất lệch.
- **Dò theo tầng:** tầng giữa (cặp 9–14) tốt nhất, các tầng cuối giảm dần. Tầng cuối có lẽ đã bị fine-tune quá sát vào 6 ô của dữ liệu nước ngoài.
- **Fine-tune** cho kết quả tốt nhất. Phải chạy fp32: chạy fp16 thì loss thành NaN ngay epoch 1.

### 3a.3 Chia theo người nói hay theo câu?
Cùng công thức fine-tune ExHuBERT, chỉ đổi cách chia ([exhubert_finetune_utt_preds.csv](../code/results/exhubert_finetune_utt_preds.csv)):

| Cách chia | UA trung bình fold | UA gộp | UA bỏ speaker 0 | UA riêng speaker 0 |
|---|---|---|---|---|
| Theo người nói | 0,595 ± 0,058 | 0,576 | 0,615 | 0,516 |
| Theo câu | 0,694 ± 0,026 | 0,694 | 0,677 | 0,708 |

- Chia theo câu cho UA cao hơn khoảng 10 điểm. Khi chia theo câu, 99,7% câu test là của người nói đã có trong tập train.
- **Phần lớn chênh lệch đến từ speaker 0** (0,516 lên 0,708). Bỏ speaker 0 thì chênh lệch còn 6,2 điểm.
- **Baseline chỉ dùng nhãn theo người nói:** với mỗi câu test, đoán cảm xúc phổ biến nhất của người nói đó trong tập train, **không nghe âm thanh**.
  - Chia theo câu: đạt **UA 0,453**.
  - Chia theo người nói: chỉ đạt 0,25 (bằng đoán bừa), vì người nói ở tập test chưa từng xuất hiện.
- **Kết luận:**
  - Chia theo câu cho kết quả lạc quan hơn, phù hợp với giả thuyết model tận dụng được thông tin người nói.
  - Khi so với các bài đã công bố (61,7–77,4, chia theo câu hoặc không công bố cách chia), phải dùng kết quả chia theo câu của nhóm (69,4).
  - Kết quả 59,5 khi chia theo người nói phản ánh đúng hơn khả năng với người nói mới.

### 3a.4 E1: ExHuBERT có nghe giọng đọc trung tính thành "kích động" không?
- **Cách làm:** chạy ExHuBERT zero-shot trên giọng **đọc trung tính**:
  - VIVOS test: 760 câu, 19 người đọc tiếng Việt;
  - FLEURS: **cùng 149 câu** đọc bằng tiếng Việt, tiếng Anh và tiếng Quan Thoại.
- **Kết quả** ([exhubert_neutral_reference.csv](../code/results/exhubert_neutral_reference.csv)):
  1. **Độ dài câu ảnh hưởng mạnh nhất.** Cùng câu FLEURS, nghe nguyên câu (~10 giây) chỉ 2–4% bị xem là kích động; cắt còn 3 giây thì lên 13–27%.
  2. **Ngôn ngữ có thanh điệu bị đẩy lên.** Cùng câu, cùng độ dài, tiếng Việt cao hơn tiếng Anh +0,10 [+0,04; +0,15]; tiếng Quan Thoại cao hơn +0,13. Tiếng Việt và Quan Thoại không khác nhau.
  3. **Người nói và bộ dữ liệu ảnh hưởng lớn.** VIVOS 57% so với FLEURS-vi 24%. Trong VIVOS, từng người đọc dao động 15–97%.
- **Kết luận:** thanh điệu có góp phần nhưng không phải nguồn lớn nhất. Mỗi ngôn ngữ trong FLEURS do người đọc khác nhau thu âm, nên kết quả khớp với giả thuyết thanh điệu nhưng chưa chứng minh được.

### 3a.5 Nhánh cao độ (theo PCM, Interspeech 2025)
- **Cách làm:** thêm đường cao độ (Praat, 10 ms) vào ExHuBERT qua cross-attention, ghép với vector gộp trước lớp phân loại. Thử 3 biến thể: tuyến tính hoặc CNN, chuẩn hoá theo câu hoặc theo người nói.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| ExHuBERT fine-tune (mốc) | 0,595 ± 0,058 | — | — |
| + cao độ tuyến tính, chuẩn hoá theo câu (như PCM) | 0,595 ± 0,063 | −0,003 [−0,013; +0,010] | 3/5 |
| + cao độ CNN, chuẩn hoá theo câu | 0,595 ± 0,042 | −0,002 [−0,016; +0,013] | 2/5 |
| + cao độ CNN, chuẩn hoá theo người nói | 0,603 ± 0,050 | +0,005 [−0,005; +0,023] | 4/5 |

- **Kết luận:** nhánh cao độ **không cải thiện có ý nghĩa thống kê**. Chỉ bản chuẩn hoá theo người nói nhích lên, và khoảng tin cậy vẫn chứa 0.
- Kết quả này khớp với E1 (thanh điệu là nguồn lệch nhỏ) và với EmotionThinker (nghe được cao độ chưa chắc làm tăng accuracy).

### 3a.6 Ngôn ngữ pretrain: tiếng Việt hay tiếng Anh?
- **Cách làm:** fine-tune hai model cùng kiến trúc wav2vec2-base (95M), chỉ khác dữ liệu pretrain: `nguyenvulebinh/wav2vec2-base-vi` (13.000 giờ tiếng Việt) và `facebook/wav2vec2-base` (LibriSpeech, tiếng Anh).

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| wav2vec2-base tiếng Anh | 0,568 ± 0,055 | −0,026 [−0,046; −0,009] | 0/5 |
| wav2vec2-base tiếng Việt | 0,599 ± 0,038 | +0,018 [−0,022; +0,036] | 3/5 |

- **Kết luận:** bản tiếng Việt hơn bản tiếng Anh **+0,044 [+0,008; +0,062], thắng 5/5 fold**. Bản tiếng Việt ngang ExHuBERT, dù ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu.

### 3a.7 Ghép hai model
- **Vì sao ghép:**
  - ExHuBERT và wav2vec2-vi ngang nhau về UA (0,595 và 0,599) nhưng khác bản chất. ExHuBERT pretrain tiếng Anh và đã học cảm xúc trên 37 bộ dữ liệu; wav2vec2-vi pretrain 13.000 giờ tiếng Việt, chưa học cảm xúc.
  - Vì khác nguồn tri thức, hai model sai ở các câu khác nhau: 11,5% số câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng (mục 4.4). Ghép lại thì mỗi model bù chỗ sai của model kia.
  - Lấy trung bình xác suất là cách đơn giản nhất: không train thêm và không có trọng số phải chỉnh. Nhóm không có tập validation riêng cho bước ghép, nên chỉnh trọng số dễ vô tình chỉnh theo tập test.
- **Cách làm:** lấy trung bình xác suất của ExHuBERT và wav2vec2-vi, không chỉnh trọng số ([21_ensemble.py](../code/scripts/21_ensemble.py) → [ensemble_exhubert_w2v2vi_preds.csv](../code/results/ensemble_exhubert_w2v2vi_preds.csv)).
- **Kết quả:** **UA 0,622 ± 0,050**, so với ExHuBERT +0,032 [+0,012; +0,043], **thắng 5/5 fold**. Đây là kết quả tốt nhất của nhóm, và là cải tiến duy nhất có ý nghĩa thống kê.
- **Đối chứng: ghép với wav2vec2 tiếng Anh.** Cùng cách lấy trung bình, ExHuBERT + wav2vec2 tiếng Anh chỉ hơn ExHuBERT +0,007 [−0,008; +0,021], thắng 3/5 fold, khoảng tin cậy chứa 0 ([diagnose_exhubert_w2v2en.txt](../code/results/diagnose_exhubert_w2v2en.txt)). Vậy trong thiết lập này, ghép thêm một encoder bất kỳ là chưa đủ: encoder tiếng Việt hữu ích hơn encoder tiếng Anh cùng kiến trúc. Đây chưa phải kết luận nhân quả về ngôn ngữ, vì hai checkpoint còn khác nhau ở dữ liệu và quy trình pretrain.
- **Lưu ý:** quyết định ghép hai model này được đưa ra sau khi đã thấy kết quả từng model, nên đây là phân tích bổ sung, không phải giả thuyết đặt trước. Phép đối chứng với wav2vec2 tiếng Anh cũng được tính sau.

### 3a.8 Tóm tắt ablation

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Dùng tầng nào của emotion2vec? | Trung bình nhiều tầng tốt hơn tầng cuối | +2,8 UA |
| Zero-shot có dùng được cho tiếng Việt? | Không; cần ít nhất train lại phần phân loại | 0,387 → 0,545 → 0,595 |
| Chia theo câu có làm điểm cao hơn? | Có, khoảng 10 điểm (6,2 khi bỏ speaker 0) | 3a.3 |
| Thanh điệu có làm model nghe thành "kích động"? | Có góp phần, nhưng độ dài câu và người nói ảnh hưởng mạnh hơn | E1 |
| Thêm nhánh cao độ có giúp? | Không có ý nghĩa thống kê | 3a.5 |
| Pretrain tiếng Việt có giúp? | Có, +0,044 UA gộp so với tiếng Anh | 3a.6 |
| Ghép model có giúp? | Có, +0,032 UA gộp, thắng 5/5 fold | 3a.7 |

Code các ablation: scripts 12–20 trong [code/scripts/](../code/scripts/). Bảng tổng: [finetune_comparison.csv](../code/results/finetune_comparison.csv).

---

## Phần 3b. Web app (thuộc Phần 3)

### 3b.1 Chức năng
Người dùng tải file lên, ghi âm, hoặc nói trực tiếp vào micro. App vẽ hai panel chung trục thời gian:
- **Panel 1:** đường cao độ giọng thật (F0), tô màu theo cảm xúc của từng đoạn. App **không thêm dao động giả**: giọng giận vốn có cao độ dao động mạnh nên đường tự nhấp nhô.
- **Panel 2:** mỗi cảm xúc một đường xác suất. Người dùng chọn hiển thị nhiều cảm xúc cùng lúc.

Code: [code/app.py](../code/app.py) (Gradio + Plotly). Chạy: `cd code && python app.py`, rồi mở http://127.0.0.1:7860.

### 3b.2 Hai chế độ model

| Chế độ | Model | Cửa sổ / bước | Ghi chú |
|---|---|---|---|
| v2 | ExHuBERT fine-tune trên mọi người nói trừ speaker 2 và 15 (hai người dùng làm câu mẫu), 3 epoch, không có validation nên giữ epoch cuối (khác model đánh giá 5 fold: 4 epoch, chọn epoch theo validation) | 3 giây / 1 giây | Câu ngắn thì tự giảm bước, tối thiểu 0,25 giây; tải model khi cần lần đầu |
| **v1 (mặc định)** | emotion2vec+base + LogisticRegression | 2 giây / 0,25 giây | Nhẹ, nhanh; dùng tầng cuối (UA 0,502 trên ViSEC); đúng cả 2 ghi âm thật có nhãn (mục 3b.6) |

v2 đạt UA cao hơn trên ViSEC, nhưng trên ghi âm thật của nhóm thì v2 sai cả 2 câu có nhãn, còn v1 đúng cả 2 (mục 3b.6). Mới có 2 câu nên đây là dấu hiệu, chưa phải kết luận; app tạm mặc định dùng v1.

### 3b.3 Pipeline
1. Âm thanh được chuyển về 16 kHz, một kênh.
2. Cắt cửa sổ trượt. **Mỗi cửa sổ được encode riêng.**
3. Model cho xác suất 4 cảm xúc theo thời gian. Đầu và cuối file giữ nguyên giá trị của cửa sổ gần nhất.
4. Cao độ tính bằng `librosa.pyin` (65–600 Hz). Chỉ giữ frame có tiếng, bỏ điểm lệch quá 0,4 quãng tám so với trung vị cục bộ, bỏ các đoạn ngắn hơn 5 frame.
5. Vẽ bằng Plotly.

**Tab thời gian thực:** micro gửi âm thanh mỗi 0,5 giây; mỗi 1 giây âm thanh mới, app dự đoán trên cửa sổ gần nhất; giữ tối đa 120 giây. Cả hai chế độ cập nhật mỗi 1 giây; v2 chạy trên CPU khoảng 0,5–1 giây mỗi lần nên có thể trễ thêm.

### 3b.4 Bài học thiết kế
- **Thử cách nhanh hơn và bỏ:** chạy emotion2vec một lần trên cả file rồi lấy trung bình frame theo cửa sổ. Cách này nhanh hơn khoảng 10 lần nhưng **sai**, vì mỗi frame thấy ngữ cảnh của cả file và bước chuẩn hoá tính trên cả file, khác lúc train.
  - Trên câu mẫu của speaker 2, P(angry) ở đoạn giận chỉ còn 0,21.
  - Encode từng cửa sổ thì đạt 0,57.
- **Cửa sổ của ExHuBERT phải ≥ 3 giây,** theo kết quả E1: đoạn ngắn bị đẩy về phía kích động.

### 3b.5 Ca thành công và ca thất bại
Hai câu mẫu trong [code/examples/](../code/examples/), ghép neutral → angry → neutral. Hai người nói này không có trong dữ liệu train của app.

| File | v1 (emotion2vec) | v2 (ExHuBERT) |
|---|---|---|
| `ghep_neutral_angry_neutral_spk2.wav` | Bắt được đoạn giận | Bắt được đoạn giận |
| `ghep_neutral_angry_neutral_spk15_that_bai.wav` | **Bỏ sót đoạn giận** (recall angry của người này chỉ 17%) | Bắt được đoạn giận |

### 3b.6 Giới hạn
- Câu mẫu thành công được **chọn**, không đại diện cho mọi người nói.
- Ranh giới cảm xúc trễ hoặc mờ khoảng ±1 giây, do cửa sổ 2–3 giây.
- Model 4 lớp đạt UA khoảng 0,6, nên đường xác suất còn nhiễu, nhất là giữa happy và neutral.
- Đoạn ghi âm ngắn hơn cửa sổ được chấm nguyên trạng, **không đệm số 0**, vì phần đệm làm thay đổi biểu diễn (mục 4.3). Đo trên các câu ngắn hơn 3 giây của speaker 2 và 15 (304 câu, model app chưa thấy hai người này), với ba cách dựng input:

| Cách dựng input | UA | Nguồn |
|---|---|---|
| A: chuẩn hoá, không đệm (app hiện tại) | 0,616 | [short_ua_A_vs_B.csv](../code/results/short_ua_A_vs_B.csv) |
| B: chuẩn hoá rồi đệm lên 3 giây (giống lúc train) | 0,585 | [short_ua_A_vs_B.csv](../code/results/short_ua_A_vs_B.csv) |
| C: đệm sóng âm thô lên 3 giây rồi chuẩn hoá (app trước 03/11) | 0,602 | [app_padding_spk2_15.csv](../code/results/app_padding_spk2_15.csv) |

  - B − A = −0,032, KTC 95% [−0,075; +0,010] (bootstrap theo câu; chỉ có 2 người nói nên khoảng này còn lạc quan). Chưa kết luận được cách nào tốt hơn; không đệm ít nhất là không tệ hơn.
  - Script: [measure_short_ua.py](../code/scripts/measure_short_ua.py) (A, B), [23_app_padding.py](../code/scripts/23_app_padding.py) (C).
- Cửa sổ chủ yếu là im lặng hoặc tiếng ồn (dưới 40% khung có tiếng nói) không được chấm. Mỗi cửa sổ được chuẩn hoá riêng, nên nếu chấm thì tiếng ồn bị khuếch đại và bị phân loại như tiếng nói.
- **Giọng thu thật (ngoài ViSEC).** Nhóm thử ba đoạn ghi âm bằng micro:

| Đoạn ghi âm | Nhãn | v2 (ExHuBERT) | v1 (emotion2vec, 4 lớp) |
|---|---|---|---|
| 73 (1,8 giây) | chưa gán | sad 0,93 | angry 0,56 |
| 75 (5,9 giây) | happy | **angry 0,67** (sai) | happy 0,28 (đúng, sát nút) |
| 76 (10,3 giây) | sad | **happy 0,82** (sai) | sad 0,39 (đúng) |

Nguồn: [24_app_recordings.py](../code/scripts/24_app_recordings.py) → [app_recordings.csv](../code/results/app_recordings.csv). File ghi âm là ghi âm cá nhân nên không đưa lên repo.

  - ExHuBERT sai và rất tự tin: cả 9 cửa sổ của đoạn 75 đều ra angry, cả 9 cửa sổ của đoạn 76 đều ra happy.
  - Bỏ cửa sổ im lặng không đổi kết quả, vì các đoạn này gần như toàn tiếng nói. Lỗi nằm ở model, không phải ở app.
  - **Giải thích khả dĩ:** v2 fine-tune cả encoder trên khoảng 5.000 clip phim nên học cả những dấu hiệu riêng của ViSEC (cách thu, cách mix, lối diễn). v1 giữ nguyên encoder emotion2vec, vốn học từ nhiều nguồn, và chỉ học thêm một bộ phân loại tuyến tính. Điều này khớp với ba quan sát đã có: v2 tự tin quá mức (ECE 0,178, mục 4.1), ExHuBERT nghe giọng đọc tiếng Việt thu bằng micro thành kích động (E1, mục 3a.4), và nhầm happy thành angry là lỗi phổ biến của nó ngay trên ViSEC.
  - **Giới hạn:** chỉ 3 đoạn ghi âm, nên đây là dấu hiệu, chưa phải kết luận. Cần một bộ vài chục câu thu thật có nhãn để đo UA ngoài miền.
- Vì vậy UA trong báo cáo là UA **trên ViSEC** (giọng diễn trong phim). Model tốt nhất trên ViSEC chưa chắc là model tốt nhất ngoài đời.
- App phân tích một người nói. Phân tích hội thoại nhiều người là hướng phát triển (Phần 5).

---

## Phần 4. Phân tích sâu ExHuBERT và cải tiến (20%)

Nhóm chọn ExHuBERT làm giải pháp phân tích sâu: đây là model pretrain hướng cảm xúc, đã có phân tích zero-shot và E1, và khi dùng đơn lẻ thì ngang wav2vec2-vi (0,595 so với 0,599). Phần này trả lời ba câu hỏi: model sai ở đâu, vì sao, và cải tiến thế nào. Mọi phân tích dùng dự đoán out-of-fold, chia theo người nói.

### 4.1 Model sai ở đâu
**Ma trận nhầm lẫn** của bản ghép ExHuBERT + wav2vec2-vi (hàng là nhãn thật, %):

| | angry | happy | neutral | sad |
|---|---|---|---|---|
| **angry** | **74,8** | 8,7 | 11,3 | 5,3 |
| **happy** | 15,4 | **45,4** | 30,9 | 8,4 |
| **neutral** | 15,2 | 16,9 | **53,4** | 14,5 |
| **sad** | 5,2 | 3,2 | 21,7 | **69,9** |

- **Happy là lớp yếu nhất ở cả ba model.** 31% câu happy bị đoán thành neutral, 15% thành angry. Model hiểu "vui" chủ yếu là "kích động", nên câu vui nhẹ bị đoán thành neutral.
- **Neutral bị kéo về cả ba phía,** mỗi phía khoảng 15%.
- **Khoảng 61–63% lỗi là nhầm mức kích động** (ExHuBERT 61%, bản ghép 63%; ví dụ happy thành neutral). Phần còn lại là nhầm tích cực/tiêu cực ở cùng mức kích động.

**Theo độ dài câu** (UA của ExHuBERT):

| Độ dài | Số câu | UA |
|---|---|---|
| ≤ 1,5 giây | 1.577 | **0,543** |
| 1,5–2 giây | 1.330 | 0,596 |
| 2–3 giây | 1.561 | 0,594 |
| 3–5 giây | 681 | 0,575 |
| > 5 giây | 131 | 0,559 |

**Theo người nói:**
- Speaker 0: UA 0,516. Những người còn lại: 0,615.
- Theo vùng miền (bản ghép): Bắc 0,63, Trung 0,60, Nam 0,59.
- Theo giới tính: nữ 0,60, nam 0,62. Không có chênh lệch đáng kể.

**Độ tin cậy của dự đoán:**
- ExHuBERT **tự tin quá mức**: độ tin cậy trung bình 0,75 nhưng độ chính xác chỉ 0,58 (ECE 0,178). 15% số câu bị đoán sai với độ tin cậy trên 0,8.
- Bản ghép giảm ECE còn 0,089.

### 4.2 Vì sao
1. **Dữ liệu lệch về người nói.** Speaker 0 chiếm 42% dữ liệu và 58% số câu angry. Model học "giận" chủ yếu qua một giọng, và fold chứa speaker 0 luôn là fold thấp nhất.
2. **Tiếng Việt bị nghe thành "kích động" hơn** (E1): do câu ngắn, do người nói và bộ dữ liệu, và một phần do thanh điệu.
3. **Chọn epoch theo validation gần như không có tác dụng.** Tương quan giữa UA validation và UA test theo fold là −0,06 với ExHuBERT, −0,68 với wav2vec2-vi. Validation chỉ có 16–21 người nói.
4. **Xử lý phần đệm chưa tối ưu.**
   - Khi train và test, câu ngắn hơn 3 giây được đệm số 0, theo đúng hướng dẫn của model card ExHuBERT.
   - Nhưng code lấy trung bình **cả frame đệm** và không truyền attention mask, dù code gốc của ExHuBERT hỗ trợ mask.
   - Đây là giả thuyết cho việc câu ≤ 1,5 giây yếu nhất. Câu ngắn cũng có thể vốn khó hơn.

### 4.3 Kiểm chứng điểm yếu về phần đệm (CPU)
Chạy forward với trọng số pretrain thật trên 3 câu ViSEC dài 1,3–1,5 giây, rồi so vector gộp khi đệm lên 3 giây với khi không đệm (cosine; 1,0 là giống hệt):

| Encoder | Code hiện tại (đệm, trung bình mọi frame) | Đệm + mask, trung bình frame thật |
|---|---|---|
| ExHuBERT (layer norm) | 0,49 / 0,87 / 0,97 | **1,000** |
| wav2vec2-base-vi (group norm) | **0,08 / 0,18 / 0,31** | 0,89 / 0,96 / 0,96 |

Nguồn: [22_padding_cosine.py](../code/scripts/22_padding_cosine.py) → [padding_cosine.csv](../code/results/padding_cosine.csv) (có thêm cột đệm nhưng không truyền mask).

- Với câu ngắn, phần đệm làm biểu diễn **thay đổi đáng kể**, nhất là với wav2vec2-vi.
- **ExHuBERT:** chỉ cần truyền mask là sửa hoàn toàn.
- **wav2vec2-vi:** mask không đủ, vì group norm tính thống kê trên cả phần đệm. Cách đúng là chạy từng câu riêng, không đệm.
- **Giới hạn:** đây là trọng số pretrain, chưa fine-tune. Model fine-tune đã train cùng kiểu đệm nên có thể đã thích nghi một phần. Mức tăng UA thực tế cần chạy lại mới biết.
- **Vẫn so sánh công bằng:** mọi model trong Phần 3a dùng cùng cách đệm, nên các so sánh giữa chúng không bị ảnh hưởng.

### 4.4 Cải tiến đã thực hiện

| Cải tiến | Cơ sở | Kết quả |
|---|---|---|
| Nhánh cao độ (PCM) | Giả thuyết thanh điệu | Không có ý nghĩa thống kê (3a.5) |
| Pretrain tiếng Việt thay tiếng Anh | Khớp ngôn ngữ | +0,044 UA gộp, 5/5 fold (3a.6) |
| **Ghép ExHuBERT + wav2vec2-vi** | Hai model đúng ở các câu khác nhau: 11,5% câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng | **UA 0,622, +0,032 UA gộp, 5/5 fold**; ECE giảm một nửa |

- Bản ghép cải thiện đúng các lớp yếu: so với ExHuBERT, recall happy 41,9 → 45,4, neutral 49,2 → 53,4, sad 66,6 → 69,9.
- Nếu biết chọn đúng model cho từng câu thì đạt 71%. Đây là giới hạn trên lý thuyết (phải biết nhãn mới chọn được), không phải hiệu năng đạt được. Nó cho thấy cách ghép còn nhiều chỗ để cải thiện.

### 4.5 Cải tiến đề xuất (đã có code, chưa chạy GPU)
1. **Gộp frame đúng cách** (code: [pooled_models.py](../code/scripts/pooled_models.py), biến `POOL` trong scripts 17 và 19):
   - ExHuBERT: truyền mask khi đệm.
   - wav2vec2-vi: chạy từng câu riêng, không đệm.
   - Ba lựa chọn: `masked_mean` (chỉ sửa phần đệm), `attn` (thêm attention pooling), `mean` (cách cũ).
   - 17 test trên CPU ([test_pooling.py](../code/scripts/test_pooling.py)) xác nhận một câu cho cùng kết quả dù đệm bao nhiêu.
2. **Ghép ở mức đặc trưng thay vì trung bình xác suất:** concatenation, gated fusion, cross-attention. Encoder được đóng băng để tách riêng tác dụng của fusion.
3. **Chọn epoch:** số epoch cố định cho từng encoder, thay cho chọn theo validation.

Kế hoạch thí nghiệm và điểm dừng: [paper/PROPOSAL.md](../paper/PROPOSAL.md).

---

## Phần 5. Thảo luận, giới hạn và hướng phát triển

### 5.1 Giới hạn
- **Dữ liệu:**
  - ViSEC nhỏ (3,18 giờ).
  - Speaker 0 chiếm 42%, nên kết quả trung bình fold và kết quả gộp khác nhau; nhóm báo cáo cả hai.
  - Chưa xác minh speaker 0 là một người hay nhiều người bị gộp.
  - Nhiều người nói chỉ có 1–2 cảm xúc, nên cảm xúc liên quan chặt với danh tính người nói.
- **Thống kê:**
  - Mỗi cấu hình chỉ chạy **1 seed**.
  - Khoảng tin cậy theo người nói đo độ bất định khi gặp người nói mới, nhưng không đo được độ nhạy khi train lại.
- **Chọn model:** epoch được chọn trên validation nhỏ, gần như không dự báo được test (4.2).
- **Phần đệm:** mức tuyệt đối có thể bị kéo xuống, nhất là với wav2vec2-vi (4.3).
- **So sánh với các bài đã công bố:** không cùng fold, không cùng seed. Chênh lệch dưới khoảng 2 điểm không có ý nghĩa.
- **E1:** trong FLEURS, ngôn ngữ còn lẫn với người đọc, nên chưa tách riêng được tác dụng của thanh điệu.

### 5.2 Hướng phát triển
1. **Chạy các cải tiến ở mục 4.5,** theo kế hoạch có điểm dừng trong [paper/PROPOSAL.md](../paper/PROPOSAL.md). Mục tiêu là một bài báo về ghép biểu diễn hướng cảm xúc với biểu diễn pretrain tiếng Việt, đánh giá theo người nói.
2. **Encoder tiếng Việt lớn hơn,** như PhoWhisper hoặc wav2vec2-large tiếng Việt. Các bài tốt nhất trên ViSEC đều dùng encoder cỡ lớn.
3. **Hiệu chỉnh độ tin cậy** (temperature scaling) cho app, để giảm các dự đoán sai mà rất chắc chắn.
4. **App nhiều người nói bằng FastDiar** ([GitHub](https://github.com/microsoft/fastdiar), Microsoft, 10/2026).
   - FastDiar phân tách người nói theo thời gian thực, trễ khoảng 1 giây, chạy được trên CPU.
   - Tách hội thoại theo người nói rồi nhận cảm xúc cho từng người, ví dụ "người A giận ở giây 5–8".
   - Cụm người nói cũng dùng được để chuẩn hoá cao độ theo người nói.
5. **Kiểm thử chéo dữ liệu:** thêm một bộ dữ liệu cảm xúc tiếng Việt khác (xem [literature/datasets.md](../literature/datasets.md)) để kiểm tra model có tổng quát ra ngoài ViSEC không.
