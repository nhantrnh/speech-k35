# SAILER: Top-tier Framework cho SER trong điều kiện tự nhiên (Interspeech 2025, A)

- **Paper:** *Developing a Top-tier Framework in Naturalistic Conditions Challenge for Categorized Emotion Prediction: From Speech Foundation Models and Learning Objective to Data Augmentation and Engineering Choices*. Tiantian Feng\*, Thanathai Lertpetchpun\*, Dani Byrd, Shrikanth Narayanan (University of Southern California). Interspeech 2025, tr. 4643–4647, [doi:10.21437/Interspeech.2025-1163](https://doi.org/10.21437/interspeech.2025-1163). PDF: https://www.isca-archive.org/interspeech_2025/feng25_interspeech.pdf. Code và model: https://github.com/tiantiaf0627/vox-profile-release (96★).
- **Một câu tóm tắt:** SAILER là hệ thống **đứng thứ 2/93 đội** ở Task 1 của Interspeech 2025 SER Challenge (MSP-Podcast, 8 cảm xúc, Macro-F1 0,4281). Hệ thống cố ý giữ đơn giản: Whisper-large-v3 + RoBERTa-large ghép nối, học **phân bố nhãn** bằng KL thay vì nhãn cứng, hai cách tăng dữ liệu mới (trộn audio, bỏ bớt nhãn của người gán), và vài lựa chọn kỹ thuật cho lớp hiếm. **Một model đơn đã vượt hơn 95% số bài nộp.**

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Phân loại 8 cảm xúc trên giọng tự nhiên (podcast). Có hai khó khăn chính (tr. 1):
- nhãn mang tính chủ quan: mỗi câu có ít nhất 5 người gán và họ thường không đồng ý;
- **phân bố lớp rất lệch**: neutral có 29.243 câu train, fear và surprise mỗi lớp chỉ 1.120 (Bảng 1).

**Gap.** Tác giả nêu ba điểm (tr. 1):
1. Hầu hết hệ thống dùng nhãn cứng (one-hot) theo đa số phiếu, nên **bỏ phí khoảng 19% dữ liệu train** (15.932 câu không có đa số).
2. Tăng dữ liệu (data augmentation) ít được thử để xử lý mất cân bằng lớp.
3. Các đội dẫn đầu ở challenge trước thường ensemble từ 5 model trở lên, nên rất khó tái lập.

**Giải pháp.** Một khung đơn giản, ít siêu tham số, tái lập được (tr. 1–3):
- encoder giọng nói lớn ghép với encoder văn bản;
- học phân bố nhãn bằng loss KL;
- hai cách tăng dữ liệu nhắm vào lớp hiếm;
- vài lựa chọn kỹ thuật: trọng số theo phân bố, metric validation riêng cho lớp hiếm, học thêm nhãn phụ.

## 2. Deep dive

### 2.1 Research gap
- Ở Odyssey 2024 SER Challenge, đội nhất chỉ đạt Macro-F1 khoảng 0,35 cho 8 cảm xúc (tr. 1). SER trên giọng tự nhiên còn rất khó.
- Tác giả tổng kết rằng **kiến trúc phần đầu ra ít ảnh hưởng**, còn **chọn model nền ảnh hưởng nhiều** (tr. 2). Vì vậy bài tập trung vào nhãn, dữ liệu và kỹ thuật thay vì kiến trúc.

### 2.2 Giải pháp (Hình 1–3, tr. 2–3)
1. **Model nền giọng nói:**
   - **WavLM-large:** fine-tune cùng phần đầu ra, lấy trung bình có trọng số của mọi tầng.
   - **Whisper-large-v3:** chỉ train phần đầu ra, dùng tầng cuối.
   - Phần đầu ra lấy từ PEFT-SER: 3 lớp conv 1D theo từng điểm (256 bộ lọc), trung bình theo thời gian, rồi MLP 2 lớp.
2. **Nhánh văn bản:** RoBERTa-large (đóng băng) trên transcript, trung bình có trọng số các tầng rồi trung bình theo thời gian. Ghép vector giọng nói với vector văn bản, đưa qua MLP 2 lớp.
3. **Học phân bố nhãn:** mỗi câu có nhãn là phân bố phiếu của người gán (ví dụ angry 0,6 / disgust 0,2 / neutral 0,2), loss KL-divergence. Nhờ vậy dùng được cả 15.932 câu không có đa số (Hình 2).
4. **Bỏ bớt nhãn (annotation dropout):** khi train, bỏ ngẫu nhiên 20% phiếu của mỗi câu, ưu tiên bỏ phiếu thuộc lớp đông. Mục đích là chống nhiễu của phân bố nhãn.
5. **Trộn audio:** với xác suất p_a, ghép một câu lớp đông với một câu lớp hiếm.
   - Câu lớp hiếm được lấy mẫu ngược với tần suất lớp.
   - Thứ tự hai câu chọn ngẫu nhiên; giữa hai câu có thể chèn khoảng lặng hoặc cho chồng nhau, dài 0–2 giây.
   - Nhãn của câu trộn là trung bình hai phân bố.
6. **Lựa chọn kỹ thuật:**
   - nhân phân bố nhãn với trọng số 1/tần suất lớp;
   - dùng thêm average precision của lớp hiếm làm metric validation;
   - học thêm cảm xúc phụ và điểm arousal / valence / dominance (multi-task).
7. **Cài đặt:** lr 5e-4, 15 epoch, audio tối đa 15 giây, một seed cố định. Bản Whisper cần khoảng 12 GB GPU và 15 giờ GPU (tr. 3).

## 3. Kết quả

- **Dữ liệu (Bảng 1, tr. 3):** MSP-Podcast v1.12. Train 84.260 câu (2.114 người nói), development 31.961 câu (714 người nói). Test là tập test-3: 3.200 câu, 256 người nói, **cân bằng 400 câu mỗi lớp**, nhãn được giữ kín. Các tập **chia theo người nói** (bài tổng kết challenge, tr. 2).
- **Metric:** Macro-F1 (thước đo xếp hạng), accuracy, average precision của lớp hiếm.
- **Lưu ý:** phần lớn bảng là **kết quả trên tập development**, vì mỗi tuần chỉ được nộp test một lần (tr. 3).

**So sánh model nền, chỉ giọng nói và có văn bản (Bảng 2, development):**

| Model nền | Chỉ giọng nói: Macro-F1 / Acc | Giọng nói + văn bản: Macro-F1 / Acc |
|---|---|---|
| WavLM-large | 0,376 / 50,72 | 0,389 / 55,97 |
| Whisper-large-v3 | **0,383** / 53,67 | **0,402** / 55,42 |

**Tăng dữ liệu (Bảng 3, Whisper + văn bản):**

| Cách | Macro-F1 | Average precision lớp hiếm |
|---|---|---|
| Không tăng dữ liệu | 0,401 | 0,301 |
| Bỏ bớt nhãn | 0,403 | 0,321 |
| Trộn audio | 0,404 | **0,336** |
| Cả hai | **0,406** | 0,328 |

**Học thêm nhãn phụ (Bảng 4):** thêm cảm xúc phụ + điểm arousal/valence/dominance thì Macro-F1 lên 0,411 (từ 0,406), nhưng average precision lớp hiếm giảm từ 0,328 xuống 0,316.

**Ensemble (Bảng 5):** model tốt nhất 0,411 → 2 model 0,424 → **3 model 0,431**. Trên tập test, ensemble 3 model đạt **0,4281, hạng 2** (bảng xếp hạng chính thức trong bài tổng kết; đội nhất NTUA đạt 0,4316 với ensemble 14 model).

**Cái gì work, cái gì không (tác giả nói):**
- Chọn model nền ảnh hưởng rõ: Whisper-large-v3 hơn WavLM-large cả khi chỉ dùng giọng nói lẫn khi có văn bản, có thể nhờ được train trên nhiều dữ liệu hơn (tr. 4).
- **Chỉ một model WavLM-large dùng giọng nói** đã đạt Macro-F1 test trên 0,37, lọt top 30/166 bài nộp (tr. 4).
- Cả hai cách tăng dữ liệu đều tăng Macro-F1 và giúp lớp hiếm, nhưng không tăng accuracy.
- Học thêm nhãn phụ tăng Macro-F1 nhưng làm lớp hiếm kém đi.

**Diễn giải của người đọc:** Các mức tăng của từng thành phần trong Bảng 3–4 rất nhỏ (0,002–0,005 Macro-F1), đo trên development, một seed, không có độ lệch chuẩn. Phần lớn lợi thế thực ra đến từ (1) chọn Whisper-large-v3, (2) thêm văn bản (+0,02), và (3) ensemble (+0,02). Các mẹo nhỏ chủ yếu giúp lớp hiếm.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Đánh giá trên **sân chuẩn và công bằng nhất hiện nay**: dữ liệu tự nhiên, chia theo người nói, tập test cân bằng và kín, so với 93 đội.
- Đơn giản, ít siêu tham số, đã công bố trọng số. Chi phí vừa phải (một GPU 12 GB).
- Nêu rõ từng lựa chọn và tác dụng của nó, nên dùng làm danh sách kiểm tra khi xây hệ thống SER.
- Ý tưởng học phân bố nhãn tận dụng được dữ liệu mà các đội khác bỏ đi.

**Nhược điểm**
- Gần như mọi bảng đo trên **development, một seed, không có độ lệch chuẩn**. Chênh lệch giữa các mẹo nhỏ hơn nhiễu thường gặp **(nhận xét của người đọc)**.
- Không có ablation đầy đủ: chưa tách riêng tác dụng của nhãn mềm so với nhãn cứng trên cùng cấu hình **(nhận xét của người đọc)**.
- Nhánh văn bản cần transcript. Ở challenge, transcript test bị giữ kín nên phải dùng ASR, nhưng bài không nói rõ ASR nào và lỗi ASR ảnh hưởng thế nào **(nhận xét của người đọc)**.
- Chỉ có một bộ dữ liệu tiếng Anh, không thử chuyển sang bộ khác hay ngôn ngữ khác **(nhận xét của người đọc)**.
- Tác giả tự nêu các hướng chưa làm: dùng model pretrain riêng cho cảm xúc như emotion2vec, soft cross-entropy thay cho KL, thêm giới tính và tuổi làm nhãn phụ (tr. 4).

## 5. Take-away
- **Công thức đang dẫn đầu SER năm 2025:** model giọng nói lớn (Whisper / WavLM) + model văn bản (RoBERTa) đọc lời nói + xử lý mất cân bằng lớp + ensemble. Bài tổng kết challenge xác nhận đây là xu hướng chung: 76% đội dẫn đầu ghép giọng nói với văn bản, 95% dùng ensemble.
- **Chọn model nền quan trọng hơn chọn kiến trúc phần đầu ra.**
- Với dữ liệu có nhiều người gán, **học phân bố nhãn** tốt hơn ép về một nhãn cứng và dùng được thêm dữ liệu.
- Lớp hiếm cần metric riêng khi chọn model; Macro-F1 tổng có thể bị lớp đông chi phối.

## 6. Future work
- **Tác giả đề xuất (tr. 4):** dùng model pretrain riêng cho cảm xúc (emotion2vec); thử soft cross-entropy; nghiên cứu trộn audio có hệ thống hơn; học thêm giới tính và tuổi.
- **Vấn đề mở (người đọc):** (1) Đo xem nhánh văn bản giúp bao nhiêu khi ASR kém (ngôn ngữ ít tài nguyên). (2) Chuyển công thức sang ngôn ngữ khác tiếng Anh. (3) Báo kết quả nhiều seed và có kiểm định.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC được không?**
- **Zero-shot:** repo công bố trọng số `whisper-large-v3-categorical-emotion` và `wavlm-large-categorical-emotion`, train trên MSP-Podcast, chỉ dùng giọng nói (theo README). Chạy được trên Kaggle T4, ánh xạ 8 cảm xúc về 4 lớp của ViSEC. Kết quả so trực tiếp được với ExHuBERT zero-shot (UA 0,387). Đây cũng là cách kiểm tra xem "đoán quá nhiều câu giận" có xảy ra với model khác không.
- **Train lại theo công thức SAILER trên ViSEC:**
  - nhánh giọng nói: Whisper-large-v3 đóng băng, chỉ train phần đầu ra; vừa với T4;
  - nhánh văn bản: PhoWhisper chuyển giọng thành chữ, rồi PhoBERT;
  - cần bỏ phần học phân bố nhãn, vì ViSEC chỉ có một nhãn mỗi câu.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp cho SER tiếng Việt:**
1. **Nội dung lời nói có giúp SER tiếng Việt không?** So chỉ giọng nói với giọng nói + văn bản (PhoWhisper → PhoBERT), đánh giá theo người nói. Câu hỏi này chưa có bài nào trả lời trên ViSEC.
2. **Whisper-large-v3 làm model nền thứ hai** bên cạnh ExHuBERT: Whisper đa ngôn ngữ và đã nghe tiếng Việt, nên có thể ít bị lệch arousal hơn.
3. **Trộn audio** để tăng dữ liệu cho lớp yếu nhất của ExHuBERT fine-tune (happy, recall 0,42).

## 8. Ghi chú độ tin cậy
- Đã đọc toàn văn PDF từ ISCA Archive (5 trang) và bài tổng kết challenge (Naini et al., Interspeech 2025).
- Bài báo chỉ nói "top-3"; hạng 2 và điểm test 0,4281 lấy từ Bảng 2 của bài tổng kết challenge.
- Bảng 3–5 là kết quả development, trừ khi ghi là test. Bài nói ensemble 3 model "trên 0,41 trên tập test", khớp với 0,4281.
- Trọng số trên Hugging Face là bản **chỉ dùng giọng nói** theo README. Chưa thấy công bố bản giọng nói + văn bản, và chưa chạy thử.
- Một số trích dẫn trong bài trỏ tới bản "to appear", chưa kiểm tra.
