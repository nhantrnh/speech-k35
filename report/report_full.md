---
title: "Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC"
subtitle: "Đồ án cuối kỳ môn Xử lý tiếng nói, MS HCMUS · Nhóm: Trương Thành Nhân (MSHV 25C15053, trưởng nhóm), Trần Ngọc Vỹ (MSHV 25C15069), Trần Đình Quang (MSHV 25C11060)"
lang: vi
---

# Phần 0. Mở đầu

## 0.1 Bài toán
Nhận dạng cảm xúc tiếng nói (Speech Emotion Recognition, SER): từ một đoạn âm thanh, đoán người nói đang ở cảm xúc nào. Đồ án làm SER cho **tiếng Việt** với 4 lớp: giận (angry), vui (happy), trung tính (neutral), buồn (sad).

Tiếng Việt có hai đặc điểm làm bài toán khó hơn tiếng Anh:
- **Thanh điệu:** cao độ giọng mang nghĩa từ vựng, nên một phần dao động cao độ không liên quan đến cảm xúc.
- **Ít dữ liệu:** bộ dữ liệu cảm xúc tiếng Việt công khai lớn nhất là ViSEC, khoảng 3 giờ.

## 0.2 Dữ liệu: ViSEC
- **Nguồn:** bộ dữ liệu của Pitch-fusion [8], bản trên [Hugging Face](https://huggingface.co/datasets/Dennis290/ViSEC), CC-BY-4.0.
- **Quy mô:** 5.280 câu, 147 người nói, 3,18 giờ, độ dài trung vị 1,94 giây.
- **Phân bố lớp** (Hình 1): neutral 1.507, angry 1.466, happy 1.228, sad 1.079.
- **Đặc điểm cần lưu ý:**
  - **Speaker 0 chiếm 2.217 câu (42%)**, toàn nữ, giọng miền Nam. 58% số câu angry mang mã người nói này. Chưa xác minh được đây là một người hay nhiều người bị gộp chung một mã (mục 5.2); báo cáo gọi chung là "speaker 0".
  - **75/147 người nói chỉ có 1–2 cảm xúc;** 35 người chỉ có đúng một cảm xúc.

![Hình 1. Số câu theo cảm xúc trong ViSEC.](build/figures/classes.png)

## 0.3 Cách đánh giá
- **Chia dữ liệu:** 5 fold **theo người nói** (StratifiedGroupKFold). Người nói ở tập test không xuất hiện khi train. File chia cố định: [folds_visec.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/folds_visec.csv).
  - **Fold 0 chỉ gồm speaker 0** (2.217 câu, 1 người nói). Vì vậy model của fold 0 chỉ train trên 2.590 câu (496 câu angry), còn model của các fold khác train trên khoảng 4.300 câu (khoảng 1.260 câu angry) ([report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục A5).
  - Epoch được chọn trên validation là 15% số người nói tách từ tập train, không dùng tập test.
  - Một số lựa chọn khác được đưa ra **sau khi đã thấy kết quả test** và được ghi rõ tại chỗ: tầng emotion2vec (3a.1), quyết định ghép hai model (3a.7), số epoch cố định ở 4.5 (chốt sau khi đã chạy thử trên fold 1). Các kết quả này là hồi cứu, có thể lạc quan.
- **Chỉ số chính:** UA (unweighted accuracy, trung bình recall của 4 lớp; đoán bừa đạt 0,25). WA (weighted accuracy) là tỉ lệ câu đoán đúng, phụ thuộc phân bố lớp.
- **Độ tin cậy của dự đoán:** ECE (expected calibration error) chia các câu theo độ tin cậy của model (10 khoảng), rồi lấy trung bình có trọng số của |độ tin cậy − tỉ lệ đúng|. ECE = 0 nghĩa là model nói "chắc 80%" thì đúng 80%.
- **Hai cách tính UA:**
  - **UA trung bình fold** (cột "UA" trong các bảng, kèm ± độ lệch chuẩn theo fold): mỗi fold nặng như nhau, nên speaker 0 chiếm 1/5 trọng số.
  - **UA gộp:** tính trên mọi câu của 5 fold, nên speaker 0 chiếm 42% trọng số. UA gộp thường thấp hơn UA trung bình fold.
- **So sánh hai hệ thống:** ghi chênh lệch **UA gộp**, kèm khoảng tin cậy (KTC) 95% bằng bootstrap theo người nói (1.000 lần, ghép cặp), và số fold thắng.
  - KTC này chỉ đo độ bất định khi gặp người nói mới, **không đo độ dao động khi train lại** với seed khác.
  - Bootstrap rút 147 người nói với xác suất như nhau, trong khi speaker 0 chiếm 42% số câu. Khoảng (146/147)^147 ≈ 37% số lần rút không có speaker 0, các lần khác có thể có nó 2–3 lần. Vì vậy KTC của UA gộp phần lớn phản ánh việc có hay không có speaker 0; báo cáo báo thêm số khi bỏ speaker 0 để bù.
  - Với 5 fold, kể cả thắng 5/5 fold thì kiểm định dấu cũng chỉ cho p = 0,0625. Vì vậy báo cáo viết "KTC không chứa 0" thay cho "có ý nghĩa thống kê".
  - Từ Phần 2 đến 4.4, mỗi cấu hình chạy **1 seed** (seed 42). Mục 4.5 chạy lại các so sánh chính với 3 seed.
- Các bài đã công bố trên ViSEC chia **theo câu** hoặc không nói rõ cách chia, nên nhóm chạy thêm cách chia theo câu để so sánh (mục 3a.3).

## 0.4 Đóng góp của đồ án
1. Tổng hợp và phân tích 5 + 1 bài báo về SER, chọn theo quy tắc có ghi rõ (Phần 1).
2. Chạy và so sánh hai model pretrain hướng cảm xúc (emotion2vec, ExHuBERT) trên ViSEC theo cách chia người nói (Phần 2).
3. Sáu ablation (tầng emotion2vec, cách dùng ExHuBERT, cách chia dữ liệu, nhánh cao độ, dữ liệu pretrain, ghép model), cùng một phân tích chẩn đoán về thiên lệch kích động trên giọng đọc trung tính (Phần 3a). Ba ablation cuối (cao độ, pretrain, ghép model) có so sánh theo cặp và khoảng tin cậy; ba ablation đầu chưa có khoảng tin cậy.
4. Web app vẽ đường cảm xúc theo thời gian, có tab thời gian thực (Phần 3b).
5. Phân tích sâu ExHuBERT: lỗi nằm ở đâu, nguyên nhân nào đã kiểm được và nguyên nhân nào bị dữ liệu bác, và cải tiến (Phần 4).
   - **Các cải tiến đều là kỹ thuật có sẵn:** lấy trung bình xác suất hai model, nhánh cao độ theo PCM [4], hiệu chỉnh nhiệt độ [24]. Đóng góp của nhóm là áp dụng và kiểm chứng chúng trên ViSEC theo người nói, có đối chứng và nhiều seed, không phải đề xuất phương pháp mới. Bảng tóm tắt ở mục 4.7.
   - **Con số chính của bản ghép ExHuBERT + wav2vec2 tiếng Việt là 0,606 ± 0,008 UA gộp** (3 seed, cách gộp frame đã sửa, 4.5). Số 1 seed (0,622 trung bình fold, 0,608 UA gộp; 3a.7) chỉ dùng để so trong Phần 3a. Ở 1 seed, bản ghép chỉ hơn model đơn tốt hơn (wav2vec2-vi) +0,014 UA gộp, và KTC chứa 0.
   - Chạy lại với 3 seed (mục 4.5): bản ghép hơn model đơn tốt hơn ở cả 3 seed (trung bình +0,014). Nhưng ghép hai lần chạy của **chính** wav2vec2-vi cũng đã tăng +0,009 so với một lần chạy; so thẳng hai bản ghép cùng cỡ (5 seed, hậu kiểm) thì bản ghép khác encoder chỉ hơn +0,004, khoảng tin cậy chứa 0. Vì vậy **chưa tách được** phần do hai encoder khác nhau với phần do lấy trung bình hai model.
   - Phát hiện phần đệm làm biểu diễn của câu ngắn khác đi (4.3). Khi sửa phần đệm và chạy 3 seed: ExHuBERT có xu hướng tăng, wav2vec2-vi đổi dấu theo seed (4.5).
   - **Cải tiến về độ tin cậy:** ExHuBERT tự tin quá mức. Hiệu chỉnh nhiệt độ [24], chọn T trên người nói khác, giảm ECE từ 0,178 xuống 0,090 và giảm số câu sai với độ tin cậy trên 0,8 từ 14,6% xuống 6,1% số câu, không đổi UA (4.6). Mới đo trên ViSEC, chưa đo trên ghi âm thật.

## 0.5 Nhóm và phân công
- **Trương Thành Nhân** (MSHV 25C15053, trưởng nhóm): Phần 0, 1, 5; ghép báo cáo.
- **Trần Ngọc Vỹ** (MSHV 25C15069): Phần 2, 3b (web app).
- **Trần Đình Quang** (MSHV 25C11060): Phần 3a, 4.
- Các thay đổi so với bản nộp 15/11/2026 được liệt kê ở Phụ lục A.

# Phần 1. Nhận dạng cảm xúc qua giọng nói: thế giới và trong nước đang giải quyết như thế nào (30%)

*Đồ án cuối kỳ môn Xử lý tiếng nói. Đề tài: nhận dạng cảm xúc giọng nói tiếng Việt (SER) trên bộ dữ liệu ViSEC.*

## 1.1 Bài toán và cách tìm tài liệu

**Bài toán.** Nhận một câu nói tiếng Việt và đoán cảm xúc trong 4 lớp: giận, vui, trung tính, buồn. Dữ liệu là ViSEC (ICASSP 2024): 5.280 câu, 147 người nói, 3,18 giờ, lấy từ YouTube. Một người nói chiếm 42% số câu.

**Đặc điểm khiến bài toán khó:**
- (1) ít dữ liệu;
- (2) tiếng Việt có thanh điệu, nên cao độ vừa mang nghĩa từ vừa mang cảm xúc;
- (3) các model đã học cảm xúc có sẵn (emotion2vec, ExHuBERT…) đều được train trên ngôn ngữ khác; model tiếng Việt có sẵn như wav2vec2-base-vi (pretrain 13.000 giờ tiếng Việt) thì chưa học cảm xúc;
- (4) chỉ có audio, không có transcript (phương pháp cần văn bản, như SAILER [5], phải chạy ASR tiếng Việt).

**Cách tìm tài liệu.** Không chọn bài theo cảm tính. Nhóm tìm có hệ thống qua hai lần, tổng cộng 5 nguồn:

| Lần | Nguồn | Kết quả |
|---|---|---|
| Lần 1 (25/10/2026), 2021–2026 | ISCA Archive (Interspeech) + OpenAlex (30 venue khác) | Lọc venue Q1/Q2, A/A\* (CORE2023): 974 bài. Sàng tiêu đề, SER lấy audio làm trung tâm, 2024–2026: **196 bài, gom thành 13 hướng** |
| Lần 2 (29/10/2026), để mở rộng độ phủ | 4 nguồn: OpenAlex, Semantic Scholar, Crossref, arXiv; kèm lần theo trích dẫn xuôi và ngược từ 8 bài hạt giống | 2.309 bài, 1.477 bài liên quan. 8 truy vấn trên Semantic Scholar bị lỗi giới hạn tốc độ (HTTP 429), nên lần này có thể sót bài |

Script và dữ liệu thô đều nằm trong `literature/` để tính lại được.

## 1.2 Thế giới đang giải SER thế nào

### Các hướng chính

| Hướng | Số bài 2024–2026 | Ý chính |
|---|---|---|
| Model tự học biểu diễn (SSL) | 17 | Pretrain trên giọng nói không nhãn (wav2vec 2.0, HuBERT, WavLM, emotion2vec), rồi fine-tune hoặc gắn thêm lớp nhẹ |
| Audio LLM | 18 (tăng nhanh: 89% số bài nằm trong 2025–2026) | Dùng LLM nghe được audio để đoán và giải thích cảm xúc |
| Chuyển giữa bộ dữ liệu / ngôn ngữ | 20 + 23 | Đưa model sang dữ liệu khác phân bố (khác bộ, khác ngôn ngữ) |
| Âm học + nội dung lời nói | 19 (95% số bài nằm trong 2025–2026) | Ghép model giọng nói với model văn bản đọc lời nói (ASR) |
| Cao độ / ngữ điệu | 16 | Đưa thông tin cao độ vào model một cách tường minh |
| Khác | | Chống nhiễu (25), nhãn mơ hồ (24), fairness (14), theo người nói (7)… |

### State-of-the-art hiện nay

SER **không có một bài state-of-the-art duy nhất**. Kết quả phụ thuộc vào benchmark.

| Sân | Đặc điểm | Dẫn đầu |
|---|---|---|
| **Interspeech 2025 SER Challenge** (MSP-Podcast) | Giọng tự nhiên, 8 cảm xúc, chia theo người nói, test kín. 93 đội tham gia cả hai task, 166 bài nộp ở task 1 [7] | Task 1: MEDUSA của đội NTUA (Macro-F1 0,4316), SAILER (0,4281). Baseline: 0,329 [7, Bảng 2] |
| IEMOCAP | Giọng đóng vai. Mỗi bài khác số lớp, cách chia, metric, nên **không xếp hạng được** | EmotionThinker: accuracy 77,68; train 9 lớp, có IEMOCAP trong train, không nêu cách chia [2, tr. 4, 6]. SALMONN-7B / 13B: weighted F1 75,8 / 72,9 (UA 76,9 / 74,9), 4 lớp, 5 fold, đã thấy IEMOCAP lúc pretrain [12, Bảng II]. Whisper-large-v3 đóng băng: UA 73,54, 5 lớp, 5 fold theo session [11, Bảng 1, 4] |
| EmoBox [11] (32 bộ, 14 ngôn ngữ) | Nhiều ngôn ngữ, model đóng băng | Whisper-large-v3 nhất ở 23/32 bộ |

**Công thức chung của các đội dẫn đầu** (theo bài tổng kết challenge; tỷ lệ tính trên 17 đội vượt baseline task 1 có trả lời khảo sát [7, tr. 3]):
- model giọng nói lớn ghép với model văn bản (76%);
- ensemble (95%);
- loss có trọng số hoặc nhãn mềm để xử lý lớp hiếm.

Một nghiên cứu tái lập 15 năm SER (*Charting 15 Years* [10], IEEE TAFFC 2026) cho thấy tiến bộ đã chững lại từ khi có model tự học biểu diễn, và không có model nào thắng ở mọi bộ dữ liệu.

## 1.3 Chọn bài: vì sao 5 bài này

Danh sách gồm hai phần, mỗi phần một quy tắc khác nhau.

**Phần A, "thế giới đang làm tốt nhất bằng gì" (2 bài).** Chỉ dùng bằng chứng bên ngoài:
- hướng của các đội dẫn đầu challenge (âm học + nội dung);
- hướng lớn tăng nhanh nhất (Audio LLM).

**Phần B, "cái gì giải vấn đề tiếng Việt" (3 bài).** Chấm điểm 13 hướng bằng công thức viết trước: **Điểm = P + A + R**, mỗi thành phần từ 0 đến 1.
- **P:** hướng đó có nhiều bài không.
- **A:** phương pháp áp dụng được cho dữ liệu ViSEC không.
- **R:** có nhắm vào lỗi nhóm đã quan sát trên ViSEC không.

| Hướng | P | A | R | Điểm |
|---|---|---|---|---|
| Đa ngôn ngữ / ít tài nguyên | 0,92 | 1 | 1 | 2,92 |
| Chuyển giữa bộ dữ liệu | 0,80 | 1 | 1 | 2,80 |
| SSL | 0,68 | 1 | 1 | 2,68 |
| Cao độ / ngữ điệu | 0,64 | 1 | 1 | 2,64 |
| Fairness (vùng miền) | 0,56 | 1 | 1 | 2,56 |
| Chống nhiễu | 1,00 | 1 | 0 | 2,00 |

- Hai hướng đầu được gộp làm một, vì cùng giải bài toán chuyển phân bố.
- **Độ nhạy:** hướng cao độ chỉ hơn hướng fairness 0,08 điểm. Phần fairness vẫn được nhóm phân tích trong thí nghiệm (UA theo vùng miền).
- **Hạn chế của quy tắc, ghi rõ:**
  - 5 hướng điểm cao nhất đều có A = R = 1, nên thứ hạng giữa chúng thực chất chỉ do P (số bài).
  - R chấm theo lỗi nhóm đã thấy trên ViSEC, tức chấm sau khi quan sát.
  - SAILER cần transcript mà ViSEC không có; bài vào qua phần A, không qua điểm A.

**Trong mỗi hướng**, bài được chọn theo thứ tự ưu tiên:
1. venue đạt chuẩn, xuất bản 2023–2026 (trong khung 3–5 năm của đề; đếm số bài theo hướng chỉ dùng 2024–2026, nên Emo-DNA, ACM MM 2023, vẫn được chọn);
2. tải được toàn văn;
3. có số trên bộ dữ liệu công khai;
4. có code.

| # | Bài | Venue | Hướng | Thắng các bài cùng hướng vì |
|---|---|---|---|---|
| 1 | **ExHuBERT** [1] | Interspeech 2024 (A) | SSL | Model công khai duy nhất fine-tune trên 37 bộ dữ liệu cảm xúc, 15 ngôn ngữ |
| 2 | **EmotionThinker** [2] | ICLR 2026 oral (A\*) | Audio LLM | SECap [21] (AAAI 2024) là bài toán sinh câu mô tả, không có số phân loại |
| 3 | **Emo-DNA** [3] | ACM MM 2023 (A\*) | Chuyển bộ dữ liệu | Có code và checkpoint; các bài cùng hướng không có code |
| 4 | **PCM** [4] | Interspeech 2025 (A) | Cao độ | Bài gốc ViSEC (Pitch-fusion [8]) đăng ở ICASSP, hạng B; vẫn được tóm tắt ở 1.6 |
| 5 | **SAILER** [5] | Interspeech 2025 (A) | Âm học + nội dung | Hạng 2 ở task 1 (93 đội tham gia cả hai task), chênh đội nhất (MEDUSA, theo [7]) 0,0035 Macro-F1, nhỏ hơn sai số chuẩn nhóm ước lượng (~0,009). Có trọng số và có kết quả model đơn |
| 6 | **emotion2vec** [6] (bổ sung) | Findings of ACL 2024 | SSL | Model nền mặc định của SER hiện nay. Findings không có hạng CORE riêng, nên chỉ để làm bài bổ sung |

## 1.4 Tóm tắt và phân tích từng bài

### [1] ExHuBERT: mở rộng HuBERT và fine-tune trên 37 bộ dữ liệu cảm xúc

- **Vấn đề:** mỗi bộ dữ liệu cảm xúc đều nhỏ và khác nhau. Chưa ai thử học một model chung trên rất nhiều bộ mà không cần kỹ thuật thích nghi miền.
- **Khoảng trống:** các bài trước chỉ fine-tune model pretrain trên một bộ (ví dụ MSP-Podcast), hoặc phải dùng thích nghi miền/adapter khi trộn nhiều bộ.
- **Phương pháp:**
  - Fine-tune HuBERT-Large trên EmoSet++: 37 bộ, 15 ngôn ngữ, 119,5 giờ. Nhãn gộp về 6 ô: 2 mức kích động (thấp/cao) × 3 mức cảm xúc (âm/trung tính/dương).
  - Sau đó nhân đôi mỗi tầng **cùng trọng số của nó** (48 tầng). Tầng gốc đóng băng; chỉ tầng bản sao được fine-tune trên bộ đích. Cuối mỗi tầng bản sao có một lớp tuyến tính khởi tạo bằng 0 (Zero Linear Layer) và skip connection, nên lúc đầu model mở rộng cho đầu ra giống hệt model gốc (§3.2).
- **Dữ liệu, metric, benchmark:** EmoSet++ để fine-tune; đánh giá trên 6 bộ ngoài EmoSet++ (AESI, ASVP-ESD, JL-Corpus, MLEnd, SyntAct, VIVAE). Metric UA (bài gọi là UAR). So với W2V2 Emotion, W2V2 XLS-R, HuBERT Large (LS960 và EmoSet++). Bài không nói 6 bộ ngoài có chia theo người nói hay không.
- **Kết quả:** trên 6 bộ chưa thấy, UA trung bình 74,2, so với 71,1 (không mở rộng) và 63,3 (HuBERT gốc).
- **Ưu điểm:** model đa ngữ liệu lớn nhất công khai; ablation tách rõ đóng góp của dữ liệu và của kiến trúc.
- **Nhược điểm:**
  - Phần lớn mức tăng đến từ dữ liệu (+7,8), không từ kiến trúc (+3,1). Bỏ bộ giọng tổng hợp SyntAct thì mức tăng của kiến trúc chỉ còn +2,1.
  - Baseline HuBERT là bản đã fine-tune cho nhận dạng lời nói; Whisper có thể chưa được tune đúng.
  - Chạy 1 seed; 6 bộ "chưa thấy" khá đặc biệt (giọng tổng hợp, âm thanh không lời, đọc số).
- **Cái gì hiệu quả, vì sao:** fine-tune trung gian trên dữ liệu cảm xúc đóng góp nhiều nhất. Block mở rộng chỉ giúp khi backbone đã học cảm xúc (71,1 → 74,2); áp lên HuBERT gốc thì giảm (63,3 → 61,3). Mở băng các tầng gốc (66,5) hoặc nhân ba số tầng (42,0) đều làm hại.
- **Take-away:** fine-tune trên dữ liệu cảm xúc đáng giá hơn tăng kích thước model (HuBERT XLarge thua Large). Khi chuyển sang bộ nhỏ, giữ tầng gốc đóng băng, chỉ train bản sao của tầng; lớp tuyến tính khởi tạo bằng 0 giúp model bắt đầu đúng từ model gốc.
- **Hướng phát triển:** tác giả đề xuất thêm MSP-Podcast và dự đoán arousal/valence/dominance liên tục. Còn mở: ngôn ngữ có thanh điệu (trên tiếng Miến Điện, model sau fine-tune còn kém XLS-R), và so với cách nhẹ hơn như LoRA/adapter ở cùng số tham số.
- **Trên ViSEC (nhóm đã chạy):** zero-shot UA 0,387, đoán 61% số câu là giận. Fine-tune theo đúng công thức của bài: UA 0,595 (chia theo người nói), 0,694 (chia theo câu).

### [2] EmotionThinker: suy luận cảm xúc bằng RL, có tăng cường ngữ điệu

- **Vấn đề:** model LLM giọng nói chỉ gán nhãn, không giải thích được, và nghe ngữ điệu kém.
- **Khoảng trống:** chưa có dữ liệu chú thích âm học chi tiết để dạy suy luận; LLM giọng nói nghe ngữ điệu yếu; thưởng chỉ dựa trên đáp án đúng/sai không kiểm soát được chất lượng lập luận (đúng nhãn nhưng lý lẽ sai).
- **Phương pháp:**
  - Tạo bộ dữ liệu lập luận EmotionCoT-35K bằng GPT-4o.
  - SFT tập trung vào ngữ điệu trên Qwen2.5-Omni-7B.
  - RL (GRPO) với thưởng cho đáp án đúng, cho định dạng, và cho chất lượng lập luận (đưa vào dần dần, có trọng số tin cậy).
- **Dữ liệu, metric, benchmark:** RL trên 30.000 mẫu EmotionCoT-35K; test trên IEMOCAP, MELD, và zero-shot trên RAVDESS, SAVEE (đều tiếng Anh). Metric: unweighted accuracy; chất lượng lập luận do GPT-4o chấm 1–5, thêm 4 người chấm, mỗi model chỉ 20 câu (tr. 8). So với 16 LLM giọng nói.
- **Kết quả:** cột Avg 68,89 accuracy, hơn model kế tiếp BLSP-Emo (65,41); điểm lập luận 3,98/5 (Bảng 2). Avg đo trên "overall test dataset", không phải trung bình cộng 4 bộ (70,73).
- **Ưu điểm:** một trong những bài đầu đưa RL kiểu R1 vào SER; đo định lượng được rằng một LLM giọng nói (Qwen2.5-Omni-7B) nghe ngữ điệu kém.
- **Nhược điểm:**
  - IEMOCAP và MELD có trong dữ liệu train (tr. 4), trong khi phần lớn baseline chạy zero-shot. Trên hai bộ zero-shot: RAVDESS thua BLSP-Emo (71,56 so với 72,00); SAVEE hơn model kế tiếp 2,4 điểm.
  - Lập luận được sinh khi GPT-4o đã biết nhãn đúng. GPT-4o vừa tạo dữ liệu vừa chấm điểm.
  - SFT ngữ điệu tăng khả năng nghe ngữ điệu từ khoảng 26% lên 75%, nhưng accuracy chỉ tăng 1,8.
- **Cái gì hiệu quả, vì sao:** RL chỉ với thưởng theo đáp án đã tăng accuracy nhiều hơn SFT trên cùng dữ liệu (62,91 so với 53,91, Bảng 4). Mọi biến thể V1–V6 đều xây trên model đã SFT ngữ điệu, không có bản bỏ bước này, nên không biết ngữ điệu giúp model cuối bao nhiêu.
- **Take-away:** "LLM giọng nói nghe ngữ điệu kém" là điều đo được, ít nhất với Qwen2.5-Omni-7B (khoảng 26–30% đúng cho từng thuộc tính). Thưởng mềm do model chấm phải được đưa vào dần và kiểm tra khớp với đáp án.
- **Hướng phát triển:** tác giả không có mục riêng. Còn mở: chấm lập luận độc lập với GPT-4o (so với F0/năng lượng đo thật), suy luận cảm xúc cho ngôn ngữ có thanh điệu, và đánh giá theo người nói.
- **Với tiếng Việt:** không train lại được (7B, cần GPT-4o). Có thể chạy zero-shot nếu lượng tử hoá 4-bit.

### [3] Emo-DNA: tách và căn chỉnh đặc trưng cảm xúc khi chuyển bộ dữ liệu

- **Vấn đề:** khi chuyển sang bộ dữ liệu không nhãn, kéo phân bố toàn cục lại gần nhau sẽ (a) căn chỉnh nhầm cả phần không liên quan cảm xúc, và (b) lẫn lớp.
- **Khoảng trống:** các phương pháp thích nghi miền không giám sát trước đây chỉ căn chỉnh phân bố toàn cục, không tách đặc trưng cảm xúc khỏi đặc trưng bộ dữ liệu (ngôn ngữ, người nói) và không giữ đúng lớp.
- **Phương pháp:**
  - Hai encoder: một cho cảm xúc, một cho "bộ dữ liệu". Contrastive đẩy hai loại đặc trưng tách xa nhau.
  - Căn chỉnh hai mức: theo lớp, dùng nhãn giả với ngưỡng tăng dần; và theo toàn bộ, dùng MK-MMD.
- **Dữ liệu, metric, benchmark:** 6 bộ: CASIA (Trung), EMODB (Đức), EMOVO (Ý), IEMOCAP, RAVDESS, SAVEE (Anh), ghép thành 30 cặp nguồn → đích. Metric WAR và F1 cho arousal và valence nhị phân. So với các phương pháp thích nghi miền không giám sát trước đó.
- **Kết quả:** trung bình 30 cặp nguồn → đích (6 bộ, 4 ngôn ngữ), arousal WAR 74,3 so với 60,0 khi không thích nghi.
- **Ưu điểm:** ablation rõ (căn chỉnh hai mức đóng góp chính); chạy 3 lần, có độ lệch chuẩn; model nhỏ chạy được trên CPU; có code.
- **Nhược điểm:**
  - Chỉ làm arousal/valence nhị phân trên MFCC, không dùng model pretrain.
  - Đánh giá kiểu transductive: train bằng audio không nhãn của chính tập đích rồi test trên tập đó (Task setup, tr. 6). Bài không nói cách chọn checkpoint khi đích không có nhãn.
- **Cái gì hiệu quả, vì sao:** căn chỉnh hai mức đóng góp chính (Bảng 4). Bỏ ngưỡng của nhãn giả thì arousal WAR thấp hơn cả khi bỏ hẳn loss căn chỉnh theo lớp (63,3 so với 64,8), dù F1 cao hơn (72,0 so với 70,5) (Bảng 6, tr. 8); bài cho là nhãn giả nhiễu làm lẫn lớp.
- **Take-away:** khi chuyển ngôn ngữ, nên tách thông tin bộ dữ liệu ra khỏi thông tin cảm xúc trước khi căn chỉnh. Trong thiết lập của bài (bộ diễn xuất, MFCC, nhãn nhị phân), arousal đạt WAR cao hơn valence (74,3 so với 58,6, Bảng 4); chưa đủ để khái quát.
- **Hướng phát triển:** tác giả đề xuất thêm modality khác. Còn mở: dùng đặc trưng từ model pretrain thay MFCC, phân loại nhiều lớp, ngôn ngữ có thanh điệu (tiếng Trung chỉ là đích trong 5/30 cặp), và chọn model khi đích không có nhãn.
- **Với tiếng Việt:** lỗi zero-shot của ExHuBERT là lệch arousal ở mức toàn bộ dữ liệu. Cách "trừ độ lệch" nhóm đã thử (arousal 0,579 → 0,614) chính là dạng thô nhất của căn chỉnh mức toàn bộ. Emo-DNA là bản đầy đủ, thêm căn chỉnh theo lớp.

### [4] PCM: ghép đường cao độ vào model pretrain bằng cross-attention

- **Vấn đề:** các tầng cao của wav2vec 2.0 làm mờ thông tin cao độ.
- **Khoảng trống:** cách trước đó (bài gốc ViSEC, Pitch-fusion [8]) nhúng cao độ bằng CNN, chỉ nhìn từng đoạn cục bộ nên có thể làm méo hình dạng chung của đường cao độ, trong khi hình dạng mới là thứ mang cảm xúc.
- **Phương pháp:** trích cao độ bằng Praat, nhúng bằng lớp tuyến tính hoặc CNN, dùng làm query của cross-attention trên đặc trưng wav2vec2 đóng băng.
- **Dữ liệu, metric, benchmark:** MSP-Podcast v1.11 và IEMOCAP (Anh, chia theo người nói), MVD (Hàn; lấy 10.000 câu từ 300 diễn viên, không nói có tách người nói). Metric CCC cho valence, arousal, dominance. So với wav2vec2 đóng băng không có nhánh cao độ.
- **Kết quả:** CCC trung bình của biến thể tốt nhất mỗi bộ: IEMOCAP 0,610 → 0,646, MSP-Podcast 0,564 → 0,571, tiếng Hàn 0,504 → 0,555 (Bảng 2). Nhưng trên MSP-Podcast 2/3 biến thể thấp hơn mốc (0,552; 0,556), trên IEMOCAP bản CNN cũng vậy (0,593). Khi model pretrain khác ngôn ngữ với dữ liệu, nhúng bằng CNN tốt hơn tuyến tính.
- **Ưu điểm:** đơn giản, cắm vào model nào cũng được; có thí nghiệm lệch ngôn ngữ; IEMOCAP và MSP-Podcast chia theo người nói; có code.
- **Nhược điểm:** 1 seed; biến thể tốt nhất đổi theo từng bộ và được chọn khi nhìn kết quả test; kết luận về CNN dựa trên một cặp so sánh chênh khoảng 0,02 CCC; chỉ thử ngôn ngữ không thanh điệu.
- **Cái gì hiệu quả, vì sao:** nhúng tuyến tính tốt nhất trên IEMOCAP (0,645–0,646); bài cho là vì nó giữ hình dạng chung của đường cao độ. Chuẩn hoá z-score làm hại trên MSP-Podcast; bài cho là vì cao độ ở bộ này ít khác nhau giữa valence cao và thấp (chênh độ lệch chuẩn 4,56, so với 16,74 ở IEMOCAP, Bảng 1). Đây là giả thuyết, chưa có thí nghiệm kiểm.
- **Take-away:** model pretrain đóng băng vẫn thiếu cao độ ở tầng cao; chuẩn hoá cao độ nên được thử như một tham số; model khác ngôn ngữ với dữ liệu thì nhúng bằng CNN tốt hơn tuyến tính.
- **Hướng phát triển:** tác giả đề xuất chạy trên nhiều ngôn ngữ hơn. Còn mở: tách phần cao độ do thanh điệu khỏi phần do cảm xúc, và dùng cho phân loại cảm xúc thay vì chỉ hồi quy theo chiều. Nhóm thử hướng này ở mục 3a.5.
- **Với tiếng Việt:** ghép nhánh cao độ vào ExHuBERT. Tiếng Việt có thanh điệu nên đường cao độ thô lẫn cả thanh điệu lẫn cảm xúc; PCM chưa xử lý điều này.

### [5] SAILER: hệ thống đơn giản đạt top đầu Interspeech 2025 SER Challenge

- **Vấn đề:** giọng tự nhiên có nhãn chủ quan và lệch lớp nặng; các đội dẫn đầu thường dùng ensemble lớn, khó tái lập.
- **Khoảng trống:** phần lớn hệ thống dùng nhãn cứng theo đa số phiếu nên bỏ phí khoảng 19% dữ liệu train (câu không có đa số); tăng dữ liệu cho lớp hiếm ít được thử.
- **Phương pháp:**
  - Whisper-large-v3 (đóng băng, chỉ train phần đầu ra, tr. 3) + RoBERTa-large đọc transcript, ghép nối. Tập test không phát transcript [7, tr. 2], nên phải dùng ASR.
  - Học phân bố nhãn của người gán bằng loss KL.
  - Trộn audio lớp đông với lớp hiếm; bỏ ngẫu nhiên 20% phiếu gán nhãn.
  - Ensemble 3 model.
- **Dữ liệu, metric, benchmark:** MSP-Podcast v1.12, 8 cảm xúc: train 84.260 câu (2.114 người nói), test kín 3.200 câu (256 người nói, cân bằng 400 câu mỗi lớp), chia theo người nói. Metric xếp hạng Macro-F1. Benchmark là bảng xếp hạng Interspeech 2025 SER Challenge (93 đội).
- **Kết quả:** Macro-F1 test 0,4281 (ensemble 3 model), hạng 2 ở task 1 [7, Bảng 2]. Bài tự mâu thuẫn về model đơn: tóm tắt viết model đơn vượt hơn 95% bài nộp; phần mở đầu gán mức 95% cho bản ensemble; §4.3 ghi model đơn đạt top 15.
- **Ưu điểm:** **bằng chứng mạnh nhất trong 5 bài**, vì tập test kín do ban tổ chức chấm và chia theo người nói. Đơn giản, có trọng số.
- **Nhược điểm:** bảng thành phần đo trên development, 1 seed; các mẹo nhỏ chỉ tăng 0,002–0,005, nằm trong nhiễu.
- **Cái gì hiệu quả, vì sao** (development, 1 seed): ghép văn bản (0,383 → 0,402, Bảng 2) và ensemble (0,411 → 0,431, Bảng 5) tăng nhiều nhất. Tăng dữ liệu chỉ thêm 0,005 Macro-F1 nhưng tăng mAP lớp hiếm 0,301 → 0,321–0,336 (Bảng 3). Whisper hơn WavLM 0,007 (Bảng 2); bài cho là nhờ dữ liệu pretrain lớn hơn, không kiểm thêm.
- **Take-away:**
  - Bài chứng minh: công thức dẫn đầu 2025 là model giọng nói lớn + model văn bản đọc lời + xử lý lệch lớp + ensemble.
  - Bài chỉ nêu, không tự thử: "kiến trúc phần đầu ra ít ảnh hưởng" (dựa vào tài liệu khác, tr. 2); "học phân bố nhãn tốt hơn cross-entropy" (không có bảng so; §5 còn dẫn nghiên cứu cho thấy soft cross-entropy thắng KL).
- **Hướng phát triển:** tác giả đề xuất dùng model pretrain riêng cho cảm xúc (emotion2vec), học thêm giới tính và tuổi. Còn mở: nhánh văn bản giúp bao nhiêu khi ASR kém (ngôn ngữ ít tài nguyên), và báo nhiều seed.
- **Với tiếng Việt:** nhánh văn bản cần ASR tiếng Việt (PhoWhisper → PhoBERT). Trọng số Whisper-large-v3 cảm xúc dùng được làm baseline zero-shot thứ hai.

### [6] emotion2vec (bài bổ sung): pretrain tự học cho biểu diễn cảm xúc

- **Vấn đề:** cần một biểu diễn giọng nói chung cho các tác vụ cảm xúc, chỉ cần thêm một lớp nhẹ, không phải fine-tune model lớn.
- **Khoảng trống:** wav2vec 2.0, HuBERT, WavLM được pretrain trên giọng đọc trung tính; fine-tune thì tốn kém; model riêng cho cảm xúc trước đó (Vesper [22]) chưa chứng minh dùng được cho nhiều tác vụ.
- **Phương pháp:** pretrain tiếp data2vec 2.0 trên 262 giờ giọng cảm xúc tiếng Anh không nhãn, loss mức khung + mức câu, chưng cất thầy–trò.
- **Dữ liệu, metric, benchmark:** IEMOCAP 4 lớp (leave-one-session-out), MELD, RAVDESS, SAVEE và 9 bộ ngôn ngữ khác. Metric WA, UA. So với WavLM, data2vec 2.0, Vesper khi đóng băng + lớp tuyến tính.
- **Kết quả:** đóng băng + lớp tuyến tính đạt IEMOCAP WA 71,79, vượt WavLM-large (70,03) và data2vec 2.0 mà nó khởi tạo từ (68,58) (Bảng 2).
- **Ưu điểm:** model base (94M) đóng băng đã vượt WavLM-large lớn gấp 3; thử trên nhiều tác vụ (SER 10 ngôn ngữ, bài hát, hội thoại, sentiment); có code và trọng số.
- **Nhược điểm:**
  - IEMOCAP có trong dữ liệu pretrain.
  - Các số có dấu \* chọn model theo tập test.
  - Các bộ ngôn ngữ khác chia ngẫu nhiên theo câu.
  - Ý tưởng mới (loss mức câu) chỉ thêm khoảng 1,1 UA.
- **Take-away:**
  - Bài chứng minh: pretrain tiếp trên giọng cảm xúc không nhãn là cách rẻ để có biểu diễn tốt cho SER; khởi tạo từ model pretrain quan trọng hơn loss mới (Bảng 8–9).
  - Nhóm tự quan sát, không phải kết quả của bài: trên ViSEC, lấy trung bình nhiều tầng tốt hơn chỉ dùng tầng cuối (mục 3a.1). Bảng 8–11 của bài không so theo tầng.
- **Hướng phát triển:** tác giả đã ra emotion2vec+ với dữ liệu nhãn giả lớn hơn. Còn mở: pretrain tiếp trên giọng tiếng Việt không nhãn, và đánh giá theo người nói trên các bộ không phải tiếng Anh.
- **Với tiếng Việt:** là baseline của nhóm. Linear probe trên ViSEC đạt UA 0,529, thua ExHuBERT fine-tune 0,595 ở cả 5/5 fold.

## 1.5 So sánh chéo

**Bảng so sánh các bài.** Số giữa các bài không so trực tiếp được vì khác dữ liệu, cách chia và thước đo.

| Bài | Phương pháp | Dữ liệu (ngôn ngữ) | Metric | Kết quả chính |
|---|---|---|---|---|
| ExHuBERT [1] | Fine-tune HuBERT trên 37 bộ cảm xúc + nhân đôi tầng | EmoSet++; 6 bộ ngoài để test (15 ngôn ngữ, không có tiếng Việt) | UA | 74,2 (6 bộ chưa thấy) |
| EmotionThinker [2] | LLM giọng nói 7B, SFT ngữ điệu + RL (GRPO) | EmotionCoT-35K; IEMOCAP, MELD, RAVDESS, SAVEE (Anh) | Accuracy; điểm lập luận 1–5 | 68,89 accuracy (cột Avg của bài) |
| Emo-DNA [3] | Tách đặc trưng cảm xúc/bộ dữ liệu + căn chỉnh hai mức | 6 bộ, 30 cặp nguồn → đích (Anh, Đức, Ý, Trung) | WAR, F1 | Arousal 74,3 so với 60,0 không thích nghi |
| PCM [4] | Nhúng đường cao độ, cross-attention với wav2vec2 đóng băng | MSP-Podcast, IEMOCAP, MVD (Anh, Hàn) | CCC | IEMOCAP 0,610 → 0,646 |
| SAILER [5] | Whisper + RoBERTa, học phân bố nhãn, tăng dữ liệu, ensemble 3 model | MSP-Podcast v1.12, test kín (Anh) | Macro-F1 | 0,4281, hạng 2 ở task 1 |
| emotion2vec [6] | Pretrain tiếp data2vec 2.0 trên giọng cảm xúc không nhãn | 262 giờ không nhãn; IEMOCAP + 12 bộ khác (Anh + 9 ngôn ngữ) | WA, UA | IEMOCAP WA 71,79 |

| Bài | Ưu điểm | Nhược điểm |
|---|---|---|
| ExHuBERT [1] | Model đa ngữ liệu lớn nhất công khai; ablation rõ | Phần lớn mức tăng do dữ liệu; 1 seed; không rõ cách chia 6 bộ test |
| EmotionThinker [2] | Giải thích được; đo được Qwen2.5-Omni-7B nghe ngữ điệu kém | IEMOCAP/MELD có trong train; GPT-4o vừa tạo dữ liệu vừa chấm |
| Emo-DNA [3] | 3 lần chạy, có độ lệch; chạy được trên CPU; có code | Chỉ MFCC, nhãn nhị phân; transductive; chọn checkpoint chưa rõ |
| PCM [4] | Đơn giản, về nguyên tắc gắn được vào model pretrain khác (bài chỉ thử wav2vec2); IEMOCAP, MSP-Podcast chia theo người nói | 1 seed; mức chênh nhỏ, 2/3 biến thể thua mốc trên MSP-Podcast; chưa thử ngôn ngữ có thanh điệu |
| SAILER [5] | Test kín, chia theo người nói; tái lập được | Ablation trên development, 1 seed; cần ASR |
| emotion2vec [6] | Đóng băng + tuyến tính đã mạnh; dùng được nhiều tác vụ | IEMOCAP có trong dữ liệu pretrain; nhiều bộ chia theo câu |

**Độ mạnh bằng chứng:**

| Bài | Chia theo người nói | Test kín | Nhiều seed | Baseline cân bằng | Độ mạnh bằng chứng |
|---|---|---|---|---|---|
| SAILER | ✅ | ✅ | ❌ | ✅ | 1 |
| Emo-DNA | 🟡ª | ❌ | ✅ | ✅ | 2 |
| PCM | 🟡ᵇ | ❌ | ❌ | 🟡 | 3 |
| ExHuBERT | 🟡 | ❌ | ❌ | ❌ | 4 |
| EmotionThinker | ❌ | ❌ | ❌ | ❌ | 5 |

ª Khác bộ nên khác người nói, nhưng transductive: train bằng audio không nhãn của chính tập đích rồi test trên đó; không nêu cách chọn checkpoint. ᵇ MVD không nói có tách người nói.

**Nhận xét chung:**
1. **Không xếp hạng được các bài theo con số, và con số không đi cùng độ mạnh bằng chứng.** Các số ở bảng trên khác bộ dữ liệu, cách chia và thước đo (EmotionThinker 68,89 accuracy trên 4 bộ tiếng Anh; Emo-DNA 74,3 WAR arousal nhị phân; ExHuBERT 74,2 UA trên 6 bộ khác). EmotionThinker có bằng chứng yếu nhất.
2. **Dữ liệu và cách khởi tạo thường đóng góp nhiều hơn thay đổi kiến trúc hay loss.** Ví dụ: EmoSet++ +7,8 so với kiến trúc +3,1 (ExHuBERT); khởi tạo +10 so với loss mới +1,1 (emotion2vec). Ngoại lệ: trong EmotionThinker, RL chỉ với thưởng theo đáp án hơn SFT trên cùng dữ liệu +9,0 (62,91 so với 53,91), nhiều hơn hẳn SFT ngữ điệu (+1,8).
3. **Gần như không bài nào chạy nhiều seed,** nên các mức tăng dưới 2–3 điểm chưa chắc vượt nhiễu.
4. **Hai chỗ trông như mâu thuẫn, nhưng thật ra chưa so được:**
   - **Whisper** kém nhất trong ExHuBERT (fine-tune cả model) nhưng tốt nhất trong EmoBox và SAILER (đều đóng băng; trong SAILER chỉ hơn WavLM 0,007, 1 seed). Ba giao thức khác nhau.
   - **Cao độ: bằng chứng lẫn lộn.** PCM: trên MSP-Podcast 2/3 biến thể thua mốc, bản tốt nhất chỉ +0,007; chọn biến thể khi nhìn test, 1 lần chạy. EmotionThinker không có thí nghiệm bỏ SFT ngữ điệu, nên cũng không kết luận được là cao độ không giúp.
5. **Không bài nào trong 6 bài trên đánh giá trên tiếng Việt.** Trong các bảng kết quả chính, ngôn ngữ thanh điệu chỉ có tiếng Trung: CASIA trong Emo-DNA và Mandarin Emotional Speech trong ExHuBERT (Bảng 1).

## 1.6 Trong nước

Bài trong nước đạt chuẩn venue là EmoDim (Information Sciences, Q1 theo SJR 2024 [14]), nhưng không có bản mở toàn văn (tra ngày 29/10/2026). Vì vậy nhóm phân tích EmoDim ở mức thông tin công khai. Bài gốc ViSEC (Pitch-fusion, ICASSP 2024, hạng B) không đạt chuẩn venue, nhưng là bài duy nhất đã thử cao độ trên ViSEC nên cũng được tóm tắt. Các công trình còn lại (chưa đạt chuẩn venue hoặc chưa có bài đầy đủ) nằm trong bảng ở cuối mục.

### [9] EmoDim (trong nước): học tương phản độc lập theo từng chiều cảm xúc, có nhãn giả

*Chỉ dựa trên tiêu đề, thông tin công khai và repo code; nhóm không đọc được toàn văn.*

- **Vấn đề:** nhận dạng cảm xúc qua giọng nói, có đánh giá trên ViSEC (tiếng Việt).
- **Phương pháp:** học tương phản (contrastive) riêng cho từng chiều cảm xúc (arousal, valence), kết hợp nhãn giả (theo tiêu đề bài).
- **Kết quả:** 77,40 UA trên ViSEC, cao nhất trong các số công bố trên bộ này.
- **Ưu điểm:** nhóm Việt Nam (ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi), venue Q1; có repo code công khai.
- **Nhược điểm:** repo không có file chia dữ liệu và thiếu script train, nên không tái lập hay so trực tiếp được. Bài báo có nêu cách chia ViSEC hay không thì nhóm chưa kiểm tra được.
- **Take-away cho nhóm:** tách arousal và valence là một hướng để thử. Nhưng với model đã fine-tune của nhóm, lỗi không tập trung ở trục kích động (mục 4.1), nên chưa có lý do riêng từ dữ liệu ViSEC để ưu tiên hướng này. Con số 77,40 cũng chưa thể so với kết quả chia theo người nói của nhóm.
- **Hướng phát triển:** đánh giá lại theo người nói, công bố file chia và script train.

### [8] Pitch-fusion (bài gốc ViSEC): ghép đường cao độ vào wav2vec 2.0 bằng cross-attention

*Chỉ dựa trên tóm tắt, repo [github.com/thanhpv2102/ViSEC](https://github.com/thanhpv2102/ViSEC) và số do bài khác trích lại ([4], [13]); nhóm không có toàn văn.*

- **Vấn đề:** SER cho ngôn ngữ có thanh điệu, nơi model làm trên tiếng Anh chưa chắc đáng tin; chưa có bộ SER tiếng Việt công khai (theo tóm tắt).
- **Khoảng trống:** model như wav2vec 2.0 không đưa cao độ vào tường minh, trong khi cao độ quan trọng ở ngôn ngữ thanh điệu (tóm tắt; PCM [4, tr. 2]).
- **Phương pháp** (tóm tắt + code):
  - Đường cao độ (Kaldi pitch) nội suy về độ dài sóng âm, mã hoá bằng một CNN cùng kiến trúc bộ trích đặc trưng của wav2vec 2.0.
  - Cross-attention hai chiều giữa cao độ và đặc trưng wav2vec 2.0, rồi self-attention, trung bình theo thời gian, lớp phân loại.
  - Repo fine-tune wav2vec2-base-vi (chỉ đóng băng CNN), 30 epoch, cho cả bản có cao độ lẫn bản mốc.
- **Dữ liệu, metric, benchmark:** giới thiệu ViSEC (5.280 câu, 147 người nói, 4 lớp), cùng các bộ tiếng Trung, tiếng Thái (theo [4, tr. 4] và [13]). Tóm tắt gọi metric là "weighted accuracy", nhưng code tính `balanced_accuracy_score`, tức UA. So với wav2vec 2.0 không có nhánh cao độ.
- **Kết quả:** theo tóm tắt, hơn wav2vec 2.0 từ 9,53 đến 21,11 điểm trên các bộ thanh điệu. Trên ViSEC, theo Wang et al. [13, Bảng VI]: UA 72,72 so với 61,74, chia 4.224 / 528 / 528 câu (80/10/10 giữ tỷ lệ lớp, Bảng II), không ghi tách người nói.
- **Cái gì hiệu quả, vì sao:** không kiểm được, vì không đọc được ablation (nếu có).
- **Ưu điểm:** bộ SER tiếng Việt công khai đầu tiên, có nhãn vùng miền; ý tưởng đơn giản; có code.
- **Nhược điểm:**
  - Không ghi tách người nói, trong khi một người nói chiếm 42% số câu ViSEC; repo không có file chia.
  - Script train chỉ chấm validation sau mỗi epoch, không có bước chọn checkpoint hay chấm test, và import hai lớp không có trong file model nên không chạy được nguyên trạng.
  - PCM [4, tr. 4] viết bài này fine-tune model pretrain tiếng Anh, nhưng repo nạp wav2vec2-base-vi.
- **Take-away:** mức +11 điểm đo khi cùng người nói có ở cả train và test. Nhóm thêm nhánh cao độ (kiểu PCM, trên ExHuBERT), chia theo người nói, thì chênh UA chỉ −0,003 đến +0,005, khoảng tin cậy đều chứa 0 (mục 3a.5). Hai thí nghiệm khác backbone và cách ghép, nên chưa kết luận được mức tăng của Pitch-fusion là do lộ người nói.
- **Hướng phát triển:** không kiểm được đề xuất của tác giả. Còn mở: chạy lại khi chia theo người nói, tách cao độ do thanh điệu khỏi cao độ do cảm xúc.

**Tổng hợp kết quả trong nước** (số của bài khác lấy từ tóm tắt hoặc nguồn trích lại; chưa đối chiếu toàn văn):

| Công trình | Venue | Dữ liệu | Kết quả (UA) | Cách chia |
|---|---|---|---|---|
| Pitch-fusion [8] | ICASSP 2024 (hạng B) | ViSEC, 4 lớp | 72,72 (mốc wav2vec 2.0 không có cao độ: 61,74), theo [13] | 80/10/10 theo câu, không ghi tách người nói |
| EmoDim [9] | Information Sciences (Q1) | ViSEC, 4 lớp | 77,40 | Chưa kiểm được |
| Nhóm: ExHuBERT fine-tune (mục 3a.3) | — | ViSEC, 4 lớp | 69,4 (chia theo câu); 59,5 (chia theo người nói) | Cả hai cách |
| VLSP 2025 SER [23] | Workshop VLSP 2025 | Bộ dữ liệu riêng, 2 lớp | Không so được với ViSEC | — |

**Hai kết quả đã công bố trên ViSEC ([8], [9]) đều chia theo câu hoặc chưa rõ cách chia**; khi chia theo câu, cùng người nói có ở cả train và test. Nhóm chạy ExHuBERT fine-tune theo cả hai cách chia: **chia theo câu đạt 0,694, chia theo người nói chỉ 0,595** (UA trung bình fold). Vậy các số công bố trước đây có thể cao hơn khả năng với người nói mới: chênh +0,099 theo trung bình fold, +0,117 UA gộp, còn +0,062 UA gộp nếu bỏ speaker 0 (mục 3a.3).

## 1.7 Khoảng trống và hướng của nhóm

1. **Chưa thấy đánh giá ViSEC theo người nói** trong các bài nhóm đã đọc. Nhóm báo cáo kết quả chia theo người nói, kèm khoảng tin cậy bootstrap theo người nói.
2. **Model hướng cảm xúc dùng zero-shot đánh giá quá cao mức kích động của giọng đọc, nhất là đoạn ngắn.** ExHuBERT zero-shot xem 81,7% câu ViSEC là kích động cao (thực tế 51,0%), và 24–57% đoạn 3 giây của giọng đọc trung tính là kích động (mục 3a.4). Chưa tách được tác dụng của riêng tiếng Việt hay thanh điệu: nghe nguyên câu thì tiếng Việt và tiếng Anh gần như không khác. Sau khi fine-tune trên ViSEC, lệch này biến mất (mục 4.2).
3. **Lợi ích của cao độ trên tiếng Việt chưa được kiểm khi chia theo người nói.** Pitch-fusion [8] tăng khoảng 11 điểm UA trên ViSEC, nhưng chia theo câu (80/10/10, không ghi tách người nói). Khi chia theo người nói, nhánh cao độ nhóm thêm vào ExHuBERT chênh khoảng 0 (mục 3a.5). Thích nghi miền (Emo-DNA) mới được thử với MFCC và nhãn nhị phân, chưa thử với model pretrain và 4 lớp như ViSEC. Đây là nội dung ablation và cải tiến ở các phần sau.

# Phần 2. Chạy demo trên ViSEC (20%)

Nhóm dùng code và checkpoint công khai của hai model pretrain hướng cảm xúc, chạy trên ViSEC theo cùng cách chia người nói.

## 2.1 emotion2vec+base, embedding + LogisticRegression
- **Model:** emotion2vec+base [6], tải qua FunASR/ModelScope.
- **Cách chạy:** trích embedding 768 chiều, train LogisticRegression cân bằng lớp. Scripts 02, 04, 05, 07 trong [code/scripts/](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts).

| Đặc trưng (5 fold theo người nói; trung bình fold) | WA | UA | F1 macro |
|---|---|---|---|
| Đoán luôn lớp đông nhất | 28,5 | 25,0 | — |
| Tầng cuối (tầng 8) | 49,52 ± 4,31 | 50,17 ± 5,39 | 49,13 ± 5,49 |
| Tầng 7 (cao nhất trên test) | 51,31 ± 4,91 | 51,79 ± 5,28 | 50,94 ± 5,94 |
| **Trung bình 8 tầng** | **52,33 ± 3,74** | **52,94 ± 4,23** | **52,16 ± 4,72** |

- Nguồn: [layerwise_probe.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/layerwise_probe.csv); mọi dòng cùng cấu hình LogisticRegression (C = 0,1, cân bằng lớp). Baseline ban đầu với C = 1, không cân bằng lớp, đạt UA 48,90 ± 4,99 ([cv_predictions.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/cv_predictions.csv)).
- Dòng "tầng 7" và "trung bình 8 tầng" được chọn sau khi nhìn kết quả trên chính 5 fold test, nên là số lạc quan. File chỉ lưu trung bình và độ lệch chuẩn, không lưu UA từng fold, nên không so theo cặp được (mục 3a.1).
- Lỗi chính của baseline: happy và neutral nhầm qua lại (373 câu happy bị đoán thành neutral, 383 câu neutral bị đoán thành happy).

## 2.2 ExHuBERT
- **Model:** ExHuBERT [1], checkpoint `amiriparian/ExHuBERT` trên Hugging Face, ghim phiên bản. Đây là HuBERT-large [16] được mở rộng lên 48 tầng và fine-tune trên 37 bộ dữ liệu cảm xúc. Đầu ra 6 ô: 2 mức kích động (thấp/cao) × 3 mức cảm xúc (tiêu cực/trung tính/tích cực).
- **Sửa để chạy được:** code gốc không tương thích với transformers mới (lỗi lớp attention, import `deepspeed`). Bản sửa nằm ở [exhubert_common.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/exhubert_common.py).
- **Bốn cách dùng, tăng dần mức thích nghi với tiếng Việt** (Hình 2):

| Cách dùng ExHuBERT (5 fold theo người nói) | UA 4 lớp (trung bình fold) | UA kích động (2 lớp) |
|---|---|---|
| Zero-shot (ánh xạ 6 ô → 4 lớp) | 0,387 | 0,579 |
| Hiệu chỉnh đầu ra, không dùng nhãn | 0,424 | 0,614 |
| Embedding + LogisticRegression (trung bình 25 tầng) | 0,545 | 0,713 |
| **Fine-tune 24 tầng mở rộng (giữ nguyên 24 tầng gốc)** | **0,595 ± 0,058** | **0,739** |

- UA gộp: zero-shot 0,379, fine-tune 0,576 ([report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục A7). Hai dòng giữa chỉ có UA theo fold.
- Fine-tune hơn emotion2vec (trung bình 8 tầng) ở cả 5/5 fold, trung bình +6,6 điểm UA theo fold ([EXHUBERT.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/EXHUBERT.md) §5d). Không có dự đoán từng câu của emotion2vec 8 tầng nên không tính được chênh lệch UA gộp.
- Chi tiết và cách chạy trên Kaggle: [code/EXHUBERT.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/EXHUBERT.md) §3–5d.

![Hình 2. UA 4 lớp (trung bình 5 fold theo người nói) của các cách chạy demo ở Phần 2. Điểm rỗng: cấu hình chọn sau khi đã thấy kết quả test.](build/figures/demo.png)

---

# Phần 3a. Ablation (Phần 3 chiếm 30%, gồm 3a và 3b)

Mỗi ablation trả lời một câu hỏi. Trừ khi ghi khác, mọi kết quả là 5 fold chia theo người nói, 1 seed. Cột UA là trung bình fold ± độ lệch chuẩn; cột chênh lệch là UA gộp kèm KTC theo người nói (mục 0.3). Mục 3a.4 là phân tích chẩn đoán trên dữ liệu ngoài ViSEC, không phải ablation.

## 3a.1 Tầng nào của emotion2vec tốt nhất?
- Tầng 1 (UA 51,6) và tầng 7 (51,8) cao hơn tầng cuối (50,2). Trung bình 8 tầng cao nhất (52,9), hơn tầng cuối 2,8 điểm (trung bình fold). Cùng cấu hình classifier (2.1).
- **Kết luận (dấu hiệu, chưa chắc chắn):** thông tin cảm xúc có vẻ nằm rải rác ở nhiều tầng.
  - Tầng và cách gộp được chọn trên chính các fold test.
  - Mức chênh 1,4–2,8 điểm nhỏ hơn độ lệch chuẩn theo fold (4–5 điểm), và chưa có so sánh theo cặp.
  - Muốn chắc chắn cần chọn tầng bằng cross-validation lồng nhau và lưu UA từng fold.

## 3a.2 Nên dùng ExHuBERT thế nào?
Bảng ở mục 2.2.
- **Zero-shot đoán 61% câu là giận.** Model zero-shot đánh giá quá cao mức kích động của các câu ViSEC: 81,7% câu bị đoán kích động cao (angry hoặc happy), trong khi thực tế là 51,0%. Trên ViSEC, lỗi này **không nặng hơn ở câu ngắn hơn**: 82,6% với câu ≤ 1,5 giây, 84,2% với câu 2–3 giây, 75,9% với câu 3–5 giây ([report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md) mục 3). Vậy độ dài câu không giải thích được lỗi này; mục 3a.4 cho thấy cũng chưa quy được cho riêng tiếng Việt. Thứ tự xếp hạng vẫn đúng: xác suất ô "kích động cao, tiêu cực" trung bình 0,86 với câu angry, khoảng 0,5 với các lớp khác.
- **Hiệu chỉnh không cần nhãn** (trừ độ lệch trung bình) tăng UA từ 0,387 lên 0,424. Trừ độ lệch theo từng người nói lại làm kết quả xấu đi (0,382), vì người nói ở ViSEC có tỷ lệ cảm xúc rất lệch.
- **Dò theo tầng:** tầng giữa (cặp 9–14) tốt nhất, các tầng cuối giảm dần. Tầng cuối có lẽ đã bị fine-tune quá sát vào 6 ô của dữ liệu nước ngoài.
- **Fine-tune** cho kết quả tốt nhất. Phải chạy fp32: chạy fp16 thì loss thành NaN ngay epoch 1.

## 3a.3 Chia theo người nói hay theo câu?
Cùng công thức fine-tune ExHuBERT, chỉ đổi cách chia (Hình 3; [exhubert_finetune_utt_preds.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/exhubert_finetune_utt_preds.csv)):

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

![Hình 3. Chia theo người nói và theo câu (UA trung bình 5 fold). Hàng dưới: đoán cảm xúc phổ biến nhất của người nói, không nghe âm thanh.](build/figures/split.png)

## 3a.4 E1: ExHuBERT có nghe giọng đọc trung tính thành "kích động" không?
- **Cách làm:** chạy ExHuBERT zero-shot trên giọng **đọc trung tính**:
  - VIVOS [18] test: 760 câu, 19 người đọc tiếng Việt;
  - FLEURS [19]: 361–400 bản đọc mỗi ngôn ngữ (tiếng Việt, tiếng Anh, tiếng Quan Thoại); trong đó **149 câu có ở cả ba ngôn ngữ** được dùng để so theo cặp.
- **Kết quả** (Hình 4; [exhubert_neutral_reference.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/exhubert_neutral_reference.csv)):
  1. **Trên FLEURS, độ dài đoạn nghe ảnh hưởng mạnh nhất.** Nghe nguyên câu (khoảng 10 giây) thì chỉ 2–4% câu bị xem là kích động; cắt còn 3 giây thì lên 13–27%. Trên VIVOS (câu ngắn hơn, trung vị 3,5 giây) mức thay đổi nhỏ hơn nhiều: 51,6% khi nghe nguyên câu, 57,0% khi cắt 3 giây.
  2. **Chênh lệch giữa các ngôn ngữ chỉ xuất hiện ở đoạn 3 giây.** Cùng câu, cắt 3 giây: tiếng Việt cao hơn tiếng Anh +0,10 [+0,04; +0,16], tiếng Quan Thoại cao hơn +0,13. Nghe nguyên câu thì gần như bằng 0: tiếng Việt − tiếng Anh +0,004 [−0,015; +0,022].
  3. **Người nói và bộ dữ liệu ảnh hưởng lớn.** Ở đoạn 3 giây, VIVOS 57% so với FLEURS-vi 24%. Trong VIVOS, từng người đọc dao động 15–97%.
- Số liệu và KTC tính lại: [report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục A8.
- **Kết luận:**
  - Model zero-shot đánh giá quá cao mức kích động của đoạn ngắn. Ở đoạn ngắn, hai ngôn ngữ có thanh điệu bị đẩy lên nhiều hơn tiếng Anh.
  - Đây chưa phải bằng chứng về thanh điệu: mỗi ngôn ngữ trong FLEURS do người đọc khác nhau thu âm, và chênh lệch biến mất khi nghe nguyên câu.
  - E1 đo model **zero-shot**. Sau khi fine-tune trên ViSEC, ExHuBERT đoán 49,6% số câu là kích động cao, gần đúng tỉ lệ thật 51,0%. Nên E1 không giải thích được lỗi của model đã fine-tune (mục 4.2).

![Hình 4. Tỉ lệ câu đọc trung tính bị ExHuBERT zero-shot xem là kích động cao, khi nghe nguyên câu và khi cắt đoạn 3 giây.](build/figures/e1.png)

## 3a.5 Nhánh cao độ (theo PCM [4])
- **Cách làm:** thêm đường cao độ (Praat qua Parselmouth [20], 10 ms) vào ExHuBERT qua cross-attention, ghép với vector gộp trước lớp phân loại. Thử 3 biến thể: tuyến tính hoặc CNN, chuẩn hoá theo câu hoặc theo người nói.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| ExHuBERT fine-tune (mốc) | 0,595 ± 0,058 | — | — |
| + cao độ tuyến tính, chuẩn hoá theo câu (như PCM) | 0,595 ± 0,063 | −0,003 [−0,013; +0,010] | 3/5 |
| + cao độ CNN, chuẩn hoá theo câu | 0,595 ± 0,042 | −0,002 [−0,016; +0,013] | 2/5 |
| + cao độ CNN, chuẩn hoá theo người nói | 0,603 ± 0,050 | +0,005 [−0,005; +0,023] | 4/5 |

- **Kết luận:** nhánh cao độ dùng F0 thô, train 4 epoch, **không cải thiện** UA: cả ba KTC đều chứa 0. Kết quả này không cho biết cao độ có ích hay không với SER tiếng Việt, vì nhánh này chưa tách phần cao độ do thanh điệu khỏi phần do cảm xúc.
  - Bản chuẩn hoá theo người nói nhích lên, nhưng 3 trong 4 fold thắng của nó chỉ hơn dưới 0,005.
  - Bản này dùng toàn bộ âm thanh (không dùng nhãn) của người nói test để chuẩn hoá, tức là transductive.
- **Giới hạn:**
  - Chưa kiểm tra module có thật sự dùng cao độ hay không (ví dụ xáo trộn F0 lúc test), và chưa thử train lâu hơn 4 epoch. Vì vậy kết quả "không cải thiện" chưa loại trừ được khả năng nhánh cao độ chưa học đủ.
  - Pitch-fusion [8] báo nhánh cao độ có ích trên ViSEC, nhưng chia theo câu và dùng model nền khác (mục 1.6). Hai kết quả không so trực tiếp được.

## 3a.6 Ngôn ngữ pretrain: tiếng Việt hay tiếng Anh?
- **Cách làm:** fine-tune hai model cùng kiến trúc wav2vec2-base (95M), cùng công thức (tối đa 6 epoch, chọn epoch theo validation): `nguyenvulebinh/wav2vec2-base-vi` [17] (13.000 giờ tiếng Việt) và `facebook/wav2vec2-base` [15] (960 giờ LibriSpeech, tiếng Anh). Hai checkpoint khác nhau cả về ngôn ngữ, lượng dữ liệu (khoảng 13,5 lần), miền dữ liệu và quy trình pretrain.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| wav2vec2-base tiếng Anh | 0,568 ± 0,055 | −0,026 [−0,046; −0,009] | 0/5 |
| wav2vec2-base tiếng Việt | 0,599 ± 0,038 | +0,018 [−0,022; +0,036] | 3/5 |

- **Kết luận:**
  - Bản pretrain tiếng Việt hơn bản tiếng Anh **+0,044 [+0,008; +0,062], thắng 5/5 fold**.
  - Vì hai checkpoint khác nhau nhiều mặt, kết quả này nói được rằng "encoder pretrain 13.000 giờ tiếng Việt tốt hơn encoder pretrain 960 giờ tiếng Anh". Nó chưa tách được tác dụng của riêng ngôn ngữ.
  - **Ở 1 seed, wav2vec2-vi ngang ExHuBERT:** +0,018 [−0,022; +0,036] UA gộp, chỉ +0,004 theo trung bình fold, và −0,006 khi bỏ speaker 0. Khi chạy 3 seed với cách gộp frame đã sửa (4.5), wav2vec2-vi hơn ExHuBERT ở 2 seed và gần như hoà ở seed còn lại (+0,030 / +0,018 / +0,000). ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu, nhưng được train tối đa 4 epoch, còn wav2vec2 tối đa 6 epoch, nên hai bên không cùng ngân sách train.

## 3a.7 Ghép hai model
- **Vì sao ghép:**
  - ExHuBERT và wav2vec2-vi ngang nhau về UA (0,595 và 0,599) nhưng khác bản chất. ExHuBERT pretrain tiếng Anh và đã học cảm xúc trên 37 bộ dữ liệu; wav2vec2-vi pretrain 13.000 giờ tiếng Việt, chưa học cảm xúc.
  - Vì khác nguồn tri thức, hai model có thể sai ở các câu khác nhau: 11,5% số câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng. Đây là giả thuyết để thử, chưa phải bằng chứng: cặp ExHuBERT + wav2vec2-en còn bất đồng nhiều hơn (38% so với 32% số câu, mục 4.4).
  - Lấy trung bình xác suất là cách đơn giản nhất: không train thêm và không có trọng số phải chỉnh. Nhóm không có tập validation riêng cho bước ghép, nên chỉnh trọng số dễ vô tình chỉnh theo tập test.
- **Cách làm:** lấy trung bình xác suất của ExHuBERT và wav2vec2-vi, không chỉnh trọng số ([21_ensemble.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/21_ensemble.py) → [ensemble_exhubert_w2v2vi_preds.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/ensemble_exhubert_w2v2vi_preds.csv)).
- **Kết quả:** **UA 0,622 ± 0,050**, cao nhất trong các hệ thống 1 seed của Phần 3a (mục 4.5 có số 3 seed). Cần so với cả hai model thành phần:

| So sánh (1 seed) | Chênh lệch UA gộp [KTC 95%] | Fold thắng | Theo fold (0 / 1 / 2 / 3 / 4) |
|---|---|---|---|
| Bản ghép − ExHuBERT | +0,032 [+0,012; +0,043] | 5/5 | +0,033 / +0,009 / +0,002 / +0,042 / +0,047 |
| **Bản ghép − wav2vec2-vi** (model đơn tốt hơn theo UA gộp) | **+0,014 [−0,001; +0,041]** | **4/5** | −0,014 / +0,043 / +0,024 / +0,021 / +0,037 |

  - Mốc so sánh đúng là model đơn tốt hơn. So với wav2vec2-vi thì bản ghép chỉ hơn +0,014, thua ở fold 0 (speaker 0), và KTC chứa 0. **Ở 1 seed, chưa đủ để kết luận bản ghép tốt hơn model đơn tốt nhất.**
  - Nguồn: [diagnose_pairs_vi_en.txt](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/diagnose_pairs_vi_en.txt), [report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục A1.
- **Đối chứng: ghép với wav2vec2 tiếng Anh.** Cùng cách lấy trung bình, ExHuBERT + wav2vec2-en hơn ExHuBERT (model tốt hơn trong cặp này) +0,007 [−0,008; +0,021], thắng 3/5 fold ([diagnose_exhubert_w2v2en.txt](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/diagnose_exhubert_w2v2en.txt)).
  - Ở 1 seed, cặp với wav2vec2-vi có vẻ tăng nhiều hơn cặp với wav2vec2-en.
  - Nhưng khi chạy 3 seed với cách gộp frame đã sửa (mục 4.5), hai cặp tăng tương đương nhau (+0,014 và +0,012 so với model tốt hơn). Vì vậy chênh lệch giữa hai cặp ở 1 seed có thể chỉ là nhiễu.
- **Còn thiếu ở bản 1 seed:**
  - Chưa có đối chứng ghép hai lần chạy (hai seed) của **cùng** một model. Thiếu nó thì không phân biệt được "hai model bổ sung cho nhau" với "trung bình hai lần chạy giảm nhiễu".
  - Mục 4.5 bổ sung đối chứng này. Kết quả: ghép hai lần chạy của cùng wav2vec2-vi đã tăng gần ngang ghép khác encoder; so hai bản ghép cùng cỡ thì chưa phân biệt được (+0,004, khoảng tin cậy chứa 0).
- **Lưu ý:** quyết định ghép hai model này được đưa ra sau khi đã thấy kết quả từng model, nên đây là phân tích hậu kiểm, không phải giả thuyết đặt trước. Phép đối chứng với wav2vec2-en cũng được tính sau.

## 3a.8 Tóm tắt ablation

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Dùng tầng nào của emotion2vec? | Có dấu hiệu trung bình nhiều tầng tốt hơn tầng cuối; tầng được chọn trên test | +2,8 UA (trung bình fold) |
| Zero-shot có dùng được cho tiếng Việt? | Không; cần ít nhất train lại phần phân loại | 0,387 → 0,545 → 0,595 |
| Chia theo câu có làm điểm cao hơn? | Có: +0,117 UA gộp; +0,062 khi bỏ speaker 0 | 3a.3 |
| Model zero-shot có nghe giọng đọc thành "kích động"? | Có, nhất là đoạn ngắn 3 giây; chênh lệch giữa các ngôn ngữ chỉ có ở đoạn ngắn, chưa chứng minh được do thanh điệu | E1 (3a.4) |
| Thêm nhánh cao độ (F0 thô, 4 epoch) có giúp? | Không thấy cải thiện (KTC chứa 0). Chưa tách cao độ do thanh điệu, chưa loại trừ khả năng nhánh này chưa học đủ, nên không kết luận được về vai trò của cao độ | 3a.5 |
| Pretrain 13.000 giờ tiếng Việt có giúp? | Có, +0,044 UA gộp so với 960 giờ tiếng Anh; chưa tách được riêng tác dụng của ngôn ngữ | 3a.6 |
| Ghép model có giúp? | Ở 1 seed: +0,032 so với ExHuBERT nhưng chỉ +0,014 (KTC chứa 0) so với wav2vec2-vi. Hơn model đơn ở mọi seed, nhưng không hơn rõ bản ghép 2 seed của riêng wav2vec2-vi (+0,004, khoảng tin cậy chứa 0): chưa tách được phần do khác encoder | 3a.7, 4.5 |

Code các ablation: scripts 12–20 trong [code/scripts/](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts). Bảng tổng: [finetune_comparison.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/finetune_comparison.csv).

---

# Phần 3b. Web app (thuộc Phần 3)

## 3b.1 Chức năng
Người dùng tải file lên, ghi âm, hoặc nói trực tiếp vào micro. App vẽ hai panel chung trục thời gian:
- **Panel 1:** đường cao độ giọng thật (F0), tô màu theo cảm xúc của từng đoạn. App **không thêm dao động giả**: giọng giận vốn có cao độ dao động mạnh nên đường tự nhấp nhô.
- **Panel 2:** mỗi cảm xúc một đường xác suất. Người dùng chọn hiển thị nhiều cảm xúc cùng lúc.

Code: [code/app.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/app.py) (Gradio + Plotly). Chạy: `cd code && python app.py`, rồi mở http://127.0.0.1:7860.
- Micro (ghi âm, tab thời gian thực) chỉ dùng được khi mở app qua `localhost` hoặc HTTPS. Mở bằng http qua IP mạng LAN thì trình duyệt chặn micro (cách xử lý trong README).

## 3b.2 Các chế độ model

| Chế độ | Model | Cửa sổ / bước | Cảm xúc tổng của cả đoạn |
|-------|--------------------|----|--------|
| **4 cảm xúc, v1 (mặc định)** | emotion2vec+base (tầng cuối) + LogisticRegression (C = 0,1, cân bằng lớp), train trên mọi người nói trừ speaker 2 và 15 (hai người dùng làm câu mẫu). Cùng cấu hình khi đánh giá 5 fold: UA 0,502 ([layerwise_probe.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/layerwise_probe.csv), dòng `block 8`) | 2 giây / 0,25 giây | Phân loại **embedding trung bình** của các cửa sổ được chấm |
| Angry / không angry, v1 | Cùng encoder, cùng cách train, 2 lớp | 2 giây / 0,25 giây | Như trên |
| 4 cảm xúc, v2 | ExHuBERT fine-tune (script 17 với `FINAL=1 EPOCHS=3`). Giữ nguyên 24 tầng gốc; train 24 tầng mở rộng, projector và đầu phân loại 4 lớp. Train trên 4.920 câu của mọi người nói trừ speaker 2 và 15 ([folds_visec.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/folds_visec.csv)). 3 epoch, không có validation nên giữ epoch cuối (model đánh giá 5 fold: 4 epoch, chọn epoch theo validation, UA 0,595) | 3 giây / 1 giây | **Trung bình xác suất** của các cửa sổ được chấm |
| 4 cảm xúc, v2 hiệu chỉnh độ tin cậy (thêm 30/11) | Model v2, xác suất = softmax(logit / T), T = 2,23 (mục 4.6). Cùng cảm xúc được đoán như v2, chỉ bớt tự tin | 3 giây / 1 giây | Như v2 |
| 4 cảm xúc, ghép v1 + v2 (thêm 30/11) | Mỗi cửa sổ 3 giây được chấm bằng cả classifier 4 lớp của v1 và model v2 (chưa hiệu chỉnh), lấy trung bình hai vector xác suất. Cần tải cả hai model | 3 giây / 1 giây | Trung bình của cảm xúc tổng theo cách của v1 và của v2 |

- Câu ngắn thì mọi chế độ tự giảm bước, tối thiểu 0,25 giây.
- Hai cách tính cảm xúc tổng khác nhau. Với v1, cảm xúc tổng có thể khác trung bình các đường ở panel 2.
- v2 cần file `.pt` (674 MB, không có trong git). Thiếu file thì app chỉ có hai chế độ v1; ba chế độ dùng v2 bị ẩn.

**Vì sao mặc định v1: bằng chứng yếu.**
- Trên ViSEC, v2 có UA cao hơn (0,595 so với 0,502).
- Trên ghi âm thật của nhóm (mục 3b.6) chỉ có 2 câu có nhãn. v2 sai cả 2 câu, và sai rất tự tin.
- v1 đúng câu 76. Câu 75 thì v1 gần như hoà: happy 0,281, neutral 0,267, sad 0,260, angry 0,192 (chấm mọi cửa sổ). Trong 16 cửa sổ, chỉ 1 cửa sổ ra happy.
- Đây là dấu hiệu yếu: 2 câu, một câu gần như hoà. Chưa đủ để nói v1 tốt hơn v2 ngoài ViSEC. Trên 304 câu ViSEC của hai người nói app chưa thấy, v2 hơn v1 (UA 0,616 so với 0,540), nhưng sai mà rất chắc chắn nhiều hơn hẳn (9,5% so với 1,3% số câu; mục 3b.6). App mặc định v1 để tránh lỗi tự tin của v2; v2 vẫn chọn được. Hiệu chỉnh nhiệt độ (4.6) là cách giảm lỗi tự tin này mà không phải bỏ v2.
- **Hai chế độ thêm ngày 30/11, chưa làm mặc định.** Trên 304 câu đó, bản ghép v1 + v2 đạt UA 0,660, cao hơn cả v1 và v2 (3b.6). Nhóm chưa đổi mặc định vì chưa đo trên ghi âm thật, và lựa chọn cách ghép được đưa ra sau khi thấy chính 304 câu này. Bước tiếp theo là thu một tập ghi âm thật có nhãn rồi so cả năm chế độ trên đó.

## 3b.3 Pipeline
1. Âm thanh được chuyển về 16 kHz, một kênh. File dài hơn 120 giây chỉ được phân tích 120 giây đầu.
2. Cắt cửa sổ trượt. **Mỗi cửa sổ được encode riêng.** Nếu cửa sổ cuối chưa chạm cuối file thì thêm một cửa sổ khớp với cuối file.
3. Bỏ các cửa sổ không có tiếng nói (xem dưới).
4. Model cho xác suất từng cửa sổ.
   - Đường xác suất được **làm mượt 3 điểm** (`smooth3`): mỗi điểm là trung bình của chính nó và hai cửa sổ kề bên, bỏ qua cửa sổ không được chấm.
   - Đầu và cuối file giữ giá trị của cửa sổ được chấm gần nhất.
5. Cao độ tính bằng `librosa.pyin` (65–600 Hz). Chỉ giữ frame có tiếng, bỏ điểm lệch quá 0,4 quãng tám so với trung vị cục bộ, bỏ các đoạn ngắn hơn 5 frame.
6. Vẽ bằng Plotly.

**Lọc im lặng và tiếng ồn** (`has_speech` trong app.py). Một cửa sổ được chấm khi đạt cả hai điều kiện:
- Ít nhất 40% khung 25 ms có RMS trên ngưỡng tương đối của file: 10% mức của các khung to (phân vị 95), nhưng không thấp hơn −50 dBFS.
- **Ngưỡng tuyệt đối:** phân vị 95 của RMS các khung trong cửa sổ đạt từ −42 dBFS trở lên.

Hai trường hợp biên:
- Không cửa sổ nào đạt cả hai điều kiện (thường là một câu ngắn có khoảng lặng): app chấm các cửa sổ đạt ngưỡng tuyệt đối. Dòng thông tin ghi rõ điều này.
- Không cửa sổ nào đạt ngưỡng tuyệt đối: app **không trả nhãn** mà báo "Không phát hiện tiếng nói".

Đây chỉ là lọc theo năng lượng. Tiếng ồn to hơn −42 dBFS (quạt, nhạc nền) vẫn được chấm như tiếng nói.

**Tab thời gian thực:**
- Micro gửi âm thanh mỗi 0,5 giây. Cứ mỗi 1 giây âm thanh mới, app chấm cửa sổ gần nhất (2 giây với v1, 3 giây với v2). Giữ tối đa 120 giây.
- Lúc đầu cửa sổ chưa đầy: lần chấm ở giây thứ 1 dùng 1 giây âm thanh, ở giây thứ 2 dùng 2 giây (v2). Không đệm.
- Cùng bộ lọc tiếng nói như trên. Ngưỡng tương đối tính trên phần đã nghe. Nhờ ngưỡng tuyệt đối, những giây đầu chỉ có tiếng ồn nhỏ không được chấm.
- Không làm mượt.
- Phần cuối chưa đủ 1 giây khi dừng ghi thì không được chấm.
- **Độ trễ chưa đo.** Ước lượng: mỗi điểm được đặt ở giữa cửa sổ, nên hiện ra muộn ít nhất nửa cửa sổ (1 giây với v1, 1,5 giây với v2), cộng thời gian chạy model. v2 chạy trên CPU chậm hơn v1; chưa đo cụ thể.

## 3b.4 Bài học thiết kế
- **Thử cách nhanh hơn và bỏ:** chạy emotion2vec một lần trên cả file rồi lấy trung bình frame theo cửa sổ. Cách này nhanh hơn, nhưng mỗi frame thấy ngữ cảnh của cả file và bước chuẩn hoá tính trên cả file, khác lúc train.
  - PLAN.md có ghi một lần thử trên câu ghép của speaker 2: P(angry) ở đoạn giận thấp hơn hẳn khi encode cả file.
  - Lần thử đó không còn script hay file kết quả, nên báo cáo không dẫn số. Muốn dùng làm bằng chứng thì phải đo lại.
- **Cửa sổ 3 giây của v2** bằng độ dài đoạn cắt ngẫu nhiên lúc train (script 17). Đây là lý do chọn 3 giây.
  - E1 không phải lý do. E1 đo ExHuBERT **zero-shot**, không phải model đã fine-tune. Trong E1, ngay cả đoạn 3 giây cũng bị xem là kích động nhiều hơn hẳn nguyên câu khoảng 10 giây (FLEURS tiếng Việt: 24,1% so với 2,8%; [exhubert_neutral_reference.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/exhubert_neutral_reference.csv)).
  - App **không ép** cửa sổ 3 giây ở mọi chỗ. File ngắn hơn 3 giây được chấm nguyên đoạn (mục 3b.6). Tab thời gian thực chấm 1 giây, rồi 2 giây ở đầu (mục 3b.3).
- **Cửa sổ 2 giây của v1** gần độ dài thường gặp của câu ViSEC (khoảng 2 giây, [code/EXHUBERT.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/EXHUBERT.md) mục 5e). Chưa so với độ dài cửa sổ khác.

## 3b.5 Ca thành công và ca thất bại
Hai câu mẫu trong [code/examples/](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/examples), ghép neutral → angry → neutral. Hai người nói này không có trong dữ liệu train của app.

| File | v1 (emotion2vec) | v2 (ExHuBERT) |
|---|---|---|
| `ghep_neutral_angry_neutral_spk2.wav` | Bắt được đoạn giận | Bắt được đoạn giận |
| `ghep_neutral_angry_neutral_spk15_that_bai.wav` | **Bỏ sót đoạn giận** | Bắt được đoạn giận |

- Với speaker 15, probe emotion2vec của đánh giá 5 fold chỉ nhận đúng 3/18 câu angry ([cv_predictions.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/cv_predictions.csv)).
- Số này là của **baseline script 04** (C = 1, không cân bằng lớp). Classifier của app (C = 0,1, cân bằng lớp, không train trên hai người này) cũng chỉ nhận đúng **2/18** câu angry của speaker 15, so với 23/28 câu angry của speaker 2, khi chấm nguyên câu ([report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md) mục 2). Vậy ca thất bại khớp với điểm yếu của v1 trên người nói này, không phải do cách cắt cửa sổ.

## 3b.6 Giới hạn
- Câu mẫu thành công được **chọn**, không đại diện cho mọi người nói.
- **Ranh giới cảm xúc bị trễ và mờ (ước lượng, chưa đo).**
  - Mỗi điểm phụ thuộc một cửa sổ 2–3 giây. Làm mượt 3 điểm nới thêm một bước mỗi bên.
  - Vùng âm thanh ảnh hưởng tới một điểm: khoảng 2,5 giây với v1 (2 + 2 × 0,25) và 5 giây với v2 (3 + 2 × 1).
  - Nên ranh giới có thể lệch hoặc mờ cỡ nửa vùng đó: khoảng ±1,25 giây với v1, ±2,5 giây với v2. Chưa đo trên câu ghép có mốc ranh giới đã biết.
- UA trên ViSEC chỉ 0,502 (v1) và 0,595 (v2), nên đường xác suất còn nhiễu, nhất là giữa happy và neutral.
- Đoạn ghi âm ngắn hơn cửa sổ được chấm nguyên trạng, **không đệm số 0**, vì phần đệm làm thay đổi biểu diễn (mục 4.3). Đo bằng v2 trên các câu ngắn hơn 3 giây của speaker 2 và 15 (304 câu, model app chưa thấy hai người này), với ba cách dựng input:

| Cách dựng input | UA | Nguồn |
|---|---|---|
| A: chuẩn hoá, không đệm (app hiện tại) | 0,616 | [short_ua_A_vs_B.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/short_ua_A_vs_B.csv) |
| B: chuẩn hoá rồi đệm lên 3 giây (giống lúc train) | 0,585 | [short_ua_A_vs_B.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/short_ua_A_vs_B.csv) |
| C: đệm sóng âm thô lên 3 giây rồi chuẩn hoá (app trước 03/11) | 0,602 | [app_padding_spk2_15.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/app_padding_spk2_15.csv) |

  - B − A = −0,032, KTC 95% [−0,075; +0,010] (bootstrap theo câu; chỉ có 2 người nói nên khoảng này còn lạc quan). Chưa kết luận được cách nào tốt hơn; không đệm ít nhất là không tệ hơn.
  - Script: [measure_short_ua.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/measure_short_ua.py) (A, B), [23_app_padding.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/23_app_padding.py) (C).
  - **v1 trên cùng 304 câu** (chấm nguyên câu như v2 ở dòng A; [51_report_calibration_v1.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/51_report_calibration_v1.py) → [report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md) mục 2):

| Chế độ, 304 câu | UA | ECE | Sai với độ tin cậy > 0,8 |
|---|---|---|---|
| v1 (emotion2vec) | 0,540 | 0,063 | 1,3% |
| v2 (ExHuBERT), dòng A | 0,616 | 0,122 | 9,5% |
| v2 hiệu chỉnh, T = 2,23 | 0,616 | 0,085 | 0,0% |
| **Ghép v1 + v2** (như app) | **0,660** | 0,083 | 0,7% |
| Ghép v1 + v2 hiệu chỉnh (dự định ban đầu) | 0,628 | 0,144 | 0,0% |

  - v2 − v1 = +0,077 UA, KTC 95% [+0,007; +0,150] (bootstrap theo câu, chỉ 2 người nói nên còn lạc quan). v2 hơn ở happy và neutral, ngang ở angry và sad.
  - Nhưng v2 sai mà rất chắc chắn ở 9,5% số câu, v1 chỉ 1,3%. Đây là cùng kiểu lỗi đã thấy trên ghi âm thật (dưới).
  - 77/304 câu dài hơn 2 giây; trong app, v1 chấm các câu này bằng cửa sổ 2 giây, ở đây chấm nguyên câu.
  - **Bản ghép v1 + v2** hơn v1 +0,120 UA [+0,056; +0,188] và hơn v2 +0,043 [+0,012; +0,078] (cùng bootstrap; [report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md) mục 2b). Dự định ban đầu là ghép v1 với v2 đã hiệu chỉnh, để v2 tự tin quá mức không lấn át. Nhưng v2 đã hiệu chỉnh quá phẳng, nên trung bình thành thiếu tự tin (ECE 0,144) và UA thấp hơn. Vì vậy app dùng bản ghép thường. Lựa chọn này được đưa ra sau khi thấy 304 câu này, nên số 0,660 là lạc quan.
- **Cửa sổ không có tiếng nói không được chấm** (cách lọc ở mục 3b.3). Lý do: mỗi cửa sổ được chuẩn hoá riêng, nên nếu chấm thì tiếng ồn bị khuếch đại và bị phân loại như tiếng nói.
  - Trước 29/11, điều này chỉ đúng một phần. Khi không cửa sổ nào đủ tiếng nói, app chấm hết mọi cửa sổ, nên file toàn im lặng hay toàn tiếng ồn vẫn ra một cảm xúc. App cũng chưa có ngưỡng tuyệt đối. Đã sửa (Phụ lục B).
- **Giọng thu thật (ngoài ViSEC).** Nhóm thử ba đoạn ghi âm bằng micro:

| Đoạn ghi âm | Nhãn | v2 (ExHuBERT) | v1 (emotion2vec, 4 lớp) |
|---|---|---|---|
| 73 (1,8 giây) | chưa gán | sad 0,927 | angry 0,56 |
| 75 (5,9 giây) | happy | **angry 0,667** (sai) | happy 0,281 (đúng, gần như hoà với neutral 0,267 và sad 0,260) |
| 76 (10,3 giây) | sad | **happy 0,823** (sai) | sad 0,395 (đúng) |

Nguồn: [24_app_recordings.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/24_app_recordings.py) → [app_recordings.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/app_recordings.csv), dòng `skip_silence = False` (chấm mọi cửa sổ). File ghi âm là ghi âm cá nhân nên không đưa lên repo.

  - **Nhãn:** được nhập tay khi chạy script 24 (đối số `nhãn=đường_dẫn`). Repo không ghi ai gán nhãn, và gán theo ý định của người nói hay do người nghe gán. Không có người gán thứ hai. Nên coi đây là nhãn chưa kiểm.
  - **CSV có lỗi đã biết.** Cột `window_preds` ghi nhầm cửa sổ không được chấm thành `a` (angry). Script 24 đã sửa (ghi `-`), nhưng CSV chưa tạo lại, vì phải nạp model. Chuỗi trong cột này là sau khi làm mượt 3 điểm. CSV cũng được tạo trước khi app có ngưỡng tuyệt đối.
  - **v2 sai và rất tự tin,** nhưng số cửa sổ không phải số quan sát độc lập. Cả 9 cửa sổ của đoạn 75 ra angry, cả 9 cửa sổ của đoạn 76 ra happy. Cửa sổ 3 giây chồng lên nhau: đoạn 75 dài 5,9 giây nên chỉ chứa khoảng 2 cửa sổ không chồng nhau, đoạn 76 (10,3 giây) khoảng 3.
  - **Bỏ cửa sổ im lặng có đổi kết quả của đoạn 75.** Chỉ 12/16 cửa sổ v1 được chấm. P(angry) của v1 4 lớp tăng từ 0,192 lên 0,255 (happy vẫn cao nhất, 0,279). v1 angry / không angry tăng từ 0,399 lên 0,491 (vẫn là "không angry"). Đoạn 73 và 76 không đổi, vì mọi cửa sổ đều được chấm. v2 không đổi ở cả ba đoạn.
  - **Giải thích khả dĩ (chưa kiểm):** v2 giữ nguyên 24 tầng gốc của ExHuBERT, nhưng train 24 tầng mở rộng (bằng số tầng gốc), projector và đầu phân loại trên 4.920 câu ViSEC. Phần được train vẫn rất lớn, đủ để học cả những dấu hiệu riêng của ViSEC (cách thu, cách mix, lối diễn trong phim). v1 giữ nguyên toàn bộ emotion2vec và chỉ học một bộ phân loại tuyến tính, nên ít chỗ để khớp theo miền ViSEC hơn.
  - Các quan sát hợp với giải thích này, nhưng không chứng minh được nó:
    - Model 5 fold của v2 tự tin quá mức ngay trên ViSEC (ECE 0,178, mục 4.1).
    - Model 5 fold của v2 đoán 19,2% câu happy thành angry, chỉ sau nhầm sang neutral (30,5%) ([exhubert_finetune_preds.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/exhubert_finetune_preds.csv)). Đoạn 75 (happy) cũng bị v2 đoán angry.
    - Không dùng E1 làm bằng chứng ở đây, vì E1 đo ExHuBERT zero-shot, không phải model đã fine-tune.
  - **Giới hạn:** chỉ 3 đoạn ghi âm, 2 đoạn có nhãn, và nhãn chưa kiểm. Cần một bộ vài chục câu thu thật, nhãn do người khác gán độc lập, để đo UA ngoài miền.
- Vì vậy UA trong báo cáo là UA **trên ViSEC** (giọng diễn trong phim). Model tốt nhất trên ViSEC chưa chắc là model tốt nhất ngoài đời.
- App phân tích một người nói. Phân tích hội thoại nhiều người là hướng phát triển (Phần 5).


---

# Phần 4. Phân tích sâu ExHuBERT và cải tiến (20%)

Giải pháp được chọn để phân tích sâu là **ExHuBERT fine-tune** (mục 2.2). Các mục 4.1–4.4 dùng kết quả 1 seed của Phần 3a. Mục 4.5 chạy lại các cải tiến với 3 seed. Số của mục 4.1–4.5 được tính lại bằng [34_report_recheck.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/34_report_recheck.py) → [report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md); số của mục 4.6 lấy từ [51_report_calibration_v1.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/51_report_calibration_v1.py) → [report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md).

## 4.1 Model sai ở đâu
**Ma trận nhầm lẫn** (Hình 5; hàng là nhãn thật, %, gộp 5 fold; hình vẽ bằng [make_figures.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/report/build/make_figures.py) từ [exhubert_finetune_preds.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/exhubert_finetune_preds.csv) và [ensemble_exhubert_w2v2vi_preds.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/ensemble_exhubert_w2v2vi_preds.csv)):

![Hình 5. Ma trận nhầm lẫn của ExHuBERT fine-tune (trái) và bản ghép ExHuBERT + wav2vec2-vi (phải).](build/figures/cm.png)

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

- Câu ≤ 1,5 giây có UA thấp nhất, nhưng gần một nửa số câu này là của speaker 0. Bỏ speaker 0 thì nhóm ≤ 1,5 giây chỉ kém nhóm 1,5–3 giây −0,015 [−0,060; +0,029]: không còn khác biệt rõ.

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
- ExHuBERT **tự tin quá mức**: độ tin cậy trung bình 0,75 nhưng accuracy chỉ 0,58 (ECE 0,178). 15% số câu bị đoán sai với độ tin cậy trên 0,8.
- wav2vec2-vi đỡ hơn (ECE 0,139). Bản ghép có ECE 0,089, nhưng một phần là hệ quả cơ học: lấy trung bình hai phân phối xác suất thì độ tin cậy giảm. Ghép ExHuBERT với wav2vec2-en cũng giảm ECE còn 0,121. Sau khi hiệu chỉnh nhiệt độ cho từng model (4.6), bản ghép không còn ECE thấp nhất.

## 4.2 Vì sao: các nguyên nhân và mức bằng chứng
Mỗi nguyên nhân được ghi rõ: **đã kiểm**, **bị dữ liệu làm yếu**, hoặc **chưa kiểm được**.

1. **Dữ liệu lệch về người nói (quan sát được, chưa tách được nguyên nhân).**
   - Speaker 0 chiếm 42% dữ liệu và 58% số câu angry. Fold 0 (chỉ speaker 0) thấp nhất: UA 0,516 so với 0,615.
   - Nhưng speaker 0 thấp vì happy và neutral (recall 0,33 và 0,42), còn angry vẫn đạt 0,70 (4.1). Ở fold 0, model chỉ train trên 2.590 câu và 496 câu angry, vì speaker 0 nằm hết ở tập test. Vì vậy câu "model học giận qua một giọng" không được dữ liệu ủng hộ. Điều quan sát được là: model của fold 0 yếu với happy và neutral của speaker 0. Chưa tách được đây là do thiếu giọng speaker 0 lúc train hay do tập train của fold 0 nhỏ hơn hẳn (2.590 so với khoảng 4.300 câu).
2. **Model nghe tiếng Việt thành "kích động" (bị dữ liệu bác đối với model đã fine-tune).**
   - Lệch kích động chỉ rõ ở model **zero-shot**: 81,7% câu bị đoán kích động cao, trong khi thực tế là 51,0%.
   - Sau fine-tune, ExHuBERT đoán 49,6%, gần đúng tỉ lệ thật. Tỉ lệ lỗi nhầm kích động (61%) cũng không cao hơn mức ngẫu nhiên (4.1). Nên E1 không phải nguyên nhân gây lỗi của model đã fine-tune.
3. **Chọn epoch trên tập validation nhỏ (chưa kiểm được).**
   - Validation chỉ có 16–21 người nói. Tương quan giữa UA validation và UA test theo fold là −0,06 (ExHuBERT) và −0,68 (wav2vec2-vi), nhưng đây là tương quan giữa 5 fold. Nó chỉ phản ánh fold nào khó hơn, không trả lời được câu hỏi chọn epoch có giúp hay không.
   - Phép thử đúng là so, trong cùng một fold, epoch được chọn với một số epoch cố định. File kết quả không lưu UA test của từng epoch nên chưa làm được. Mục 4.5 dùng số epoch cố định cho các lần chạy mới.
4. **Câu ngắn bị đệm số 0 (cơ chế có thật, nhưng chưa thấy tác động lên UA).**
   - Khi train và test, câu ngắn hơn 3 giây được đệm số 0 theo hướng dẫn của model card ExHuBERT, rồi lấy trung bình **cả frame đệm** và không truyền attention mask. Mục 4.3 cho thấy cách này làm biểu diễn của câu ngắn khác đi.
   - Nhưng bỏ speaker 0 thì câu ≤ 1,5 giây không còn yếu hơn câu dài hơn (4.1).
   - Phép thử trực tiếp (sau ngày nộp, 3 seed): sửa phần đệm cho ExHuBERT (truyền mask) thay đổi UA của câu ≤ 1,5 giây +0,011 / −0,000 / +0,038, nhưng câu dài hơn 3 giây, vốn không bị đệm, cũng dao động −0,015 / +0,018 / +0,006. Nhiễu do train lại cùng cỡ với tác dụng cần đo, nên chưa thấy tác động của phần đệm lên UA ([report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục B2c; [matched_control.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/matched_control.md) mục 2).

## 4.3 Kiểm chứng điểm yếu về phần đệm (CPU)
Chạy forward với trọng số pretrain thật trên 3 câu ViSEC dài 1,3–1,5 giây, rồi so vector gộp khi đệm lên 3 giây với khi không đệm (cosine; 1,0 là giống hệt):

| Encoder | Code hiện tại (đệm, trung bình mọi frame) | Đệm + mask, trung bình frame thật |
|---|---|---|
| ExHuBERT (layer norm) | 0,49 / 0,87 / 0,97 | **1,000** |
| wav2vec2-base-vi (group norm) | **0,08 / 0,18 / 0,31** | 0,89 / 0,96 / 0,96 |

Nguồn: [22_padding_cosine.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/22_padding_cosine.py) → [padding_cosine.csv](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/padding_cosine.csv) (có thêm cột đệm nhưng không truyền mask).

- Với câu ngắn, phần đệm làm biểu diễn **khác đi**, nhất là với wav2vec2-vi.
- **ExHuBERT:** chỉ cần truyền mask là vector gộp giống hệt bản không đệm.
- **wav2vec2-vi:** mask không đủ, vì group norm tính thống kê trên cả phần đệm. Cách đúng là chạy từng câu riêng, không đệm.
- **Giới hạn của phép thử:**
  - Chỉ đo trên 3 câu, với trọng số pretrain chưa fine-tune. Thứ đo được là biểu diễn *khác đi*, chưa phải biểu diễn *kém đi*.
  - Model card của ExHuBERT yêu cầu đệm đủ 3 giây, nên với đầu phân loại gốc thì bản đệm mới là đầu vào giống lúc train. Model đã fine-tune trên ViSEC cũng được train với cùng kiểu đệm nên có thể đã thích nghi.
  - Tác động lên UA chỉ biết được khi chạy lại (mục 4.5).
- **So sánh giữa các model trong Phần 3a:** mọi model dùng cùng cách đệm, nhưng phần đệm tác động khác nhau theo encoder (cosine 0,08 so với 0,49). Vì vậy so sánh giữa ExHuBERT và wav2vec2 có thể bị ảnh hưởng. Chỉ cặp wav2vec2-vi/wav2vec2-en (cùng group norm) là chịu cùng một kiểu tác động.

## 4.4 Cải tiến trong bản 1 seed

| Cải tiến | Cơ sở | Kết quả (1 seed, chênh lệch UA gộp) |
|---|---|---|
| Nhánh cao độ (theo PCM) | Giả thuyết thanh điệu | Không cải thiện, KTC chứa 0 (3a.5) |
| Thay ExHuBERT bằng wav2vec2-vi (pretrain tiếng Việt) | Khớp ngôn ngữ | Ngang ExHuBERT: +0,018 [−0,022; +0,036] (3a.6) |
| **Ghép ExHuBERT + wav2vec2-vi** | Hai model có thể sai ở các câu khác nhau | UA 0,622. +0,032 [+0,012; +0,043] so với ExHuBERT, nhưng chỉ **+0,014 [−0,001; +0,041]** so với wav2vec2-vi (3a.7) |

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

## 4.5 Cải tiến chạy lại với 3 seed (sau ngày nộp 15/11)
Sau ngày nộp, nhóm chạy các cải tiến đề xuất ở bản đầu với **3 seed** (42, 1, 2), 5 fold theo người nói, số epoch cố định (ExHuBERT 4, wav2vec2 9), giữ epoch cuối. Kế hoạch và quy tắc kết luận được viết trước khi chạy: "A hơn B" chỉ khi chênh lệch dương ở mọi seed trên ba góc nhìn (toàn bộ câu, bỏ speaker 0, bỏ fold 1 là fold đã dùng để thử trước); KTC chỉ dùng để mô tả. Một số quyết định được đưa ra sau khi đã thấy seed 42, nên đây vẫn là kết quả hồi cứu.

**Quy tắc này lỏng.** Nếu không có khác biệt thật, mỗi seed dương với xác suất khoảng 1/2, nên cả 3 seed cùng dương với xác suất khoảng 1/8 cho mỗi góc nhìn. Ba góc nhìn dùng chung phần lớn số câu nên tương quan với nhau, không cộng thành ba lần kiểm độc lập. Vì vậy "qua quy tắc" chỉ là điều kiện cần; các kết luận dưới đây còn xét độ lớn của chênh lệch và đối chứng.

Nguồn: [paper/PROPOSAL.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/paper/PROPOSAL.md) §5.3–5.7, [paper/PILOT_AB.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/paper/PILOT_AB.md), [report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md) mục "Kết quả sau ngày nộp".

**Model đơn và bản ghép** (UA gộp; gộp frame đúng: ExHuBERT truyền mask, wav2vec2 chạy từng câu không đệm):

| Hệ thống | Seed 42 / 1 / 2 | Trung bình ± SD |
|---|---|---|
| ExHuBERT | 0,581 / 0,571 / 0,577 | 0,576 ± 0,005 |
| wav2vec2-vi | 0,611 / 0,588 / 0,577 | 0,592 ± 0,017 |
| wav2vec2-en | 0,551 / 0,543 / 0,537 | 0,544 ± 0,007 |
| Bản ghép ExHuBERT + vi | 0,614 / 0,604 / 0,599 | **0,606 ± 0,008** |

**Các câu hỏi và kết quả** (Hình 6 vẽ từng seed kèm KTC):

| Câu hỏi | Seed 42 / 1 / 2 | Kết luận theo quy tắc |
|---|---|---|
| Bản ghép ExHuBERT + vi − model đơn tốt hơn (wav2vec2-vi) | +0,003 / +0,016 / +0,022 | **Hơn**: dương ở mọi seed và cả ba góc nhìn |
| Bản ghép ExHuBERT + en − model đơn tốt hơn (ExHuBERT) | +0,012 / +0,012 / +0,012 | **Hơn** |
| **Đối chứng:** ghép hai seed của cùng ExHuBERT hoặc cùng wav2vec2-vi − **lần chạy tốt hơn** (6 cặp) | từ −0,013 đến +0,008, trung bình +0,000 | Không tăng so với lần chạy tốt hơn (mốc này bị lệch, xem dưới) |
| **So hai bản ghép cùng cỡ** (5 seed, hậu kiểm): (ExHuBERT + vi) − (2 seed vi) | +0,004 [−0,004; +0,021] | Chưa hơn: khoảng tin cậy chứa 0 |
| Ghép 2 seed wav2vec2-vi − một lần chạy wav2vec2-vi (5 seed) | +0,009 [+0,007; +0,012] | Lấy trung bình hai lần chạy đã tăng rõ |
| **Đối chứng:** ghép hai seed của cùng wav2vec2-en − lần chạy tốt hơn (3 cặp) | +0,015 / +0,006 / +0,014 | **Tăng**, ngang ghép ExHuBERT + en |
| wav2vec2-vi − ExHuBERT (model đơn) | +0,030 / +0,018 / +0,000 (seed 3, 4: +0,031 / +0,021) | Qua quy tắc (dương ở mọi seed), nhưng seed 2 chỉ +0,0002 và KTC chứa 0 ở 3 seed đầu; hai bên train khác số epoch (9 so với 4) |
| Sửa phần đệm, wav2vec2-vi (không đệm − đệm) | +0,018 / +0,005 / −0,011 | Không nhất quán |
| Sửa phần đệm, ExHuBERT (mask − không mask) | +0,004 / +0,012 / +0,018 | Có xu hướng: dương ở cả 3 seed khi tính toàn bộ, nhưng âm ở seed 2 khi bỏ speaker 0 (−0,007), nên chưa qua quy tắc |
| Ghép đặc trưng (nối embedding hai encoder + MLP) − trung bình xác suất | −0,001 / +0,006 / −0,016 | Không hơn |
| Ghép đặc trưng − đầu MLP trên một encoder, train y hệt | +0,007 / +0,014 / +0,014 | Hơn, nhưng mốc này yếu: đầu MLP trên wav2vec2-vi thấp hơn chính model wav2vec2-vi đã fine-tune ở 2/3 seed. Khi train đầu ghép trên tập validation thay vì tập train, ghép đặc trưng vẫn hơn đầu MLP (+0,008 / +0,013 / +0,019) nhưng kém trung bình xác suất rõ (−0,020 / −0,021 / −0,023) |
| Trung bình có trọng số, stacking, router − trung bình xác suất | từ −0,010 đến +0,009 | Không hơn |
| Chuẩn hoá theo người nói − trung bình xác suất | −0,072 / −0,070 / −0,070 | Kém rõ |

![Hình 6. Chênh lệch UA gộp theo seed, KTC 95% theo người nói, trên ba góc nhìn. Từ trên xuống: sửa phần đệm ExHuBERT; sửa phần đệm wav2vec2-vi; bản ghép − model đơn tốt hơn; ghép đặc trưng − đầu MLP một encoder; ghép đặc trưng − trung bình xác suất.](build/figures/seeds.png)

- **Ghép ExHuBERT với wav2vec2-vi hơn model đơn tốt hơn** +0,014 UA gộp (trung bình 3 seed), dương ở mọi seed. **Nhưng chưa tách được phần do hai encoder khác nhau:**
  - So với "lần chạy tốt hơn", ghép hai lần chạy cùng encoder trông như không tăng (+0,000). Mốc này bị lệch: khi hai lần chạy ngang nhau, lần tốt hơn chỉ là lần may mắn hơn (với wav2vec2-vi, cao hơn trung bình khoảng +0,009), nên mức tăng của ghép cùng encoder bị kéo xuống.
  - So thẳng hai bản ghép cùng cỡ (5 seed, hậu kiểm, [ensemble_vs_ensemble.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/ensemble_vs_ensemble.md)): ghép 2 seed wav2vec2-vi đã tăng +0,009 so với một lần chạy; bản ghép khác encoder chỉ hơn bản ghép 2 seed đó +0,004 [−0,004; +0,021] (bỏ speaker 0: +0,010 [−0,001; +0,022]).
  - Vậy phần lớn mức tăng có thể chỉ là tác dụng của việc lấy trung bình hai model; phần do khác encoder nhỏ và chưa phân biệt được với 0.
- **Với cặp ExHuBERT + wav2vec2-en thì chưa tách được:** ghép hai lần chạy của wav2vec2-en đã tăng tương đương (+0,012). wav2vec2-en là model yếu nhất và các lần chạy của nó bất đồng nhiều nhất (26–30% số câu), nên lấy trung bình có lợi hơn.
- **Giới hạn của đối chứng:** nó được tính sau khi đã có kết quả (hậu kiểm), và mốc "lần chạy tốt hơn" được chọn theo UA test, nên kéo mức tăng của ghép cùng encoder xuống và làm ghép khác encoder trông tốt hơn thực tế.
- **Đối chứng chưa ngang hàng, và cách kiểm lại.** Code train chọn người nói validation theo seed, nên hai seed của cùng một model bị bỏ ra những nhóm người nói khác nhau (16–21 người, 4–17% số câu train), tức là train trên hai tập hơi khác nhau. Trong khi đó, bản ghép khác encoder cùng seed dùng chung một tập train. Để so ngang hàng, nhóm ghép thêm ExHuBERT seed s với wav2vec2 seed s' khác ([matched_control.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/matched_control.md)):
  - ExHuBERT + wav2vec2-vi khác seed vẫn tăng +0,014 so với model tốt hơn (bỏ speaker 0: +0,020), trong khi ghép hai seed cùng ExHuBERT +0,002 và cùng wav2vec2-vi −0,002 so với lần chạy tốt hơn. Phép so này vẫn dùng mốc bị lệch ở trên; phép so hai bản ghép cùng cỡ cho kết quả yếu hơn (+0,004, khoảng tin cậy chứa 0).
  - So với một lần chạy trung bình thì ghép hai seed đều có tăng với cả ba encoder; mức tăng lớn nhất ở wav2vec2-en, model dao động mạnh nhất giữa các lần chạy.
  - Với cặp ExHuBERT + wav2vec2-en: tính trên toàn bộ câu thì ngang ghép cùng encoder (+0,010 so với +0,012); bỏ speaker 0 thì hơn rõ (+0,021 so với +0,006). Chưa đủ để kết luận cho cặp này.
- **Mức tăng nhỏ** (khoảng 1,2–1,4 điểm). Độ lệch giữa các seed của model đơn cùng cỡ: wav2vec2-vi dao động 0,577–0,611.
- **Hai lần chạy seed 42 khác nhau:** ở 3a.7 (cách gộp frame cũ, chọn epoch theo validation), bản ghép hơn wav2vec2-vi +0,014; ở đây (gộp frame đã sửa, epoch cố định) chỉ +0,003. Cùng seed mà khác công thức train đã cho số khác, nên một lần chạy không đủ để kết luận (3a.7).
- **Ghép với encoder tiếng Việt hay tiếng Anh tăng tương đương** (+0,014 so với +0,012) so với model đơn tốt hơn, nên kết quả không cho thấy encoder tiếng Việt quan trọng hơn khi ghép.
- **Model đơn:** wav2vec2-vi nhỉnh hơn ExHuBERT ở mọi seed (cùng dấu với 1 seed ở 3a.6), nhưng ở từng seed KTC đều chứa 0 trừ seed 3, và wav2vec2 được train 9 epoch so với 4 của ExHuBERT. Vì vậy chưa tách được khỏi ngân sách train; chỉ nói được là "không kém".
- **Các cách ghép phức tạp hơn không hơn trung bình xác suất.** Sửa phần đệm: ExHuBERT có xu hướng tăng nhưng chưa qua quy tắc; wav2vec2-vi đổi dấu theo seed.

## 4.6 Hiệu chỉnh độ tin cậy (sau 30/11, CPU)
Mục 4.1 cho thấy ExHuBERT **tự tin quá mức**, và đây cũng là lý do app mặc định v1 (3b.2). Cải tiến này không nhằm tăng UA mà nhằm làm độ tin cậy đáng tin hơn.
- **Cách làm:** hiệu chỉnh nhiệt độ (temperature scaling) [24], kỹ thuật có sẵn, nhóm chỉ áp dụng: chia log-xác suất cho một số T rồi softmax lại. T > 1 làm phân phối phẳng hơn. Argmax không đổi nên **UA không đổi**.
- **Chọn T không nhìn tập test:** T của fold k được chọn (NLL nhỏ nhất) trên dự đoán của 4 fold còn lại, tức là trên người nói khác, rồi áp vào fold k. Dùng dự đoán 1 seed đã lưu, không train lại ([51_report_calibration_v1.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/51_report_calibration_v1.py) → [report_calibration_v1.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_calibration_v1.md) mục 1).

| Hệ thống | T (5 fold) | ECE trước → sau | Sai với độ tin cậy > 0,8 (% số câu) trước → sau |
|---|---|---|---|
| ExHuBERT | 1,51–2,46 | 0,178 → **0,090** | 14,6% → **6,1%** |
| wav2vec2-vi | 1,59–1,68 | 0,139 → 0,021 | 10,3% → 2,0% |
| wav2vec2-en | 2,27–2,65 | 0,243 → 0,023 | 19,5% → 1,5% |
| Bản ghép ExHuBERT + vi | 1,23–1,52 | 0,089 → 0,033 | 7,0% → 3,0% |

- **Kết quả:** cả bốn model đều tự tin quá mức (T > 1). Hiệu chỉnh giảm ECE ở mọi model và giảm mạnh số câu sai mà rất chắc chắn.
- **ExHuBERT vẫn lệch nhất sau hiệu chỉnh** (0,090). T chọn được dao động rộng giữa các fold (1,51–2,46), nên một T chung chưa khớp cho mọi nhóm người nói, nhất là speaker 0.
- **Bản ghép:** trước hiệu chỉnh có ECE thấp nhất, sau hiệu chỉnh thì wav2vec2-vi (0,021) thấp hơn bản ghép (0,033). Vậy ECE thấp của bản ghép ở 4.1 chủ yếu là hệ quả cơ học của việc lấy trung bình, không phải dấu hiệu hai model bổ sung cho nhau.
- **Thử chuyển sang model của app:** áp T = 2,23 (trung bình 5 fold của ExHuBERT) cho model v2 của app trên 304 câu của speaker 2 và 15 (3b.6): ECE 0,122 → 0,085, số câu sai với độ tin cậy > 0,8 từ 9,5% xuống 0%. Model app khác model 5 fold (3 epoch, không validation) và chỉ có 2 người nói, nên đây là kiểm tra sơ bộ. App có chế độ "v2 hiệu chỉnh độ tin cậy" từ 30/11, nhưng **chưa đặt làm mặc định** (3b.2).
- **Giới hạn:** chỉ 1 seed; T một tham số cho mọi lớp; chưa thử trên ghi âm thật.

## 4.7 Tóm tắt các cải tiến
Mọi cải tiến đều là kỹ thuật có sẵn, áp dụng lên ExHuBERT trên ViSEC, đánh giá theo người nói.

| Cải tiến | Nhắm vào | Kết quả | Kết luận |
|-----------|------|-------------------|--------------|
| Nhánh cao độ (PCM [4]) | UA | −0,003 đến +0,005, KTC chứa 0 (1 seed; 3a.5) | Không cải thiện |
| Thay bằng wav2vec2-vi [17] | UA | +0,030 / +0,018 / +0,000 (3 seed; 4.5) | Không kém; chưa tách khỏi số epoch (9 so với 4) |
| Ghép trung bình xác suất ExHuBERT + wav2vec2-vi | UA | 0,606 ± 0,008 UA gộp; +0,014 so với model đơn tốt hơn, dương ở mọi seed; chỉ +0,004 [−0,004; +0,021] so với ghép 2 seed wav2vec2-vi (4.5) | Hơn model đơn, nhưng chưa tách khỏi tác dụng của việc lấy trung bình |
| Sửa phần đệm | UA | ExHuBERT +0,004 / +0,012 / +0,018; wav2vec2-vi đổi dấu (4.5) | Chưa qua quy tắc |
| Ghép đặc trưng, trung bình có trọng số, stacking, router | UA | Không hơn trung bình xác suất (4.5) | Không dùng |
| Hiệu chỉnh nhiệt độ [24] | Độ tin cậy | ECE 0,178 → 0,090; sai với độ tin cậy > 0,8: 14,6% → 6,1% (1 seed; 4.6) | Có tác dụng trên ViSEC; chưa thử trên ghi âm thật |

---

# Phần 5. Thảo luận, giới hạn và hướng phát triển

## 5.1 Thảo luận
- **Đánh giá theo người nói thay đổi bức tranh.** Chia theo người nói là cách đánh giá chuẩn ở các bộ như MSP-Podcast [7] và IEMOCAP (chia theo session) [11]; đóng góp của nhóm chỉ là áp dụng nó cho ViSEC và đo mức chênh. Các số đã công bố trên ViSEC đều chia theo câu hoặc không nói rõ cách chia. Với ExHuBERT, chia theo câu cao hơn +0,117 UA gộp, và vẫn còn +0,062 khi bỏ speaker 0 (3a.3). Vì vậy so sánh với các bài trước chỉ nên dùng kết quả chia theo câu của nhóm (0,694).
- **Một seed là không đủ cho các hiệu ứng cỡ 1–2 điểm.** Ở seed 42, bản ghép hơn wav2vec2-vi chỉ +0,003; ở seed 2 là +0,022. KTC bootstrap theo người nói của một seed không thể hiện độ dao động này (4.5).
- **Model pretrain tiếng Việt không kém model hướng cảm xúc trên ViSEC:** ngang nhau ở 1 seed, hơn hoặc hoà ở 3 seed, dù ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu. Ghép hai model này hơn model đơn ít (+0,014) nhưng ổn định qua các seed; tuy nhiên chưa hơn rõ bản ghép 2 seed của riêng wav2vec2-vi (+0,004, khoảng tin cậy chứa 0).
- **App:** model có UA cao hơn trên ViSEC (v2) chưa chắc tốt hơn trên giọng thu thật. Nhóm mới có 2 ghi âm có nhãn nên chưa kết luận được (3b).

## 5.2 Giới hạn
- **Dữ liệu:**
  - ViSEC nhỏ (3,18 giờ).
  - Speaker 0 chiếm 42%, nên UA trung bình fold và UA gộp khác nhau; nhóm báo cả hai và báo thêm số khi bỏ speaker 0.
  - Chưa xác minh speaker 0 là một người hay nhiều người bị gộp.
  - Nhiều người nói chỉ có 1–2 cảm xúc, nên cảm xúc liên quan chặt với danh tính người nói.
- **Thống kê:**
  - Phần 2 đến 4.4 chỉ có 1 seed; chỉ các so sánh ở 4.5 có 3 seed.
  - KTC theo người nói đo độ bất định khi gặp người nói mới, không đo độ dao động khi train lại.
  - Với 5 fold, số fold thắng không đủ để kiểm định (5/5 chỉ cho p = 0,0625).
- **Chọn model:** epoch được chọn trên validation nhỏ (16–21 người nói); chưa kiểm được việc chọn epoch có giúp hay không (4.2).
- **Phần đệm:** biểu diễn của câu ngắn khác đi, nhất là với wav2vec2-vi (4.3); sửa phần đệm chưa cho mức tăng UA nhất quán (4.5).
- **So với các bài đã công bố:** không cùng fold, không cùng seed. Chênh lệch dưới khoảng 2 điểm không đủ để kết luận.
- **E1:** trong FLEURS, ngôn ngữ còn lẫn với người đọc, và chênh lệch chỉ có ở đoạn 3 giây, nên chưa tách được tác dụng của thanh điệu.
- **App:** đánh giá trên ghi âm thật mới có 2 câu có nhãn.

## 5.3 Hướng phát triển
1. **Kiểm chứng trên bộ dữ liệu khác,** với protocol viết trước khi chạy. Nhóm đang làm tiếp hướng này với một bộ dữ liệu tiếng Thái, để kiểm tra kết quả ghép hai encoder có lặp lại không.
2. **Thêm seed và đối chứng:** chạy 5 seed, báo hiệu của "mức tăng khi ghép hai encoder khác nhau − mức tăng khi ghép cùng encoder" kèm KTC.
3. **Encoder tiếng Việt lớn hơn,** như PhoWhisper hoặc wav2vec2-large tiếng Việt. Nhóm mới thử encoder tiếng Việt cỡ base (95M).
4. **Đo các chế độ mới của app trên ghi âm thật:** app đã có chế độ v2 hiệu chỉnh và chế độ ghép v1 + v2 (3b.2), nhưng mới đo trên 304 câu ViSEC.
5. **App:** thu thêm ghi âm thật có nhãn để chọn model mặc định; app nhiều người nói bằng FastDiar ([GitHub](https://github.com/microsoft/fastdiar), Microsoft, 10/2026), tách hội thoại theo người nói rồi nhận cảm xúc cho từng người.

---

# Phụ lục A. Thay đổi so với bản nộp 15/11/2026
Bản này sửa các lỗi nhóm tự rà lại sau ngày nộp. Bản nộp đầu tiên được giữ ở tag `submitted-2026-11-15` của repo.
- **Sửa sai:** mô tả kiến trúc ExHuBERT (1.4, 2.2); mô tả model v2 của app ("fine-tune cả encoder", 3b); một số con số không khớp giữa các mục và giữa báo cáo với slide.
- **Mốc so sánh của bản ghép:** báo cả so với model đơn tốt hơn, không chỉ so với ExHuBERT (3a.7, 4.4).
- **Phần 4:** dùng ma trận nhầm lẫn của chính ExHuBERT; viết lại mục "Vì sao", mỗi nguyên nhân ghi rõ đã kiểm hay chưa; thêm kết quả 3 seed và đối chứng ghép cùng model (4.5).
- **Phần 1:** sửa khoảng trống nghiên cứu về cao độ, phần trong nước, và vài chỗ đọc bài gốc quá tay.
- **App:** sửa lỗi gán cảm xúc cho đoạn im lặng hoặc tiếng ồn.
- Số liệu tính lại: [34_report_recheck.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/scripts/34_report_recheck.py) → [report_recheck.md](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/results/report_recheck.md).
- **Bổ sung sau 30/11:** họ tên đầy đủ và MSHV; hiệu chỉnh độ tin cậy (4.6); đo v1 trên 304 câu và recall angry của classifier app (3b.5, 3b.6); ghi rõ các lựa chọn hồi cứu (0.3); sửa vài kết luận quá mạnh (3a.2, 4.5) và phần trong nước của Phần 1 (1.6).
- **Tự review theo năm mục (30/11):** nêu rõ các cải tiến là kỹ thuật có sẵn và trích [24] (0.4, 4.6); chốt một con số chính cho bản ghép (0.4); thêm cách giải thích rò rỉ theo clip, cảnh (3a.3), giới hạn của bootstrap khi speaker 0 chiếm 42% (0.3) và của quy tắc "dương ở mọi seed" (4.5); thu hẹp kết luận về nhánh cao độ (3a.5, 3a.8); thêm bảng tóm tắt Phần 4 (4.7); sửa nguồn số của Phần 4 và nguồn Hình 5.
- **App (30/11):** thêm hai chế độ "v2 hiệu chỉnh độ tin cậy" và "ghép v1 + v2", đo trên 304 câu ViSEC; mặc định vẫn là v1 (3b.2, 3b.6).

# Phụ lục B. Sửa app sau bản nộp 15/11
Các lỗi dưới đây được sửa ngày 29/11 trong [code/app.py](https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/code/app.py). Nhóm thử bằng một script giả lập: lấy các hàm xử lý tín hiệu từ app.py, thay model bằng hàm giả, nên không tải model. Không chạy lại script 24 và không mở app.

| Trường hợp thử | Trước khi sửa | Sau khi sửa |
|---|---|---|
| File toàn số 0 (3 giây) | Chấm 5/5 cửa sổ, ra một cảm xúc | Báo "Không phát hiện tiếng nói" |
| Chỉ có tiếng ồn −45 dBFS (6 giây) | Chấm mọi cửa sổ (17/17 với v1, 9/9 với v2) | Báo "Không phát hiện tiếng nói" |
| 3 giây im lặng rồi 4 giây tiếng nói giả | Bỏ các cửa sổ im lặng (13/21 với v1) | Như trước |
| File có đúng 1 cửa sổ (ngắn hơn cửa sổ, ví dụ 0,6 giây) | Số mốc thời gian và số dòng xác suất lệch nhau (3 so với 5), bước vẽ báo lỗi | Chạy được |
| File có đúng 2 cửa sổ (2,25 giây với v1, 3,25 giây với v2) | Lỗi ở bước làm mượt 3 điểm | Chạy được |
| Đuôi file 20,9 giây với v2 | Cửa sổ cuối kết thúc ở giây 20,0 | Thêm cửa sổ kết thúc ở giây 20,9 |
| Tab thời gian thực: 2 giây tiếng ồn −45 dBFS rồi nói | Chấm cả 2 giây tiếng ồn | Không chấm 2 giây tiếng ồn |
| Tab thời gian thực: chunk rỗng | Lỗi `ValueError` | Bỏ qua chunk |
| Tab thời gian thực: chunk int16 gần im lặng (giá trị −1 đến 1) | Nhận dạng int16 theo biên độ nên không chia 32768, thành tiếng to hết cỡ | Nhận dạng theo kiểu dữ liệu |
| File `.pt` của v2 thiếu một tensor đã train | Vẫn nạp, tensor đó giữ giá trị gốc mà không báo | Báo lỗi, liệt kê khoá thiếu |

- **Kiểm tra khi nạp v2:** trước đây app chỉ kiểm khoá thừa (`strict=False`). Giờ app đóng băng model đúng như script 17 (`freeze_og_encoder`, `freeze_feature_encoder`). Mọi tham số còn train được, đúng tập mà `save_trainable` đã lưu, phải có trong file. Chỉ được thiếu các tensor đóng băng, lấy từ model gốc.
- Dòng thông tin dưới kết quả giờ ghi cách tính cảm xúc tổng, việc làm mượt, và trường hợp phải nới bộ lọc.
- Script 24 ghi `-` cho cửa sổ không được chấm.

# Tài liệu tham khảo


[1] S. Amiriparian, F. Packań, M. Gerczuk, B. W. Schuller. *ExHuBERT: Enhancing HuBERT Through Block Extension and Fine-Tuning on 37 Emotion Datasets.* Interspeech 2024. arXiv:2406.10275.

[2] D. Wang et al. *EmotionThinker: Prosody-Aware Reinforcement Learning for Explainable Speech Emotion Reasoning.* ICLR 2026. arXiv:2601.15668.

[3] J. Ye et al. *Emo-DNA: Emotion Decoupling and Alignment Learning for Cross-Corpus Speech Emotion Recognition.* ACM MM 2023. doi:10.1145/3581783.3611704.

[4] M. Ryu, J.-H. Hur, S. H. Kim, G. Gweon. *Pitch Contour Model (PCM) with Transformer Cross-Attention for Speech Emotion Recognition.* Interspeech 2025. doi:10.21437/Interspeech.2025-1233.

[5] T. Feng, T. Lertpetchpun, D. Byrd, S. Narayanan. *Developing a Top-tier Framework in Naturalistic Conditions Challenge for Categorized Emotion Prediction.* Interspeech 2025. doi:10.21437/Interspeech.2025-1163.

[6] Z. Ma et al. *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation.* Findings of ACL 2024. arXiv:2312.15185.

[7] A. R. Naini et al. *The Interspeech 2025 Challenge on Speech Emotion Recognition in Naturalistic Conditions.* Interspeech 2025. doi:10.21437/Interspeech.2025-1972.

[8] P. V. Thanh, N. T. T. Huyen, P. N. Quan, N. T. T. Trang. *A Robust Pitch-Fusion Model for Speech Emotion Recognition in Tonal Languages.* ICASSP 2024. doi:10.1109/ICASSP48485.2024.10448373.

[9] B. T. Ta, N. M. Le, H. T. T. Binh, V. H. Do. *EmoDim: An Independent Dimensional Contrastive Learning with Pseudo-Labeling for Speech Emotion Recognition.* Information Sciences, vol. 732, art. 122956, 2026 (số in 4/2026 theo Crossref). doi:10.1016/j.ins.2025.122956.

[10] A. Triantafyllopoulos et al. *Charting 15 Years of Progress in Deep Learning for Speech Emotion Recognition: A Replication Study.* IEEE Trans. Affective Computing, 2026. arXiv:2508.02448.

[11] Z. Ma et al. *EmoBox: Multilingual Multi-corpus Speech Emotion Recognition Toolkit and Benchmark.* Interspeech 2024. arXiv:2406.07162.

[12] S. Dutta, S. Ganapathy. *Leveraging Content and Acoustic Representations for Speech Emotion Recognition.* IEEE Trans. Audio, Speech and Language Processing, vol. 33, pp. 3678–3689, 2025. doi:10.1109/TASLPRO.2025.3603853.

[13] H. Wang et al. *Deep Learning-Based Feature Fusion for Emotion Analysis and Suicide Risk Differentiation in Chinese Psychological Support Hotlines.* arXiv:2501.08696, 2025. (Nguồn trích lại số của [8].)

[14] SCImago Journal Rank, *Information Sciences* (ISSN 0020-0255): SJR 2024 = 1,803, Q1. Tra 29/11/2026 qua trang của IIT Comillas chép lại số liệu SCImago (scimagojr.com chặn truy cập tự động).

[15] A. Baevski, Y. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020. arXiv:2006.11477. (Checkpoint tiếng Anh dùng ở mục 3a.6: `facebook/wav2vec2-base`.)

[16] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, A. Mohamed. *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units.* IEEE/ACM Trans. Audio, Speech, and Language Processing, vol. 29, 2021. arXiv:2106.07447.

[17] B. Nguyen (nguyenvulebinh). *wav2vec2-base-vi:* wav2vec 2.0 base pretrain trên 13.000 giờ tiếng Việt. Model card Hugging Face: https://huggingface.co/nguyenvulebinh/wav2vec2-base-vi (truy cập 11/2026).

[18] H. T. Luong, H. Q. Vu. *A Non-Expert Kaldi Recipe for Vietnamese Speech Recognition System.* WLSI/OIAF4HLT Workshop, COLING 2016. (Bộ VIVOS.)

[19] A. Conneau et al. *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech.* IEEE SLT 2022. arXiv:2205.12446.

[20] P. Boersma, D. Weenink. *Praat: doing phonetics by computer* (phần mềm), https://www.praat.org; Y. Jadoul, B. Thompson, B. de Boer. *Introducing Parselmouth: A Python Interface to Praat.* Journal of Phonetics, vol. 71, 2018.

[21] Y. Xu et al. *SECap: Speech Emotion Captioning with Large Language Model.* AAAI 2024. arXiv:2312.10381.

[22] W. Chen, X. Xing, P. Chen, X. Xu. *Vesper: A Compact and Effective Pretrained Model for Speech Emotion Recognition.* IEEE Trans. Affective Computing, 2024. arXiv:2307.10757.

[23] Bài tổng quan shared task ASR/SER của VLSP 2025, ACL Anthology 2025.vlsp-1.1: https://aclanthology.org/2025.vlsp-1.1 (tên bài và tác giả chưa đối chiếu).

[24] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. arXiv:1706.04599. (Hiệu chỉnh nhiệt độ, dùng ở mục 4.6.)

*Bản đầy đủ của từng bài (template 8 mục): `literature/summaries/03, 09, 12, 13, 14, 15`. Phân tích chéo chi tiết: `literature/analysis_top5.md`. Quy tắc chọn bài và script: `literature/top5_methods.md`, `literature/scripts/08_score_directions.py`.*
