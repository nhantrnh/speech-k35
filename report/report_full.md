---
title: "Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC"
subtitle: "Đồ án cuối kỳ môn Xử lý tiếng nói, MS HCMUS · Nhóm: Nhân (trưởng nhóm), Vỹ, Quang"
lang: vi
---

# Phần 0. Mở đầu

## 0.1 Bài toán
Nhận dạng cảm xúc tiếng nói (Speech Emotion Recognition, SER): từ một đoạn âm thanh, đoán người nói đang ở cảm xúc nào. Đồ án làm SER cho **tiếng Việt** với 4 lớp: giận (angry), vui (happy), bình thường (neutral), buồn (sad).

Tiếng Việt có hai đặc điểm làm bài toán khó hơn tiếng Anh:
- **Thanh điệu:** cao độ giọng mang nghĩa từ vựng, nên một phần dao động cao độ không liên quan đến cảm xúc.
- **Ít dữ liệu:** bộ dữ liệu cảm xúc tiếng Việt công khai lớn nhất là ViSEC, khoảng 3 giờ.

## 0.2 Dữ liệu: ViSEC
- **Nguồn:** [ViSEC trên Hugging Face](https://huggingface.co/datasets/Dennis290/ViSEC), CC-BY-4.0.
- **Quy mô:** 5.280 câu, 147 người nói, 3,18 giờ, độ dài trung vị 1,94 giây.
- **Phân bố lớp:** neutral 1.507, angry 1.466, happy 1.228, sad 1.079.
- **Đặc điểm cần lưu ý:**
  - **Speaker 0 chiếm 2.217 câu (42%)**, toàn nữ, giọng Nam. 58% số câu angry đến từ người này.
  - **75/147 người nói chỉ có 1–2 cảm xúc;** 35 người chỉ có đúng một cảm xúc.

## 0.3 Cách đánh giá
- **Chia dữ liệu:** 5 fold **theo người nói** (StratifiedGroupKFold). Người nói ở tập test không xuất hiện khi train. File chia cố định: [folds_visec.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/folds_visec.csv).
- **Chỉ số chính:** UA (unweighted accuracy, trung bình recall của 4 lớp; đoán bừa đạt 0,25).
- **So sánh hai hệ thống:** theo cặp trên cùng fold, đếm số fold thắng. Chênh lệch ghi là chênh lệch **UA gộp** (tính trên mọi câu của 5 fold), kèm khoảng tin cậy (KTC) 95% của chính chênh lệch đó, bằng bootstrap theo người nói (1.000 lần). Cột UA trong các bảng là trung bình ± độ lệch chuẩn theo fold.
- Các bài đã công bố trên ViSEC chia **theo câu**, nên nhóm chạy thêm cách chia này để so sánh (mục 3a.3).

## 0.4 Đóng góp của đồ án
1. Tổng hợp và phân tích 5 + 1 bài báo về SER, chọn theo quy tắc có ghi rõ (Phần 1).
2. Chạy và so sánh hai model pretrain hướng cảm xúc (emotion2vec, ExHuBERT) trên ViSEC theo cách chia người nói (Phần 2).
3. Bảy ablation có so sánh theo cặp và khoảng tin cậy, gồm: cách dùng ExHuBERT, cách chia dữ liệu, thiên lệch kích động trên giọng đọc trung tính, nhánh cao độ, ngôn ngữ pretrain, ghép model (Phần 3a).
4. Web app vẽ đường cảm xúc theo thời gian, có tab thời gian thực (Phần 3b).
5. Phân tích sâu ExHuBERT: lỗi nằm ở đâu, vì sao, và cải tiến. Ghép với wav2vec2 tiếng Việt đạt **UA 0,622**, tốt nhất của nhóm. Thêm một điểm yếu về xử lý phần đệm đã được xác nhận trên CPU (Phần 4).

# Phần 1. Nhận dạng cảm xúc qua giọng nói: thế giới và trong nước đang giải quyết như thế nào (30%)

*Đồ án cuối kỳ môn Xử lý tiếng nói. Đề tài: nhận dạng cảm xúc giọng nói tiếng Việt (SER) trên bộ dữ liệu ViSEC.*

## 1.1 Bài toán và cách tìm tài liệu

**Bài toán.** Nhận một câu nói tiếng Việt và đoán cảm xúc trong 4 lớp: giận, vui, trung tính, buồn. Dữ liệu là ViSEC (ICASSP 2024): 5.280 câu, 147 người nói, 3,18 giờ, lấy từ YouTube. Một người nói chiếm 42% số câu.

**Đặc điểm khiến bài toán khó:**
- (1) ít dữ liệu;
- (2) tiếng Việt có thanh điệu, nên cao độ vừa mang nghĩa từ vừa mang cảm xúc;
- (3) các model có sẵn đều được train trên ngôn ngữ khác;
- (4) chỉ có audio, không có transcript.

**Cách tìm tài liệu.** Không chọn bài theo cảm tính. Nhóm tìm có hệ thống ở 5 nguồn:
- ISCA Archive, OpenAlex, Semantic Scholar, Crossref, arXiv;
- kèm lần theo trích dẫn xuôi và ngược từ 8 bài hạt giống.

| Bước | Kết quả |
|---|---|
| Thu thập (2021–2026) | 2.309 bài |
| Lọc venue Q1/Q2, A/A\* (CORE2023) | 974 bài |
| Sàng tiêu đề: SER lấy audio làm trung tâm, 2024–2026 | **196 bài, gom thành 13 hướng** |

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
| **Interspeech 2025 SER Challenge** (MSP-Podcast) | Giọng tự nhiên, 8 cảm xúc, chia theo người nói, test kín, 93 đội | MEDUSA (Macro-F1 0,4316), SAILER (0,4281). Baseline: 0,329 |
| IEMOCAP 4 lớp | Giọng đóng vai; không có cách chia thống nhất | EmotionThinker (~77,7), SALMONN-13B (~74,9), Whisper-large-v3 đóng băng (~73,5) |
| EmoBox (32 bộ, 14 ngôn ngữ) | Nhiều ngôn ngữ, model đóng băng | Whisper-large-v3 nhất ở 23/32 bộ |

**Công thức chung của các đội dẫn đầu** (theo bài tổng kết challenge):
- model giọng nói lớn ghép với model văn bản (76% đội);
- ensemble (95% đội);
- loss có trọng số hoặc nhãn mềm để xử lý lớp hiếm.

Một nghiên cứu tái lập 15 năm SER (*Charting 15 Years*, IEEE TAFFC 2026) cho thấy tiến bộ đã chững lại từ khi có model tự học biểu diễn, và không có model nào thắng ở mọi bộ dữ liệu.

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

**Trong mỗi hướng**, bài được chọn theo thứ tự ưu tiên:
1. venue đạt chuẩn;
2. tải được toàn văn;
3. có số trên bộ dữ liệu công khai;
4. có code.

| # | Bài | Venue | Hướng | Thắng các bài cùng hướng vì |
|---|---|---|---|---|
| 1 | **ExHuBERT** [1] | Interspeech 2024 (A) | SSL | Model công khai duy nhất fine-tune trên 37 bộ dữ liệu cảm xúc, 15 ngôn ngữ |
| 2 | **EmotionThinker** [2] | ICLR 2026 oral (A\*) | Audio LLM | SECap (AAAI 2024) là bài toán sinh câu mô tả, không có số phân loại |
| 3 | **Emo-DNA** [3] | ACM MM 2023 (A\*) | Chuyển bộ dữ liệu | Có code và checkpoint; các bài cùng hướng không có code |
| 4 | **PCM** [4] | Interspeech 2025 (A) | Cao độ | Bài gốc ViSEC (Pitch-fusion) đăng ở ICASSP, hạng B |
| 5 | **SAILER** [5] | Interspeech 2025 (A) | Âm học + nội dung | Hạng 2/93, chênh đội nhất (MEDUSA) 0,0035 Macro-F1, nhỏ hơn sai số chuẩn ước lượng (~0,009). Có trọng số và có kết quả model đơn |
| 6 | **emotion2vec** [6] (bổ sung) | Findings of ACL 2024 | SSL | Model nền mặc định của SER hiện nay. Findings không có hạng CORE riêng, nên chỉ để làm bài bổ sung |

## 1.4 Tóm tắt và phân tích từng bài

### [1] ExHuBERT: mở rộng HuBERT và fine-tune trên 37 bộ dữ liệu cảm xúc

- **Vấn đề:** mỗi bộ dữ liệu cảm xúc đều nhỏ và khác nhau. Chưa ai thử học một model chung trên rất nhiều bộ mà không cần kỹ thuật thích nghi miền.
- **Khoảng trống:** các bài trước chỉ fine-tune model pretrain trên một bộ (ví dụ MSP-Podcast), hoặc phải dùng thích nghi miền/adapter khi trộn nhiều bộ.
- **Phương pháp:**
  - Fine-tune HuBERT-Large trên EmoSet++: 37 bộ, 15 ngôn ngữ, 119,5 giờ. Nhãn gộp về 6 ô arousal × valence.
  - Sau đó nhân đôi mỗi tầng: tầng gốc đóng băng, tầng bản sao khởi tạo bằng 0 rồi fine-tune trên bộ đích.
- **Dữ liệu, metric, benchmark:** EmoSet++ để fine-tune; đánh giá trên 6 bộ ngoài EmoSet++ (AESI, ASVP-ESD, JL-Corpus, MLEnd, SyntAct, VIVAE). Metric UAR. So với W2V2 Emotion, W2V2 XLS-R, HuBERT Large (LS960 và EmoSet++). Bài không nói 6 bộ ngoài có chia theo người nói hay không.
- **Kết quả:** trên 6 bộ chưa thấy, UAR trung bình 74,2, so với 71,1 (không mở rộng) và 63,3 (HuBERT gốc).
- **Ưu điểm:** model đa ngữ liệu lớn nhất công khai; ablation tách rõ đóng góp của dữ liệu và của kiến trúc.
- **Nhược điểm:**
  - Phần lớn mức tăng đến từ dữ liệu (+7,8), không từ kiến trúc (+3,1). Bỏ bộ giọng tổng hợp SyntAct thì mức tăng của kiến trúc chỉ còn +2,1.
  - Baseline HuBERT là bản đã fine-tune cho nhận dạng lời nói; Whisper có thể chưa được tune đúng.
  - Chạy 1 seed; 6 bộ "chưa thấy" khá đặc biệt (giọng tổng hợp, âm thanh không lời, đọc số).
- **Cái gì hiệu quả, vì sao:** fine-tune trung gian trên dữ liệu cảm xúc đóng góp nhiều nhất. Block mở rộng chỉ giúp khi backbone đã học cảm xúc (71,1 → 74,2); áp lên HuBERT gốc thì giảm (63,3 → 61,3). Mở băng các tầng gốc (66,5) hoặc nhân ba số tầng (42,0) đều làm hại.
- **Take-away:** fine-tune trên dữ liệu cảm xúc đáng giá hơn tăng kích thước model (HuBERT XLarge thua Large). Khi chuyển sang bộ nhỏ, giữ backbone đóng băng, chỉ thêm tham số mới khởi tạo bằng 0.
- **Hướng phát triển:** tác giả đề xuất thêm MSP-Podcast và dự đoán arousal/valence/dominance liên tục. Còn mở: ngôn ngữ có thanh điệu (trên tiếng Miến Điện, model sau fine-tune còn kém XLS-R), và so với cách nhẹ hơn như LoRA/adapter ở cùng số tham số.
- **Trên ViSEC (nhóm đã chạy):** zero-shot UA 0,387, đoán 61% số câu là giận. Fine-tune theo đúng công thức của bài: UA 0,595 (chia theo người nói), 0,694 (chia theo câu).

### [2] EmotionThinker: suy luận cảm xúc bằng RL, có tăng cường ngữ điệu

- **Vấn đề:** model LLM giọng nói chỉ gán nhãn, không giải thích được, và nghe ngữ điệu kém.
- **Khoảng trống:** chưa có dữ liệu chú thích âm học chi tiết để dạy suy luận; LLM giọng nói nghe ngữ điệu yếu; thưởng chỉ dựa trên đáp án đúng/sai không kiểm soát được chất lượng lập luận (đúng nhãn nhưng lý lẽ sai).
- **Phương pháp:**
  - Tạo bộ dữ liệu lập luận EmotionCoT-35K bằng GPT-4o.
  - SFT tập trung vào ngữ điệu trên Qwen2.5-Omni-7B.
  - RL (GRPO) với thưởng cho đáp án đúng, cho định dạng, và cho chất lượng lập luận (đưa vào dần dần, có trọng số tin cậy).
- **Dữ liệu, metric, benchmark:** RL trên 30.000 mẫu EmotionCoT-35K; test trên IEMOCAP, MELD, và zero-shot trên RAVDESS, SAVEE (đều tiếng Anh). Metric: unweighted accuracy; chất lượng lập luận do GPT-4o chấm 1–5, thêm 4 người chấm 100 câu. So với 16 LLM giọng nói.
- **Kết quả:** accuracy trung bình 4 bộ là 68,89, hơn 16 model LLM giọng nói (BLSP-Emo 65,41); điểm lập luận 3,98/5.
- **Ưu điểm:** một trong những bài đầu đưa RL kiểu R1 vào SER; chứng minh định lượng rằng LLM giọng nói nghe ngữ điệu kém.
- **Nhược điểm:**
  - IEMOCAP và MELD có trong dữ liệu train, trong khi phần lớn baseline chạy zero-shot. Trên hai bộ zero-shot cho mọi model, model chỉ hơn khoảng 2 điểm.
  - Lập luận được sinh khi GPT-4o đã biết nhãn đúng. GPT-4o vừa tạo dữ liệu vừa chấm điểm.
  - SFT ngữ điệu tăng khả năng nghe ngữ điệu từ khoảng 26% lên 75%, nhưng accuracy chỉ tăng 1,8.
- **Cái gì hiệu quả, vì sao:** RL chỉ với thưởng theo đáp án đã tăng accuracy nhiều hơn SFT trên cùng dữ liệu. SFT ngữ điệu làm model nghe ngữ điệu tốt hơn hẳn nhưng gần như không tăng accuracy.
- **Take-away:** "LLM giọng nói nghe ngữ điệu kém" là điều đo được (khoảng 26–30% đúng cho từng thuộc tính). Thưởng mềm do model chấm phải được đưa vào dần và kiểm tra khớp với đáp án.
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
- **Nhược điểm:** chỉ làm arousal/valence nhị phân trên MFCC, không dùng model pretrain; không nói cách chọn checkpoint khi đích không có nhãn.
- **Cái gì hiệu quả, vì sao:** căn chỉnh hai mức đóng góp chính. Nhãn giả không có ngưỡng tăng dần làm model tệ hơn cả khi không dùng (arousal 63,3 so với 64,8), vì nhãn giả nhiễu kéo sai lớp.
- **Take-away:** khi chuyển ngôn ngữ, phải tách thông tin bộ dữ liệu ra khỏi thông tin cảm xúc trước khi căn chỉnh. Arousal chuyển giao giữa ngôn ngữ dễ hơn valence nhiều.
- **Hướng phát triển:** tác giả đề xuất thêm modality khác. Còn mở: dùng đặc trưng từ model pretrain thay MFCC, phân loại nhiều lớp, ngôn ngữ có thanh điệu (tiếng Trung chỉ là đích trong 5/30 cặp), và chọn model khi đích không có nhãn.
- **Với tiếng Việt:** lỗi zero-shot của ExHuBERT là lệch arousal ở mức toàn bộ dữ liệu. Cách "trừ độ lệch" nhóm đã thử (arousal 0,579 → 0,614) chính là dạng thô nhất của căn chỉnh mức toàn bộ. Emo-DNA là bản đầy đủ, thêm căn chỉnh theo lớp.

### [4] PCM: ghép đường cao độ vào model pretrain bằng cross-attention

- **Vấn đề:** các tầng cao của wav2vec 2.0 làm mờ thông tin cao độ.
- **Khoảng trống:** cách trước đó (bài gốc ViSEC, ICASSP 2024) nhúng cao độ bằng CNN, chỉ nhìn từng đoạn cục bộ nên có thể làm méo hình dạng chung của đường cao độ, trong khi hình dạng mới là thứ mang cảm xúc.
- **Phương pháp:** trích cao độ bằng Praat, nhúng bằng lớp tuyến tính hoặc CNN, dùng làm query của cross-attention trên đặc trưng wav2vec2 đóng băng.
- **Dữ liệu, metric, benchmark:** MSP-Podcast v1.11 và IEMOCAP (Anh, chia theo người nói), MVD (Hàn). Metric CCC cho valence, arousal, dominance. So với wav2vec2 đóng băng không có nhánh cao độ.
- **Kết quả:** CCC trung bình IEMOCAP 0,610 → 0,646, MSP-Podcast 0,564 → 0,571, tiếng Hàn 0,504 → 0,555. Khi model pretrain khác ngôn ngữ với dữ liệu, nhúng bằng CNN tốt hơn tuyến tính.
- **Ưu điểm:** đơn giản, cắm vào model nào cũng được; có thí nghiệm lệch ngôn ngữ; chia theo người nói; có code.
- **Nhược điểm:** 1 seed; biến thể tốt nhất đổi theo từng bộ; kết luận về CNN dựa trên một cặp so sánh chênh khoảng 0,02 CCC; chỉ thử ngôn ngữ không thanh điệu.
- **Take-away:** model pretrain đóng băng vẫn thiếu cao độ ở tầng cao; chuẩn hoá cao độ nên được thử như một tham số; model khác ngôn ngữ với dữ liệu thì nhúng bằng CNN tốt hơn tuyến tính.
- **Hướng phát triển:** tác giả đề xuất chạy trên nhiều ngôn ngữ hơn. Còn mở: tách phần cao độ do thanh điệu khỏi phần do cảm xúc, và dùng cho phân loại cảm xúc thay vì chỉ hồi quy theo chiều. Nhóm thử hướng này ở mục 3a.5.
- **Với tiếng Việt:** ghép nhánh cao độ vào ExHuBERT. Tiếng Việt có thanh điệu nên đường cao độ thô lẫn cả thanh điệu lẫn cảm xúc; PCM chưa xử lý điều này.

### [5] SAILER: hệ thống đơn giản đạt top đầu Interspeech 2025 SER Challenge

- **Vấn đề:** giọng tự nhiên có nhãn chủ quan và lệch lớp nặng; các đội dẫn đầu thường dùng ensemble lớn, khó tái lập.
- **Khoảng trống:** phần lớn hệ thống dùng nhãn cứng theo đa số phiếu nên bỏ phí khoảng 19% dữ liệu train (câu không có đa số); tăng dữ liệu cho lớp hiếm ít được thử.
- **Phương pháp:**
  - Whisper-large-v3 + RoBERTa-large (văn bản từ ASR) ghép nối.
  - Học phân bố nhãn của người gán bằng loss KL.
  - Trộn audio lớp đông với lớp hiếm; bỏ ngẫu nhiên 20% phiếu gán nhãn.
  - Ensemble 3 model.
- **Dữ liệu, metric, benchmark:** MSP-Podcast v1.12, 8 cảm xúc: train 84.260 câu (2.114 người nói), test kín 3.200 câu (256 người nói, cân bằng 400 câu mỗi lớp), chia theo người nói. Metric xếp hạng Macro-F1. Benchmark là bảng xếp hạng Interspeech 2025 SER Challenge (93 đội).
- **Kết quả:** Macro-F1 test 0,4281, hạng 2/93 đội. Một model đơn đã vượt hơn 95% số bài nộp.
- **Ưu điểm:** **bằng chứng mạnh nhất trong 5 bài**, vì tập test kín do ban tổ chức chấm và chia theo người nói. Đơn giản, có trọng số.
- **Nhược điểm:** bảng thành phần đo trên development, 1 seed; các mẹo nhỏ chỉ tăng 0,002–0,005, nằm trong nhiễu.
- **Take-away:** công thức dẫn đầu 2025 là model giọng nói lớn + model văn bản đọc lời + xử lý lệch lớp + ensemble. Chọn model nền quan trọng hơn kiến trúc phần đầu ra. Có nhiều người gán thì học phân bố nhãn tốt hơn ép về một nhãn.
- **Hướng phát triển:** tác giả đề xuất dùng model pretrain riêng cho cảm xúc (emotion2vec), học thêm giới tính và tuổi. Còn mở: nhánh văn bản giúp bao nhiêu khi ASR kém (ngôn ngữ ít tài nguyên), và báo nhiều seed.
- **Với tiếng Việt:** nhánh văn bản cần ASR tiếng Việt (PhoWhisper → PhoBERT). Trọng số Whisper-large-v3 cảm xúc dùng được làm baseline zero-shot thứ hai.

### [6] emotion2vec (bài bổ sung): pretrain tự học cho biểu diễn cảm xúc

- **Vấn đề:** cần một biểu diễn giọng nói chung cho các tác vụ cảm xúc, chỉ cần thêm một lớp nhẹ, không phải fine-tune model lớn.
- **Khoảng trống:** wav2vec 2.0, HuBERT, WavLM được pretrain trên giọng đọc trung tính; fine-tune thì tốn kém; model riêng cho cảm xúc trước đó (Vesper) chưa chứng minh dùng được cho nhiều tác vụ.
- **Phương pháp:** pretrain tiếp data2vec 2.0 trên 262 giờ giọng cảm xúc tiếng Anh không nhãn, loss mức khung + mức câu, chưng cất thầy–trò.
- **Dữ liệu, metric, benchmark:** IEMOCAP 4 lớp (leave-one-session-out), MELD, RAVDESS, SAVEE và 9 bộ ngôn ngữ khác. Metric WA, UA. So với WavLM, data2vec 2.0, Vesper khi đóng băng + lớp tuyến tính.
- **Kết quả:** đóng băng + lớp tuyến tính đạt IEMOCAP WA 71,79, vượt WavLM-large (70,03).
- **Nhược điểm:**
  - IEMOCAP có trong dữ liệu pretrain.
  - Các số có dấu \* chọn model theo tập test.
  - Các bộ ngôn ngữ khác chia ngẫu nhiên theo câu.
  - Ý tưởng mới (loss mức câu) chỉ thêm khoảng 1,1 UA.
- **Take-away:** pretrain tiếp trên giọng cảm xúc không nhãn là cách rẻ để có biểu diễn tốt cho SER. Lấy trung bình nhiều tầng tốt hơn chỉ dùng tầng cuối (khớp với mục 3a.1).
- **Hướng phát triển:** tác giả đã ra emotion2vec+ với dữ liệu nhãn giả lớn hơn. Còn mở: pretrain tiếp trên giọng tiếng Việt không nhãn, và đánh giá theo người nói trên các bộ không phải tiếng Anh.
- **Với tiếng Việt:** là baseline của nhóm. Linear probe trên ViSEC đạt UA 0,529, thua ExHuBERT fine-tune 0,595 ở cả 5/5 fold.

## 1.5 So sánh chéo

**Bảng so sánh các bài.** Số giữa các bài không so trực tiếp được vì khác dữ liệu, cách chia và thước đo.

| Bài | Phương pháp | Dữ liệu (ngôn ngữ) | Metric | Kết quả chính |
|---|---|---|---|---|
| ExHuBERT [1] | Fine-tune HuBERT trên 37 bộ cảm xúc + nhân đôi tầng | EmoSet++; 6 bộ ngoài để test (15 ngôn ngữ (không có tiếng Việt)) | UAR | 74,2 (6 bộ chưa thấy) |
| EmotionThinker [2] | LLM giọng nói 7B, SFT ngữ điệu + RL (GRPO) | EmotionCoT-35K; IEMOCAP, MELD, RAVDESS, SAVEE (Anh) | Accuracy; điểm lập luận 1–5 | 68,89 accuracy TB 4 bộ |
| Emo-DNA [3] | Tách đặc trưng cảm xúc/bộ dữ liệu + căn chỉnh hai mức | 6 bộ, 30 cặp nguồn → đích (Anh, Đức, Ý, Trung) | WAR, F1 | Arousal 74,3 so với 60,0 không thích nghi |
| PCM [4] | Nhúng đường cao độ, cross-attention với wav2vec2 đóng băng | MSP-Podcast, IEMOCAP, MVD (Anh, Hàn) | CCC | IEMOCAP 0,610 → 0,646 |
| SAILER [5] | Whisper + RoBERTa, học phân bố nhãn, tăng dữ liệu, ensemble 3 model | MSP-Podcast v1.12, test kín (Anh) | Macro-F1 | 0,4281, hạng 2/93 |
| emotion2vec [6] | Pretrain tiếp data2vec 2.0 trên giọng cảm xúc không nhãn | 262 giờ không nhãn; IEMOCAP + 12 bộ khác (Anh + 9 ngôn ngữ) | WA, UA | IEMOCAP WA 71,79 |

| Bài | Ưu điểm | Nhược điểm |
|---|---|---|
| ExHuBERT [1] | Model đa ngữ liệu lớn nhất công khai; ablation rõ | Phần lớn mức tăng do dữ liệu; 1 seed; không rõ cách chia 6 bộ test |
| EmotionThinker [2] | Giải thích được; đo được LLM nghe ngữ điệu kém | IEMOCAP/MELD có trong train; GPT-4o vừa tạo dữ liệu vừa chấm |
| Emo-DNA [3] | 3 lần chạy, có độ lệch; chạy được trên CPU; có code | Chỉ MFCC, nhãn nhị phân; chọn checkpoint chưa rõ |
| PCM [4] | Đơn giản, cắm vào model nào cũng được; chia theo người nói | 1 seed; mức chênh nhỏ; chưa thử ngôn ngữ có thanh điệu |
| SAILER [5] | Test kín, chia theo người nói; tái lập được | Ablation trên development, 1 seed; cần ASR |
| emotion2vec [6] | Đóng băng + tuyến tính đã mạnh; dùng được nhiều tác vụ | IEMOCAP có trong dữ liệu pretrain; nhiều bộ chia theo câu |

**Độ mạnh bằng chứng:**

| Bài | Chia theo người nói | Test kín | Nhiều seed | Baseline cân bằng | Độ mạnh bằng chứng |
|---|---|---|---|---|---|
| SAILER | ✅ | ✅ | ❌ | ✅ | 1 |
| Emo-DNA | ✅ | ❌ | ✅ | ✅ | 2 |
| PCM | ✅ | ❌ | ❌ | 🟡 | 3 |
| ExHuBERT | 🟡 | ❌ | ❌ | ❌ | 4 |
| EmotionThinker | ❌ | ❌ | ❌ | ❌ | 5 |

**Nhận xét chung:**
1. **Bài có số cao nhất (EmotionThinker) lại có bằng chứng yếu nhất.** Số giữa các bài không so trực tiếp được vì khác dữ liệu, cách chia và thước đo.
2. **Dữ liệu và model nền quyết định phần lớn kết quả; mẹo phương pháp chỉ thêm 1–3 điểm.** Ví dụ: EmoSet++ +7,8 so với kiến trúc +3,1 (ExHuBERT); RL theo nhãn +10 so với SFT ngữ điệu +1,8 (EmotionThinker); khởi tạo +10 so với loss mới +1,1 (emotion2vec).
3. **Gần như không bài nào chạy nhiều seed,** nên các mức tăng dưới 2–3 điểm chưa chắc vượt nhiễu.
4. **Hai mâu thuẫn chưa ai giải:**
   - Whisper kém nhất trong ExHuBERT nhưng mạnh nhất trong SAILER và EmoBox.
   - Cao độ giúp nhiều theo PCM, nhưng gần như không giúp accuracy theo EmotionThinker.
5. **Không bài nào đánh giá trên tiếng Việt.** Ngôn ngữ thanh điệu chỉ xuất hiện gián tiếp (Quan Thoại, Miến Điện).

## 1.6 Trong nước

Bài trong nước đạt chuẩn venue là EmoDim (Information Sciences 2025, Q1), nhưng không có bản mở toàn văn (tra ngày 29/10/2026). Vì vậy nhóm phân tích EmoDim ở mức thông tin công khai, và liệt kê các công trình tiếng Việt khác trong bảng dưới.

### [9] EmoDim (trong nước): học tương phản độc lập theo từng chiều cảm xúc, có nhãn giả

*Chỉ dựa trên tiêu đề, thông tin công khai và repo code; nhóm không đọc được toàn văn.*

- **Vấn đề:** nhận dạng cảm xúc qua giọng nói, có đánh giá trên ViSEC (tiếng Việt).
- **Phương pháp:** học tương phản (contrastive) riêng cho từng chiều cảm xúc (arousal, valence), kết hợp nhãn giả (theo tiêu đề bài).
- **Kết quả:** 77,40 UA trên ViSEC, cao nhất trong các số công bố trên bộ này.
- **Ưu điểm:** nhóm Việt Nam (ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi), venue Q1; có repo code công khai.
- **Nhược điểm:** không công bố cách chia ViSEC; repo thiếu script train và file chia dữ liệu, nên không tái lập hay so trực tiếp được.
- **Take-away cho nhóm:** tách arousal và valence là hướng hợp lý cho tiếng Việt, khớp với phát hiện của nhóm rằng lỗi chủ yếu là nhầm mức kích động (mục 4.1). Nhưng con số 77,40 chưa thể so với kết quả chia theo người nói của nhóm.
- **Hướng phát triển:** đánh giá lại theo người nói, công bố file chia và script train.

**Các công trình tiếng Việt khác:**

| Bài | Venue | Kết quả trên ViSEC | Ghi chú |
|---|---|---|---|
| EmoDim (ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi) | Information Sciences 2025 (Q1) | 77,40 UA | Không có bản mở toàn văn; code thiếu script train và file chia dữ liệu |
| Pitch-fusion (bài gốc ViSEC) | ICASSP 2024 (B) | 72,72 (wav2vec2-base-vi: 61,74) | Chia 80/10/10 theo câu |
| ViP-VL | arXiv 2026 | 74,45 | Model tự học biểu diễn cho tiếng Việt |
| VLSP 2025 SER | Workshop | 2 lớp | Shared task trong nước |

**Các kết quả trên đều chia ViSEC theo câu hoặc không nói rõ cách chia**; khi chia theo câu, cùng người nói có ở cả train và test. Nhóm chạy ExHuBERT fine-tune theo cả hai cách chia: **chia theo câu đạt 0,694, chia theo người nói chỉ 0,595**. Vậy các số công bố trước đây có thể cao hơn khả năng với người nói mới khoảng 10 điểm (6,2 điểm nếu bỏ speaker 0, mục 3a.3).

## 1.7 Khoảng trống và hướng của nhóm

1. **Chưa thấy đánh giá ViSEC theo người nói** trong các bài nhóm đã đọc. Nhóm báo cáo kết quả chia theo người nói, kèm khoảng tin cậy bootstrap theo người nói.
2. **Model đa ngôn ngữ đánh giá quá cao mức kích động của giọng tiếng Việt.** Hiện tượng này chưa được mô tả trong các bài đã đọc.
3. **Các tuyên bố về cao độ (PCM, EmotionThinker) và thích nghi miền (Emo-DNA) chưa được kiểm chứng trên ngôn ngữ có thanh điệu.** Đây là nội dung ablation và cải tiến ở các phần sau.

## Tài liệu tham khảo

[1] S. Amiriparian, F. Packań, M. Gerczuk, B. W. Schuller. *ExHuBERT: Enhancing HuBERT Through Block Extension and Fine-Tuning on 37 Emotion Datasets.* Interspeech 2024. arXiv:2406.10275.
[2] D. Wang et al. *EmotionThinker: Prosody-Aware Reinforcement Learning for Explainable Speech Emotion Reasoning.* ICLR 2026. arXiv:2601.15668.
[3] J. Ye et al. *Emo-DNA: Emotion Decoupling and Alignment Learning for Cross-Corpus Speech Emotion Recognition.* ACM MM 2023. doi:10.1145/3581783.3611704.
[4] M. Ryu, J.-H. Hur, S. H. Kim, G. Gweon. *Pitch Contour Model (PCM) with Transformer Cross-Attention for Speech Emotion Recognition.* Interspeech 2025. doi:10.21437/Interspeech.2025-1233.
[5] T. Feng, T. Lertpetchpun, D. Byrd, S. Narayanan. *Developing a Top-tier Framework in Naturalistic Conditions Challenge for Categorized Emotion Prediction.* Interspeech 2025. doi:10.21437/Interspeech.2025-1163.
[6] Z. Ma et al. *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation.* Findings of ACL 2024. arXiv:2312.15185.
[7] A. R. Naini et al. *The Interspeech 2025 Challenge on Speech Emotion Recognition in Naturalistic Conditions.* Interspeech 2025. doi:10.21437/Interspeech.2025-1972.
[8] P. V. Thanh, N. T. T. Huyen, P. N. Quan, N. T. T. Trang. *A Robust Pitch-Fusion Model for Speech Emotion Recognition in Tonal Languages.* ICASSP 2024. doi:10.1109/ICASSP48485.2024.10448373.
[9] B. T. Ta, N. M. Le, B. H. T. Thanh, V. H. Do. *EmoDim: An Independent Dimensional Contrastive Learning with Pseudo-Labeling for Speech Emotion Recognition.* Information Sciences, vol. 732, 2025. doi:10.1016/j.ins.2025.122956.
[10] A. Triantafyllopoulos et al. *Charting 15 Years of Progress in Deep Learning for Speech Emotion Recognition: A Replication Study.* IEEE Trans. Affective Computing, 2026. arXiv:2508.02448.
[11] Z. Ma et al. *EmoBox: Multilingual Multi-corpus Speech Emotion Recognition Toolkit and Benchmark.* Interspeech 2024. arXiv:2406.07162.

*Bản đầy đủ của từng bài (template 8 mục): `literature/summaries/03, 09, 12, 13, 14, 15`. Phân tích chéo chi tiết: `literature/analysis_top5.md`. Quy tắc chọn bài và script: `literature/top5_methods.md`, `literature/scripts/08_score_directions.py`.*

# Phần 2. Chạy demo trên ViSEC (20%)

Nhóm dùng code và checkpoint công khai của hai model pretrain hướng cảm xúc, chạy trên ViSEC theo cùng cách chia người nói.

## 2.1 emotion2vec+base, embedding + LogisticRegression
- **Model:** emotion2vec+base (Ma et al., ACL Findings 2024), tải qua FunASR/ModelScope.
- **Cách chạy:** trích embedding 768 chiều, train LogisticRegression cân bằng lớp. Scripts 02, 04, 05, 07 trong [code/scripts/](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts).

| Đặc trưng (5 fold theo người nói) | WA | UA | F1 macro |
|---|---|---|---|
| Đoán luôn lớp đông nhất | 28,5 | 25,0 | — |
| Tầng cuối (tầng 8) | 49,52 ± 4,31 | 50,17 ± 5,39 | 49,13 ± 5,49 |
| Tầng tốt nhất (tầng 7) | 51,31 ± 4,91 | 51,79 ± 5,28 | 50,94 ± 5,94 |
| **Trung bình 8 tầng** | **52,33 ± 3,74** | **52,94 ± 4,23** | **52,16 ± 4,72** |

Nguồn: [layerwise_probe.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/layerwise_probe.csv); mọi dòng cùng cấu hình LogisticRegression (C = 0,1, cân bằng lớp). Baseline ban đầu với C = 1, không cân bằng lớp, đạt UA 48,90 ± 4,99 ([cv_predictions.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/cv_predictions.csv)). Lỗi nhiều nhất: happy bị đoán thành neutral.

## 2.2 ExHuBERT
- **Model:** ExHuBERT (Amiriparian et al., Interspeech 2024), checkpoint `amiriparian/ExHuBERT` trên Hugging Face, ghim phiên bản. Đây là HuBERT-large được mở rộng lên 48 tầng và fine-tune trên 37 bộ dữ liệu cảm xúc, đầu ra 6 ô (3 mức kích động × 2 nhóm cảm xúc).
- **Sửa để chạy được:** code gốc không tương thích với transformers mới (lỗi lớp attention, import `deepspeed`). Bản sửa nằm ở [exhubert_common.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/exhubert_common.py).
- **Bốn cách dùng, tăng dần mức thích nghi với tiếng Việt:**

| Cách dùng ExHuBERT (5 fold theo người nói) | UA 4 lớp | UA kích động (2 lớp) |
|---|---|---|
| Zero-shot (ánh xạ 6 ô → 4 lớp) | 0,387 | 0,579 |
| Hiệu chỉnh đầu ra, không dùng nhãn | 0,424 | 0,614 |
| Embedding + LogisticRegression (trung bình 25 tầng) | 0,545 | 0,713 |
| **Fine-tune 24 tầng mở rộng** | **0,595 ± 0,058** | **0,739** |

- Fine-tune thắng emotion2vec (trung bình 8 tầng) ở **cả 5/5 fold**, trung bình +6,6 điểm UA.
- Chi tiết và cách chạy trên Kaggle: [code/EXHUBERT.md](https://github.com/nhantrnh/speech-k35/blob/main/code/EXHUBERT.md) §3–5d.

---

# Phần 3a. Ablation (Phần 3 chiếm 30%, gồm 3a và 3b)

Mỗi ablation trả lời một câu hỏi. Trừ khi ghi khác, mọi kết quả là 5 fold chia theo người nói, 1 seed.

## 3a.1 Tầng nào của emotion2vec tốt nhất?
- Tầng 1 (UA 51,6) và tầng 7 (51,8) tốt hơn tầng cuối (50,2). Trung bình 8 tầng tốt nhất (52,9), hơn tầng cuối 2,8 điểm. Cùng cấu hình classifier (2.1).
- **Kết luận:** thông tin cảm xúc nằm rải rác ở nhiều tầng. Chỉ dùng tầng cuối như mặc định là chưa tối ưu.

## 3a.2 Nên dùng ExHuBERT thế nào?
Bảng ở mục 2.2.
- **Zero-shot đoán 61% câu là giận.** Model đánh giá quá cao mức kích động của giọng tiếng Việt. Thứ tự xếp hạng vẫn đúng: xác suất ô "kích động cao, tiêu cực" trung bình 0,86 với câu angry, khoảng 0,5 với các lớp khác.
- **Hiệu chỉnh không cần nhãn** (trừ độ lệch trung bình) tăng UA từ 0,387 lên 0,424. Trừ độ lệch theo từng người nói lại làm kết quả xấu đi (0,382), vì người nói ở ViSEC có tỷ lệ cảm xúc rất lệch.
- **Dò theo tầng:** tầng giữa (cặp 9–14) tốt nhất, các tầng cuối giảm dần. Tầng cuối có lẽ đã bị fine-tune quá sát vào 6 ô của dữ liệu nước ngoài.
- **Fine-tune** cho kết quả tốt nhất. Phải chạy fp32: chạy fp16 thì loss thành NaN ngay epoch 1.

## 3a.3 Chia theo người nói hay theo câu?
Cùng công thức fine-tune ExHuBERT, chỉ đổi cách chia ([exhubert_finetune_utt_preds.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/exhubert_finetune_utt_preds.csv)):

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

## 3a.4 E1: ExHuBERT có nghe giọng đọc trung tính thành "kích động" không?
- **Cách làm:** chạy ExHuBERT zero-shot trên giọng **đọc trung tính**:
  - VIVOS test: 760 câu, 19 người đọc tiếng Việt;
  - FLEURS: **cùng 149 câu** đọc bằng tiếng Việt, tiếng Anh và tiếng Quan Thoại.
- **Kết quả** ([exhubert_neutral_reference.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/exhubert_neutral_reference.csv)):
  1. **Độ dài câu ảnh hưởng mạnh nhất.** Cùng câu FLEURS, nghe nguyên câu (~10 giây) chỉ 2–4% bị xem là kích động; cắt còn 3 giây thì lên 13–27%.
  2. **Ngôn ngữ có thanh điệu bị đẩy lên.** Cùng câu, cùng độ dài, tiếng Việt cao hơn tiếng Anh +0,10 [+0,04; +0,15]; tiếng Quan Thoại cao hơn +0,13. Tiếng Việt và Quan Thoại không khác nhau.
  3. **Người nói và bộ dữ liệu ảnh hưởng lớn.** VIVOS 57% so với FLEURS-vi 24%. Trong VIVOS, từng người đọc dao động 15–97%.
- **Kết luận:** thanh điệu có góp phần nhưng không phải nguồn lớn nhất. Mỗi ngôn ngữ trong FLEURS do người đọc khác nhau thu âm, nên kết quả khớp với giả thuyết thanh điệu nhưng chưa chứng minh được.

## 3a.5 Nhánh cao độ (theo PCM, Interspeech 2025)
- **Cách làm:** thêm đường cao độ (Praat, 10 ms) vào ExHuBERT qua cross-attention, ghép với vector gộp trước lớp phân loại. Thử 3 biến thể: tuyến tính hoặc CNN, chuẩn hoá theo câu hoặc theo người nói.

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| ExHuBERT fine-tune (mốc) | 0,595 ± 0,058 | — | — |
| + cao độ tuyến tính, chuẩn hoá theo câu (như PCM) | 0,595 ± 0,063 | −0,003 [−0,013; +0,010] | 3/5 |
| + cao độ CNN, chuẩn hoá theo câu | 0,595 ± 0,042 | −0,002 [−0,016; +0,013] | 2/5 |
| + cao độ CNN, chuẩn hoá theo người nói | 0,603 ± 0,050 | +0,005 [−0,005; +0,023] | 4/5 |

- **Kết luận:** nhánh cao độ **không cải thiện có ý nghĩa thống kê**. Chỉ bản chuẩn hoá theo người nói nhích lên, và khoảng tin cậy vẫn chứa 0.
- Kết quả này khớp với E1 (thanh điệu là nguồn lệch nhỏ) và với EmotionThinker (nghe được cao độ chưa chắc làm tăng accuracy).

## 3a.6 Ngôn ngữ pretrain: tiếng Việt hay tiếng Anh?
- **Cách làm:** fine-tune hai model cùng kiến trúc wav2vec2-base (95M), chỉ khác dữ liệu pretrain: `nguyenvulebinh/wav2vec2-base-vi` (13.000 giờ tiếng Việt) và `facebook/wav2vec2-base` (LibriSpeech, tiếng Anh).

| Hệ thống | UA | Chênh lệch UA gộp so với ExHuBERT [KTC 95%] | Fold thắng |
|---|---|---|---|
| wav2vec2-base tiếng Anh | 0,568 ± 0,055 | −0,026 [−0,046; −0,009] | 0/5 |
| wav2vec2-base tiếng Việt | 0,599 ± 0,038 | +0,018 [−0,022; +0,036] | 3/5 |

- **Kết luận:** bản tiếng Việt hơn bản tiếng Anh **+0,044 [+0,008; +0,062], thắng 5/5 fold**. Bản tiếng Việt ngang ExHuBERT, dù ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc trên 37 bộ dữ liệu.

## 3a.7 Ghép hai model
- **Vì sao ghép:**
  - ExHuBERT và wav2vec2-vi ngang nhau về UA (0,595 và 0,599) nhưng khác bản chất. ExHuBERT pretrain tiếng Anh và đã học cảm xúc trên 37 bộ dữ liệu; wav2vec2-vi pretrain 13.000 giờ tiếng Việt, chưa học cảm xúc.
  - Vì khác nguồn tri thức, hai model sai ở các câu khác nhau: 11,5% số câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng (mục 4.4). Ghép lại thì mỗi model bù chỗ sai của model kia.
  - Lấy trung bình xác suất là cách đơn giản nhất: không train thêm và không có trọng số phải chỉnh. Nhóm không có tập validation riêng cho bước ghép, nên chỉnh trọng số dễ vô tình chỉnh theo tập test.
- **Cách làm:** lấy trung bình xác suất của ExHuBERT và wav2vec2-vi, không chỉnh trọng số ([21_ensemble.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/21_ensemble.py) → [ensemble_exhubert_w2v2vi_preds.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/ensemble_exhubert_w2v2vi_preds.csv)).
- **Kết quả:** **UA 0,622 ± 0,050**, so với ExHuBERT +0,032 [+0,012; +0,043], **thắng 5/5 fold**. Đây là kết quả tốt nhất của nhóm, và là cải tiến duy nhất có ý nghĩa thống kê.
- **Đối chứng: ghép với wav2vec2 tiếng Anh.** Cùng cách lấy trung bình, ExHuBERT + wav2vec2 tiếng Anh chỉ hơn ExHuBERT +0,007 [−0,008; +0,021], thắng 3/5 fold, khoảng tin cậy chứa 0 ([diagnose_exhubert_w2v2en.txt](https://github.com/nhantrnh/speech-k35/blob/main/code/results/diagnose_exhubert_w2v2en.txt)). Vậy trong thiết lập này, ghép thêm một encoder bất kỳ là chưa đủ: encoder tiếng Việt hữu ích hơn encoder tiếng Anh cùng kiến trúc. Đây chưa phải kết luận nhân quả về ngôn ngữ, vì hai checkpoint còn khác nhau ở dữ liệu và quy trình pretrain.
- **Lưu ý:** quyết định ghép hai model này được đưa ra sau khi đã thấy kết quả từng model, nên đây là phân tích bổ sung, không phải giả thuyết đặt trước. Phép đối chứng với wav2vec2 tiếng Anh cũng được tính sau.

## 3a.8 Tóm tắt ablation

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Dùng tầng nào của emotion2vec? | Trung bình nhiều tầng tốt hơn tầng cuối | +2,8 UA |
| Zero-shot có dùng được cho tiếng Việt? | Không; cần ít nhất train lại phần phân loại | 0,387 → 0,545 → 0,595 |
| Chia theo câu có làm điểm cao hơn? | Có, khoảng 10 điểm (6,2 khi bỏ speaker 0) | 3a.3 |
| Thanh điệu có làm model nghe thành "kích động"? | Có góp phần, nhưng độ dài câu và người nói ảnh hưởng mạnh hơn | E1 |
| Thêm nhánh cao độ có giúp? | Không có ý nghĩa thống kê | 3a.5 |
| Pretrain tiếng Việt có giúp? | Có, +0,044 UA gộp so với tiếng Anh | 3a.6 |
| Ghép model có giúp? | Có, +0,032 UA gộp, thắng 5/5 fold | 3a.7 |

Code các ablation: scripts 12–20 trong [code/scripts/](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts). Bảng tổng: [finetune_comparison.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/finetune_comparison.csv).

---

# Phần 3b. Web app (thuộc Phần 3)

## 3b.1 Chức năng
Người dùng tải file lên, ghi âm, hoặc nói trực tiếp vào micro. App vẽ hai panel chung trục thời gian:
- **Panel 1:** đường cao độ giọng thật (F0), tô màu theo cảm xúc của từng đoạn. App **không thêm dao động giả**: giọng giận vốn có cao độ dao động mạnh nên đường tự nhấp nhô.
- **Panel 2:** mỗi cảm xúc một đường xác suất. Người dùng chọn hiển thị nhiều cảm xúc cùng lúc.

Code: [code/app.py](https://github.com/nhantrnh/speech-k35/blob/main/code/app.py) (Gradio + Plotly). Chạy: `cd code && python app.py`, rồi mở http://127.0.0.1:7860.

## 3b.2 Hai chế độ model

| Chế độ | Model | Cửa sổ / bước | Ghi chú |
|---|---|---|---|
| v2 | ExHuBERT fine-tune trên mọi người nói trừ speaker 2 và 15 (hai người dùng làm câu mẫu), 3 epoch, không có validation nên giữ epoch cuối (khác model đánh giá 5 fold: 4 epoch, chọn epoch theo validation) | 3 giây / 1 giây | Câu ngắn thì tự giảm bước, tối thiểu 0,25 giây; tải model khi cần lần đầu |
| **v1 (mặc định)** | emotion2vec+base + LogisticRegression | 2 giây / 0,25 giây | Nhẹ, nhanh; dùng tầng cuối (UA 0,502 trên ViSEC); đúng cả 2 ghi âm thật có nhãn (mục 3b.6) |

v2 đạt UA cao hơn trên ViSEC, nhưng trên ghi âm thật của nhóm thì v2 sai cả 2 câu có nhãn, còn v1 đúng cả 2 (mục 3b.6). Mới có 2 câu nên đây là dấu hiệu, chưa phải kết luận; app tạm mặc định dùng v1.

## 3b.3 Pipeline
1. Âm thanh được chuyển về 16 kHz, một kênh.
2. Cắt cửa sổ trượt. **Mỗi cửa sổ được encode riêng.**
3. Model cho xác suất 4 cảm xúc theo thời gian. Đầu và cuối file giữ nguyên giá trị của cửa sổ gần nhất.
4. Cao độ tính bằng `librosa.pyin` (65–600 Hz). Chỉ giữ frame có tiếng, bỏ điểm lệch quá 0,4 quãng tám so với trung vị cục bộ, bỏ các đoạn ngắn hơn 5 frame.
5. Vẽ bằng Plotly.

**Tab thời gian thực:** micro gửi âm thanh mỗi 0,5 giây; mỗi 1 giây âm thanh mới, app dự đoán trên cửa sổ gần nhất; giữ tối đa 120 giây. Cả hai chế độ cập nhật mỗi 1 giây; v2 chạy trên CPU khoảng 0,5–1 giây mỗi lần nên có thể trễ thêm.

## 3b.4 Bài học thiết kế
- **Thử cách nhanh hơn và bỏ:** chạy emotion2vec một lần trên cả file rồi lấy trung bình frame theo cửa sổ. Cách này nhanh hơn khoảng 10 lần nhưng **sai**, vì mỗi frame thấy ngữ cảnh của cả file và bước chuẩn hoá tính trên cả file, khác lúc train.
  - Trên câu mẫu của speaker 2, P(angry) ở đoạn giận chỉ còn 0,21.
  - Encode từng cửa sổ thì đạt 0,57.
- **Cửa sổ của ExHuBERT phải ≥ 3 giây,** theo kết quả E1: đoạn ngắn bị đẩy về phía kích động.

## 3b.5 Ca thành công và ca thất bại
Hai câu mẫu trong [code/examples/](https://github.com/nhantrnh/speech-k35/blob/main/code/examples), ghép neutral → angry → neutral. Hai người nói này không có trong dữ liệu train của app.

| File | v1 (emotion2vec) | v2 (ExHuBERT) |
|---|---|---|
| `ghep_neutral_angry_neutral_spk2.wav` | Bắt được đoạn giận | Bắt được đoạn giận |
| `ghep_neutral_angry_neutral_spk15_that_bai.wav` | **Bỏ sót đoạn giận** (recall angry của người này chỉ 17%) | Bắt được đoạn giận |

## 3b.6 Giới hạn
- Câu mẫu thành công được **chọn**, không đại diện cho mọi người nói.
- Ranh giới cảm xúc trễ hoặc mờ khoảng ±1 giây, do cửa sổ 2–3 giây.
- Model 4 lớp đạt UA khoảng 0,6, nên đường xác suất còn nhiễu, nhất là giữa happy và neutral.
- Đoạn ghi âm ngắn hơn cửa sổ được chấm nguyên trạng, **không đệm số 0**, vì phần đệm làm thay đổi biểu diễn (mục 4.3). Đo trên các câu ngắn hơn 3 giây của speaker 2 và 15 (304 câu, model app chưa thấy hai người này), với ba cách dựng input:

| Cách dựng input | UA | Nguồn |
|---|---|---|
| A: chuẩn hoá, không đệm (app hiện tại) | 0,616 | [short_ua_A_vs_B.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/short_ua_A_vs_B.csv) |
| B: chuẩn hoá rồi đệm lên 3 giây (giống lúc train) | 0,585 | [short_ua_A_vs_B.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/short_ua_A_vs_B.csv) |
| C: đệm sóng âm thô lên 3 giây rồi chuẩn hoá (app trước 03/11) | 0,602 | [app_padding_spk2_15.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/app_padding_spk2_15.csv) |

  - B − A = −0,032, KTC 95% [−0,075; +0,010] (bootstrap theo câu; chỉ có 2 người nói nên khoảng này còn lạc quan). Chưa kết luận được cách nào tốt hơn; không đệm ít nhất là không tệ hơn.
  - Script: [measure_short_ua.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/measure_short_ua.py) (A, B), [23_app_padding.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/23_app_padding.py) (C).
- Cửa sổ chủ yếu là im lặng hoặc tiếng ồn (dưới 40% khung có tiếng nói) không được chấm. Mỗi cửa sổ được chuẩn hoá riêng, nên nếu chấm thì tiếng ồn bị khuếch đại và bị phân loại như tiếng nói.
- **Giọng thu thật (ngoài ViSEC).** Nhóm thử ba đoạn ghi âm bằng micro:

| Đoạn ghi âm | Nhãn | v2 (ExHuBERT) | v1 (emotion2vec, 4 lớp) |
|---|---|---|---|
| 73 (1,8 giây) | chưa gán | sad 0,93 | angry 0,56 |
| 75 (5,9 giây) | happy | **angry 0,67** (sai) | happy 0,28 (đúng, sát nút) |
| 76 (10,3 giây) | sad | **happy 0,82** (sai) | sad 0,39 (đúng) |

Nguồn: [24_app_recordings.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/24_app_recordings.py) → [app_recordings.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/app_recordings.csv). File ghi âm là ghi âm cá nhân nên không đưa lên repo.

  - ExHuBERT sai và rất tự tin: cả 9 cửa sổ của đoạn 75 đều ra angry, cả 9 cửa sổ của đoạn 76 đều ra happy.
  - Bỏ cửa sổ im lặng không đổi kết quả, vì các đoạn này gần như toàn tiếng nói. Lỗi nằm ở model, không phải ở app.
  - **Giải thích khả dĩ:** v2 fine-tune cả encoder trên khoảng 5.000 clip phim nên học cả những dấu hiệu riêng của ViSEC (cách thu, cách mix, lối diễn). v1 giữ nguyên encoder emotion2vec, vốn học từ nhiều nguồn, và chỉ học thêm một bộ phân loại tuyến tính. Điều này khớp với ba quan sát đã có: v2 tự tin quá mức (ECE 0,178, mục 4.1), ExHuBERT nghe giọng đọc tiếng Việt thu bằng micro thành kích động (E1, mục 3a.4), và nhầm happy thành angry là lỗi phổ biến của nó ngay trên ViSEC.
  - **Giới hạn:** chỉ 3 đoạn ghi âm, nên đây là dấu hiệu, chưa phải kết luận. Cần một bộ vài chục câu thu thật có nhãn để đo UA ngoài miền.
- Vì vậy UA trong báo cáo là UA **trên ViSEC** (giọng diễn trong phim). Model tốt nhất trên ViSEC chưa chắc là model tốt nhất ngoài đời.
- App phân tích một người nói. Phân tích hội thoại nhiều người là hướng phát triển (Phần 5).

---

# Phần 4. Phân tích sâu ExHuBERT và cải tiến (20%)

Nhóm chọn ExHuBERT làm giải pháp phân tích sâu: đây là model pretrain hướng cảm xúc, đã có phân tích zero-shot và E1, và khi dùng đơn lẻ thì ngang wav2vec2-vi (0,595 so với 0,599). Phần này trả lời ba câu hỏi: model sai ở đâu, vì sao, và cải tiến thế nào. Mọi phân tích dùng dự đoán out-of-fold, chia theo người nói.

## 4.1 Model sai ở đâu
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

## 4.2 Vì sao
1. **Dữ liệu lệch về người nói.** Speaker 0 chiếm 42% dữ liệu và 58% số câu angry. Model học "giận" chủ yếu qua một giọng, và fold chứa speaker 0 luôn là fold thấp nhất.
2. **Tiếng Việt bị nghe thành "kích động" hơn** (E1): do câu ngắn, do người nói và bộ dữ liệu, và một phần do thanh điệu.
3. **Chọn epoch theo validation gần như không có tác dụng.** Tương quan giữa UA validation và UA test theo fold là −0,06 với ExHuBERT, −0,68 với wav2vec2-vi. Validation chỉ có 16–21 người nói.
4. **Xử lý phần đệm chưa tối ưu.**
   - Khi train và test, câu ngắn hơn 3 giây được đệm số 0, theo đúng hướng dẫn của model card ExHuBERT.
   - Nhưng code lấy trung bình **cả frame đệm** và không truyền attention mask, dù code gốc của ExHuBERT hỗ trợ mask.
   - Đây là giả thuyết cho việc câu ≤ 1,5 giây yếu nhất. Câu ngắn cũng có thể vốn khó hơn.

## 4.3 Kiểm chứng điểm yếu về phần đệm (CPU)
Chạy forward với trọng số pretrain thật trên 3 câu ViSEC dài 1,3–1,5 giây, rồi so vector gộp khi đệm lên 3 giây với khi không đệm (cosine; 1,0 là giống hệt):

| Encoder | Code hiện tại (đệm, trung bình mọi frame) | Đệm + mask, trung bình frame thật |
|---|---|---|
| ExHuBERT (layer norm) | 0,49 / 0,87 / 0,97 | **1,000** |
| wav2vec2-base-vi (group norm) | **0,08 / 0,18 / 0,31** | 0,89 / 0,96 / 0,96 |

Nguồn: [22_padding_cosine.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/22_padding_cosine.py) → [padding_cosine.csv](https://github.com/nhantrnh/speech-k35/blob/main/code/results/padding_cosine.csv) (có thêm cột đệm nhưng không truyền mask).

- Với câu ngắn, phần đệm làm biểu diễn **thay đổi đáng kể**, nhất là với wav2vec2-vi.
- **ExHuBERT:** chỉ cần truyền mask là sửa hoàn toàn.
- **wav2vec2-vi:** mask không đủ, vì group norm tính thống kê trên cả phần đệm. Cách đúng là chạy từng câu riêng, không đệm.
- **Giới hạn:** đây là trọng số pretrain, chưa fine-tune. Model fine-tune đã train cùng kiểu đệm nên có thể đã thích nghi một phần. Mức tăng UA thực tế cần chạy lại mới biết.
- **Vẫn so sánh công bằng:** mọi model trong Phần 3a dùng cùng cách đệm, nên các so sánh giữa chúng không bị ảnh hưởng.

## 4.4 Cải tiến đã thực hiện

| Cải tiến | Cơ sở | Kết quả |
|---|---|---|
| Nhánh cao độ (PCM) | Giả thuyết thanh điệu | Không có ý nghĩa thống kê (3a.5) |
| Pretrain tiếng Việt thay tiếng Anh | Khớp ngôn ngữ | +0,044 UA gộp, 5/5 fold (3a.6) |
| **Ghép ExHuBERT + wav2vec2-vi** | Hai model đúng ở các câu khác nhau: 11,5% câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng | **UA 0,622, +0,032 UA gộp, 5/5 fold**; ECE giảm một nửa |

- Bản ghép cải thiện đúng các lớp yếu: so với ExHuBERT, recall happy 41,9 → 45,4, neutral 49,2 → 53,4, sad 66,6 → 69,9.
- Nếu biết chọn đúng model cho từng câu thì đạt 71%. Đây là giới hạn trên lý thuyết (phải biết nhãn mới chọn được), không phải hiệu năng đạt được. Nó cho thấy cách ghép còn nhiều chỗ để cải thiện.

## 4.5 Cải tiến đề xuất (đã có code, chưa chạy GPU)
1. **Gộp frame đúng cách** (code: [pooled_models.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/pooled_models.py), biến `POOL` trong scripts 17 và 19):
   - ExHuBERT: truyền mask khi đệm.
   - wav2vec2-vi: chạy từng câu riêng, không đệm.
   - Ba lựa chọn: `masked_mean` (chỉ sửa phần đệm), `attn` (thêm attention pooling), `mean` (cách cũ).
   - 17 test trên CPU ([test_pooling.py](https://github.com/nhantrnh/speech-k35/blob/main/code/scripts/test_pooling.py)) xác nhận một câu cho cùng kết quả dù đệm bao nhiêu.
2. **Ghép ở mức đặc trưng thay vì trung bình xác suất:** concatenation, gated fusion, cross-attention. Encoder được đóng băng để tách riêng tác dụng của fusion.
3. **Chọn epoch:** số epoch cố định cho từng encoder, thay cho chọn theo validation.

Kế hoạch thí nghiệm và điểm dừng: [paper/PROPOSAL.md](https://github.com/nhantrnh/speech-k35/blob/main/paper/PROPOSAL.md).

---

# Phần 5. Thảo luận, giới hạn và hướng phát triển

## 5.1 Giới hạn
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

## 5.2 Hướng phát triển
1. **Chạy các cải tiến ở mục 4.5,** theo kế hoạch có điểm dừng trong [paper/PROPOSAL.md](https://github.com/nhantrnh/speech-k35/blob/main/paper/PROPOSAL.md). Mục tiêu là một bài báo về ghép biểu diễn hướng cảm xúc với biểu diễn pretrain tiếng Việt, đánh giá theo người nói.
2. **Encoder tiếng Việt lớn hơn,** như PhoWhisper hoặc wav2vec2-large tiếng Việt. Các bài tốt nhất trên ViSEC đều dùng encoder cỡ lớn.
3. **Hiệu chỉnh độ tin cậy** (temperature scaling) cho app, để giảm các dự đoán sai mà rất chắc chắn.
4. **App nhiều người nói bằng FastDiar** ([GitHub](https://github.com/microsoft/fastdiar), Microsoft, 10/2026).
   - FastDiar phân tách người nói theo thời gian thực, trễ khoảng 1 giây, chạy được trên CPU.
   - Tách hội thoại theo người nói rồi nhận cảm xúc cho từng người, ví dụ "người A giận ở giây 5–8".
   - Cụm người nói cũng dùng được để chuẩn hoá cao độ theo người nói.
5. **Kiểm thử chéo dữ liệu:** thêm một bộ dữ liệu cảm xúc tiếng Việt khác (xem [literature/datasets.md](https://github.com/nhantrnh/speech-k35/blob/main/literature/datasets.md)) để kiểm tra model có tổng quát ra ngoài ViSEC không.
