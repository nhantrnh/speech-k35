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

## Tài liệu tham khảo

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
