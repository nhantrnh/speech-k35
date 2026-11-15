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
