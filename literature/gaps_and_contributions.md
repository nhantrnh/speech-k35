# Khoảng trống rút ra từ 11 bài và hướng đóng góp cho đồ án

> **Cập nhật 29/10/2026:** danh sách đọc chính đã chốt lại thành 5 + 1 bài theo hướng phương pháp ([top5_methods.md](top5_methods.md)). Bản nộp nằm ở [report_part1_papers.md](report_part1_papers.md), phân tích chéo ở [analysis_top5.md](analysis_top5.md). Các khoảng trống G1–G7 dưới đây vẫn đúng và được dùng lại ở mục 1.7 của bản nộp.

Nguồn: 11 bản tóm tắt trong `summaries/` (đọc toàn văn từng bài). Mỗi khoảng trống ghi rõ bài nào cho thấy điều đó. Ghi "(tác giả tự nêu)" khi chính bài thừa nhận, còn lại là nhận xét khi đọc.

## 1. Khoảng trống chung (lặp lại ở nhiều bài)

### G1. Không bài nào có tiếng Việt; ngôn ngữ thanh điệu gần như vắng mặt

| Bài | Phạm vi ngôn ngữ |
|---|---|
| EmoBox | 32 dataset, 14 ngôn ngữ, **không có tiếng Việt**; cross-corpus chỉ tiếng Anh |
| SER Evals | 19 dataset, 13 ngôn ngữ; thanh điệu chỉ có tiếng Quan Thoại, và **không có trong phần out-of-domain** |
| ExHuBERT | 37 dataset (danh sách trong supp-mat); thanh điệu chỉ có tiếng Quan Thoại và tiếng Miến Điện; trên tiếng Miến Điện, bản fine-tune cảm xúc còn **kém** XLS-R chưa fine-tune (41,2 so với 55,0–60,0 UAR) |
| Vesper, CARE, EmotionThinker | Chỉ tiếng Anh (CARE: tác giả thừa nhận một phần) |
| SECap, Emotion-LLaMA, AffectGPT | Tiếng Trung / tiếng Anh |

→ **Chưa có đánh giá nào về các model SER hiện đại trên tiếng Việt.**

**Bằng chứng của nhóm (27/10/2026):** ExHuBERT zero-shot trên toàn bộ ViSEC (5.280 câu) đoán **61% số câu là angry**. Xác suất ô "arousal cao + âm" trung bình 0,86 với câu giận, nhưng vẫn khoảng 0,5 với câu neutral, sad và happy. Recall: sad 0,063, neutral 0,251. Arousal UA 0,576 (đoán bừa 0,5). Model **đánh giá quá cao mức kích động của giọng tiếng Việt**. Chi tiết trong `code/EXHUBERT.md`.

**Trong nước:** shared task VLSP 2025 đã dùng ViSEC để train cùng IEMOCAP, EMO-DB, RAVDESS, CREMA-D ([tổng quan](https://aclanthology.org/2025.vlsp-1.1.pdf), [bài hệ thống](https://aclanthology.org/2025.vlsp-1.2.pdf)). Các bài này chưa phân tích độ lệch của model đa ngôn ngữ khi chạy zero-shot trên tiếng Việt (theo những gì đã đọc, chưa tìm kỹ).

### G2. Model hiện đại nắm kém prosody (cao độ, ngữ điệu)

- **Charting 15 Years:** phân tích nội bộ model cho thấy transformer **nắm kém độ biến thiên pitch**.
- **EmotionThinker:** Qwen2.5-Omni-7B chỉ đúng **~26–30%** khi hỏi về pitch, tốc độ, năng lượng, ngữ điệu (Bảng 5); phải SFT riêng mới lên 60–75% (tác giả tự nêu, là động lực của bài).
- **AffectGPT:** dùng riêng audio (60,08) **kém** dùng riêng text (67,44).

→ Với tiếng Việt, pitch vừa mang **thanh điệu** vừa mang **cảm xúc**. Trong 11 bài chưa bài nào kiểm tra sự chồng lấn này.

**Ngoài 11 bài, đã có người làm, không được claim là mới:**
- Chuyển SER giữa tiếng Anh và tiếng Quan Thoại khó vì thanh điệu bị nhầm thành cao độ cảm xúc; giải quyết bằng tách prosody khỏi âm vị ([Springer 2026](https://link.springer.com/chapter/10.1007/978-3-032-23544-2_32)).
- Chuỗi thanh điệu tự nó làm đổi cảm nhận arousal của người nghe tiếng Quan Thoại ([JASA 2025](https://pubs.aip.org/asa/jasa/article/157/1/396/3331850/The-affective-iconicity-of-lexical-tone-Evidence)).
- Hiệu chỉnh phân phối nhãn theo người nói, trên tiếng Anh (Tran et al., Interspeech 2023, [NSF PAR](https://par.nsf.gov/biblio/10474297)).

→ Phần còn trống: **tiếng Việt**, và **đo độ lệch arousal của model đa ngôn ngữ** thay vì chỉ báo accuracy.

### G3. Chỉ dùng tầng cuối, hoặc không nói dùng tầng nào

- **EmoBox:** chỉ dùng tầng cuối (tác giả tự nêu); wav2vec 2.0 large thất bại trên đa số dataset vì vậy.
- **SER Evals:** không nói dùng tầng nào.
- **CARE:** dùng tổng có trọng số học được của 13 tầng (cách của SUPERB).
- **Kết quả của nhóm:** trung bình 8 tầng của emotion2vec **thắng tầng cuối ở 15/15 fold** (+3,2 UA).

### G4. Cách đánh giá chưa chặt

| Vấn đề | Bài |
|---|---|
| Không tách người nói giữa train/test, hoặc không nói rõ | SER Evals, SECap (chia ngẫu nhiên theo câu, chỉ 7 người nói), EmotionThinker (IEMOCAP/MELD vừa train vừa test), CARE (MELD), Vesper (CREMA-D), ExHuBERT, C²SER |
| Chạy 1 lần, không có độ lệch chuẩn hay khoảng tin cậy | ExHuBERT, Vesper, Emotion-LLaMA (tác giả ghi NA), EmotionThinker, Charting (1 seed) |
| Chọn cấu hình trên tập test | Charting 15 Years (tác giả tự nhận kết luận "inconclusive") |
| Số liệu tự mâu thuẫn trong bài | EmoBox (Hình 1 và Bảng 5), SECap, ExHuBERT, CARE, EmotionThinker, Emotion-LLaMA |

**Charting 15 Years khuyến nghị:** tune cả baseline, báo khoảng tin cậy, báo độ công bằng theo từng người nói (Gini), dùng bộ baseline chuẩn gồm SSL transformer, CNN14 và eGeMAPS+LSTM.

### G5. Encoder cùng ngôn ngữ với dữ liệu có thể quan trọng, nhưng chưa ai kiểm chứng có kiểm soát

- **Emotion-LLaMA:** HuBERT pretrain tiếng Trung, trên dữ liệu tiếng Trung, đạt F1 **0,84**; wav2vec2 chỉ **0,49**, Whisper **0,53** (Bảng 6). Tác giả không kiểm tra liệu chênh lệch có do ngôn ngữ không.
- **SER Evals:** Whisper vượt các model SSL chuyên dụng ở cross-lingual.

### G6. Nhãn do model sinh ra, dễ thiên vị khi đánh giá

- **C²SER:** nhãn Emo-Emilia sinh bằng emotion2vec + GLM, rồi dùng emotion2vec để đánh giá.
- **AffectGPT:** nhãn do GPT-3.5 sinh, không có người kiểm tra.
- **EmotionThinker:** GPT-4o biết nhãn đúng khi sinh lời giải thích, rồi lại chính GPT-4o chấm.
- **EmoBox:** tập test cross-corpus được lọc bằng emotion2vec.

### G7. Lớp hiếm và dữ liệu lệch

- **C²SER:** disgust/fear dưới 20% (tác giả tự nêu).
- **Emotion-LLaMA:** disgust zero-shot = 0,00.
- **ViSEC:** một người nói chiếm 42% dữ liệu và 58% số câu angry.

### Hướng không khả thi với nhóm

Các model LLM (SECap, C²SER, EmotionThinker, Emotion-LLaMA, AffectGPT) đều cần GPU lớn: từ 7B tham số, 4×A100, đến A100 80GB. Chỉ dùng để phân tích lý thuyết. **Ngoại lệ:** Emotion2Vec-S (bộ trích đặc trưng của C²SER) đã công bố riêng trên HF [`ASLP-lab/Emotion2Vec-S`](https://huggingface.co/ASLP-lab/Emotion2Vec-S), cùng kích thước với emotion2vec_base, nên chạy được trên CPU.

## 2. Hướng đóng góp đề xuất

### Mạch chính (cập nhật 27/10/2026, sau kết quả zero-shot của ExHuBERT)

Bắt đầu từ một hiện tượng nhóm đã đo được, thay vì từ một benchmark chung chung:

| Bước | Câu hỏi | Cách làm | Trạng thái |
|---|---|---|---|
| **D1. Phát hiện** | Model SER đa ngôn ngữ có đánh giá quá cao arousal trên tiếng Việt không? | ExHuBERT zero-shot (script 12). Lặp lại với emotion2vec+, vốn có sẵn đầu phân loại 9 lớp, để xem đây là hiện tượng chung hay riêng một model | ExHuBERT: **có**. emotion2vec+: chưa chạy |
| **D2. Giải thích** | Do thanh điệu hay do cách thu âm của ViSEC? | (a) So độ lệch với độ dao động F0 từng câu (task Q1). (b) PhoWhisper nhận dạng lời → tỷ lệ thanh có đường cao độ lên xuống (sắc, hỏi, ngã) → kiểm tra liên hệ với độ lệch, cố định cảm xúc và người nói | Chưa làm. ViSEC không có transcript |
| **D3. Sửa nhanh, không cần nhãn** | Trừ độ lệch có kéo kết quả về đúng không? | Script 13: `center_global`, `center_spk`, so với `lr` có nhãn. Đánh giá 5-fold chia theo người nói | Code xong, chờ CSV từ Kaggle |
| **D4. Sửa từ gốc** | Prosody đã tách thanh điệu có giúp không? | C3 bên dưới | Chưa làm |

Câu chuyện paper: *"Multilingual SER models overestimate arousal in Vietnamese: diagnosis and label-free correction"*. C1 (benchmark) trở thành phần nền cho D1. C3 trở thành D4.

Tiêu chí: lấp một khoảng trống ở trên, chạy được trên CPU/Colab với dữ liệu nhóm có, và đủ để viết paper.

### C1 (nền tảng, nên làm). Benchmark có kiểm soát các model SER hiện đại trên tiếng Việt

**Lấp khoảng trống:** G1, G3, G4

- **Model so sánh, đều dùng làm đặc trưng đóng băng:**
  - emotion2vec+base/large
  - Emotion2Vec-S
  - ExHuBERT
  - Vesper (nếu lấy được checkpoint)
  - WavLM
  - Whisper encoder
  - eGeMAPS (đặc trưng thủ công)
- **Protocol theo khuyến nghị của Charting 15 Years:**
  - 5-fold chia theo người nói, nhiều seed, khoảng tin cậy
  - Báo UA/WA/F1
  - Tách riêng kết quả có và không có speaker 0
  - Báo độ công bằng theo người nói, giới tính, vùng miền
- **Phân tích theo tầng:** so sánh tầng cuối, trung bình các tầng, và trọng số học được (như CARE). Đã có kết quả sơ bộ: trung bình thắng tầng cuối 15/15 fold.
- **Đóng góp:** benchmark SER tiếng Việt đầu tiên với protocol chặt, công bố split và code.

### C2 (kiểm chứng giả thuyết G5). Encoder cùng ngôn ngữ có giúp SER tiếng Việt không?

- Cùng kiến trúc wav2vec2-base, so ba bản pretrain:
  - Tiếng Anh: `facebook/wav2vec2-base`
  - Tiếng Việt: [`nguyenvulebinh/wav2vec2-base-vi`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vi)
  - Tiếng Trung (một ngôn ngữ thanh điệu khác)
- Thêm PhoWhisper (`vinai/PhoWhisper-*`) so với Whisper gốc.
- **Đóng góp:** thí nghiệm có kiểm soát mà Emotion-LLaMA và SER Evals chưa làm.

### C3 (tính mới về phương pháp, lấp G2). Ngữ điệu cảm xúc tách khỏi thanh điệu

- **Bằng chứng độc lập cho thấy cần làm:** Charting 15 Years (transformer kém về độ biến thiên pitch), EmotionThinker (LLM kém prosody), AffectGPT (audio là luồng yếu nhất).
- **Phiên bản rẻ:**
  - Đặc trưng prosody chuẩn hóa theo người nói (F0, năng lượng, tốc độ, chất giọng) ghép với embedding SSL.
  - Dò từng tầng (probing) xem tầng nào chứa thanh điệu, tầng nào chứa cảm xúc.
- **Phiên bản đầy đủ:** dùng ASR (PhoWhisper) lấy thanh điệu từng âm tiết, rồi lấy phần dư F0 sau khi trừ đường thanh điệu kỳ vọng.
- **Lưu ý:** chưa tìm thấy bài SER nào làm việc tách này (tìm ngày 25/10/2026), nhưng cần tìm kỹ trên Google Scholar trước khi claim.

### C4 (dùng 2 dataset thầy gợi ý). Chuyển giao xuyên ngôn ngữ sang tiếng Việt

- Train trên IEMOCAP và/hoặc MSP-Podcast, test zero-shot và few-shot trên ViSEC.
- So sánh với train trực tiếp trên ViSEC.
- Kết hợp với C2: encoder nào chuyển giao tốt nhất sang tiếng Việt.
- **Lấp khoảng trống:** G1 (EmoBox chỉ test cross-corpus trong tiếng Anh; SER Evals bỏ ngôn ngữ thanh điệu khỏi phần OOD).

### Gợi ý kết hợp cho đồ án và paper

| Phần | Nội dung |
|---|---|
| Ablation study (30%) | C1: các backbone × cách dùng tầng × có/không prosody |
| Đề xuất cải tiến (20%) | C3 làm phương pháp chính; C2 và C4 làm phân tích bổ trợ |
| Câu chuyện paper | Ưu tiên mạch D1–D4 ở trên. Phương án cũ: *"Benchmarking speech foundation models for Vietnamese SER: language match, layer use, and tone-aware prosody"* |
| Venue thực tế | VLSP workshop, RIVF, KSE; nếu kết quả mạnh thì Interspeech |

### Rủi ro

- ViSEC nhỏ (3,18 giờ) và lệch người nói, nên chênh lệch nhỏ giữa các model có thể không có ý nghĩa thống kê. Bắt buộc phải có khoảng tin cậy và nhiều seed.
- IEMOCAP và MSP-Podcast phải xin quyền, có thể mất thời gian. Phương án dự phòng: RAVDESS, CREMA-D.
- Checkpoint của Vesper và CARE: đã kiểm tra README ngày 27/10/2026, **không có link checkpoint**. Vesper phải tự pretrain từ WavLM-Large.
- D1 mới có 1 model. Nếu emotion2vec+ không lệch thì phải nói là hiện tượng riêng của ExHuBERT, và D2 sẽ yếu hơn.
