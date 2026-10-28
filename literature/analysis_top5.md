# Phân tích sâu 5 bài chính (29/10/2026)

Tài liệu này đi sau các bản tóm tắt ([03](summaries/03_ExHuBERT.md), [09](summaries/09_EmotionThinker.md), [12](summaries/12_EmoDNA.md), [13](summaries/13_PCM.md), [14](summaries/14_SAILER.md)). Tóm tắt trả lời câu "bài làm gì". Tài liệu này trả lời ba câu khác:
- **bằng chứng của bài mạnh đến đâu**;
- **cái gì thật sự tạo ra kết quả**;
- **nhóm học được gì cho tiếng Việt**.

Lý do chọn 5 bài: [top5_methods.md](top5_methods.md). Cả 5 bài đều đã đọc toàn văn.

## 1. Khung phân tích dùng chung

Mỗi bài được xét theo 5 câu hỏi:
1. **Tuyên bố chính** là gì?
2. **Bằng chứng**: chia dữ liệu thế nào (có theo người nói không), test có kín không, chạy bao nhiêu seed, có độ lệch chuẩn hay kiểm định không?
3. **Cái gì thật sự tạo ra mức tăng?** Đọc từ ablation, không đọc từ phần tác giả quảng bá.
4. **Đe doạ tính đúng đắn**: so sánh có công bằng không, có rò rỉ dữ liệu không?
5. **Bài học cho ViSEC.**

## 2. Phân tích từng bài

### 2.1 ExHuBERT (Interspeech 2024)

**Tuyên bố:**
- (1) Fine-tune HuBERT trên 37 bộ dữ liệu cảm xúc (EmoSet++) giúp cả bộ đã thấy lẫn bộ chưa thấy.
- (2) Chèn block mở rộng (BBE) giúp chuyển sang bộ mới tốt hơn nữa.

**Cái gì thật sự tạo ra mức tăng (Bảng 2, 6 bộ chưa thấy):**

| Bước | UAR trung bình | Mức tăng |
|---|---|---|
| HuBERT-L gốc (LibriSpeech) | 63,3 | — |
| + fine-tune trên EmoSet++ | 71,1 | **+7,8** |
| + chèn block mở rộng (ExHuBERT) | 74,2 | +3,1 |
| Chèn block nhưng **không** qua EmoSet++ | 61,3 | −2,0 |

- **Phần lớn mức tăng đến từ dữ liệu cảm xúc đa ngữ liệu, không phải từ kiến trúc.** Block mở rộng chỉ có ích khi model đã học cảm xúc trước.
- **+3,1 của block mở rộng chủ yếu nhờ SyntAct**, một bộ giọng tổng hợp: 84,6 → 93,0, tăng 8,4. Bỏ SyntAct thì trung bình 5 bộ còn lại tăng từ 68,3 lên 70,4, chỉ +2,1. MLEnd còn giảm (81,4 → 80,0).
- Không có seed lặp lại hay độ lệch chuẩn, nên +2 điểm chưa chắc vượt nhiễu.

**Đe doạ tính đúng đắn (phát hiện khi đọc lại):**
- **Baseline ở Bảng 1 không cân bằng.** Footnote 5–6 cho thấy HuBERT dùng checkpoint `hubert-large-ls960-ft`, tức **đã fine-tune cho nhận dạng lời nói**. Whisper được train cùng cấu hình (3.000 bước, lr 1e-5) với đầu vào log-Mel. Kết quả Whisper kém nhất (42%) **ngược với EmoBox và SAILER**, nơi Whisper-large-v3 mạnh nhất. Nhiều khả năng Whisper chưa được tune đúng, nên việc "chọn HuBERT làm nền" không được chứng minh chắc chắn.
- **Bảng 1 là kết quả trong miền.** Các bộ này nằm trong dữ liệu train, ví dụ EMO-DB đạt 99,1.
- **6 bộ "chưa thấy" khá đặc biệt:**
  - SyntAct là giọng tổng hợp;
  - VIVAE là âm thanh không lời (cười, la hét);
  - MLEnd là bộ **đọc số** có ngữ điệu.
  
  Cách chia train/test của 6 bộ này không được mô tả.
- Bản ba lần (XLarge) chỉ được 42,0, tác giả gọi là "overfit". Mức giảm lớn như vậy cũng có thể là train hỏng, nhưng không có phân tích.

**Bài học cho ViSEC (đã có số của nhóm):**
- **Nhãn 6 ô arousal × valence không tự chuyển sang tiếng Việt.** Zero-shot đoán 61% số câu là giận, arousal UA chỉ 0,579.
- **Fine-tune theo đúng công thức của bài thì hiệu quả:** UA 0,595 (chia theo người nói) và 0,694 (chia theo câu). Tức phần "fine-tune block mở rộng trên bộ đích" của bài đúng với tiếng Việt.
- **Tầng giữa tốt hơn tầng cuối** (linear probe đạt đỉnh ở cặp tầng 11). Bài không phân tích theo tầng.
- **Cần thử Whisper** vì bằng chứng của bài về Whisper yếu.

### 2.2 EmotionThinker (ICLR 2026 oral)

**Tuyên bố:**
- (1) Model LLM giọng nói nghe ngữ điệu kém, và SFT tập trung vào ngữ điệu khắc phục được.
- (2) RL với thưởng cho cả đáp án lẫn lập luận (GRPO-PTR) cho accuracy và chất lượng giải thích tốt nhất trong 16 model.

**Cái gì thật sự tạo ra mức tăng accuracy (Bảng 4):**

| Bước | Accuracy trung bình | Mức tăng |
|---|---|---|
| Qwen2.5-Omni-7B | 50,83 | — |
| + SFT ngữ điệu (EmotionThinker-Base) | 52,63 | +1,8 |
| + GRPO chỉ thưởng đáp án đúng | 62,91 | **+10,3** |
| + thưởng lập luận, tăng dần (bản đầy đủ) | 68,89 | +6,0 |

- **SFT ngữ điệu nâng khả năng nghe ngữ điệu rất mạnh** (Bảng 5: cao độ 25,7 → 75,1%) **nhưng accuracy cảm xúc chỉ tăng 1,8.** Nghe được ngữ điệu không tự động thành nhận ra cảm xúc. Đây là kết luận quan trọng nhưng bài không nói ra.
- Mức tăng lớn nhất đến từ **RL thưởng đáp án đúng**, tức là tối ưu trực tiếp theo nhãn.

**Đe doạ tính đúng đắn:**
- **So sánh không cân bằng.** IEMOCAP và MELD có trong dữ liệu train của EmotionThinker (EmotionCoT-35K lấy từ hai bộ này). Phần lớn baseline thì chạy zero-shot. Chỉ RAVDESS và SAVEE là zero-shot cho mọi model. Trên hai bộ đó:
  - EmotionThinker: 71,56 / 73,96;
  - Qwen-Audio-Chat: 70,11 / 71,53;
  - BLSP-Emo: 72,00 / 63,73.
  
  **Khoảng cách thu hẹp còn khoảng 2 điểm**, so với 12 điểm trên IEMOCAP.
- **Biến động giữa các lần chạy ngang mức tăng của ablation.** Bảng 6 với K = 8 (cấu hình mặc định) cho trung bình 67,35 và IEMOCAP 75,82. Bảng chính ghi 68,89 và 77,68. Chênh khoảng 1,5 điểm, lớn hơn đóng góp của τ (1,2 điểm). Bài không chạy nhiều seed.
- **Lập luận được sinh khi đã biết nhãn đúng.** Prompt cho GPT-4o có `{item['emotion']}`, chỉ kèm câu "hãy giả sử bạn không biết nhãn" (Hình 2). Lập luận vì vậy là hợp lý hoá ngược từ nhãn.
- **Đánh giá vòng tròn.** GPT-4o vừa tạo dữ liệu lập luận vừa chấm điểm lập luận. Phần người chấm chỉ có 20 mẫu mỗi model và không báo độ đồng thuận giữa người chấm.
- Cột Avg không bằng trung bình cộng 4 bộ (70,7 so với 68,89). Cách chia IEMOCAP không được mô tả.

**Bài học cho ViSEC:**
- **Không nên mặc định "dạy model nghe cao độ là giúp nhận cảm xúc".** Bằng chứng của chính bài này cho thấy mức tăng nhỏ. Với tiếng Việt, cao độ còn lẫn thanh điệu, nên càng phải đo chứ không giả định. Đây là lý do nhóm cần đo trực tiếp, ví dụ thêm nhánh cao độ kiểu PCM rồi xem UA có tăng không.
- Model 7B dùng được làm **baseline zero-shot** nếu lượng tử hoá 4-bit trên T4. Không train lại được.

### 2.3 Emo-DNA (ACM MM 2023)

**Tuyên bố:** tách đặc trưng cảm xúc khỏi đặc trưng bộ dữ liệu, rồi căn chỉnh hai mức (lớp + toàn bộ). Cách này tránh căn chỉnh nhầm và lẫn lớp khi chuyển sang bộ dữ liệu không có nhãn.

**Cái gì thật sự tạo ra mức tăng (Bảng 4, arousal WAR):**

| Biến thể | WAR |
|---|---|
| Không thích nghi | 60,0 |
| Đủ thành phần trừ phần tách đặc trưng (V3) | 71,5 |
| Đủ thành phần trừ phần căn chỉnh (V4) | 64,4 |
| Đầy đủ | 74,3 |

**Căn chỉnh hai mức đóng góp chính** (bỏ đi thì giảm 9,9). Phần tách đặc trưng chỉ thêm khoảng 2,8. Trong phần căn chỉnh, **ngưỡng nhãn giả tăng dần** là yếu tố quyết định: không có ngưỡng thì 63,3, ngưỡng thích nghi thì 74,3 (Bảng 6).

**Đe doạ tính đúng đắn:**
- **Không nói cách chọn checkpoint khi đích không có nhãn.** Đây là lỗi phổ biến của UDA: nếu chọn theo nhãn test của đích thì số báo cáo lạc quan.
- Model nhỏ trên MFCC. Baseline "không thích nghi" yếu (60,0), nên mức tăng tương đối dễ đạt hơn so với khi dùng model pretrain.
- Chỉ arousal/valence nhị phân. Định nghĩa WAR mơ hồ.
- Có 3 lần chạy và độ lệch chuẩn. Đây là điểm cộng so với các bài khác.

**Bài học cho ViSEC:**
- Lỗi zero-shot của ExHuBERT là **lệch arousal ở mức toàn bộ dữ liệu**, đúng loại lệch mà căn chỉnh mức toàn bộ (MMD) nhắm tới.
- "Trừ độ lệch" (center_global, arousal 0,614) thực chất là dạng thô nhất của căn chỉnh mức toàn bộ: chỉ khớp trung bình.
- Emo-DNA là bản đầy đủ của ý đó, thêm căn chỉnh theo lớp bằng nhãn giả. Đây là cách trả lời câu hỏi trước đây của bạn: "có cách nào tổng quát hơn trừ độ lệch không".

### 2.4 PCM (Interspeech 2025)

**Tuyên bố:**
- (1) Đường cao độ làm query cho cross-attention giúp SER.
- (2) Nhúng tuyến tính giữ hình dạng đường cao độ tốt hơn CNN.
- (3) Khi model pretrain khác ngôn ngữ với dữ liệu thì CNN lại tốt hơn.

**Bằng chứng (Bảng 2):**
- **Cao độ giúp so với không cao độ ở cả 3 bộ.** IEMOCAP +0,036 CCC, MVD +0,051. Riêng MSP-Podcast chỉ +0,007.
- **Biến thể tốt nhất đổi theo từng bộ:** MSP thì tuyến tính không chuẩn hoá; IEMOCAP thì hai bản tuyến tính ngang nhau; MVD với model tiếng Anh thì CNN; MVD với model tiếng Hàn thì tuyến tính có chuẩn hoá.
  - Tuyên bố (2) không đúng ở mọi bộ.
  - Tuyên bố (3) dựa trên **một cặp so sánh**: 0,555 so với 0,535, và 0,553 so với 0,535. Chênh khoảng 0,02 CCC, 1 seed.

**Đe doạ tính đúng đắn:**
- 1 seed, không độ lệch chuẩn. Chọn biến thể sau khi thấy kết quả test.
- Batch 1, IEMOCAP 500 epoch, không nói cách chọn epoch.
- Công thức nhúng ngầm định đầu vào có độ dài cố định, nhưng bài không giải thích.
- Phần giải thích "giống người học ngoại ngữ" là suy diễn, không được kiểm chứng.

**Bài học cho ViSEC:**
- Tuyên bố chắc chắn nhất là **"thêm cao độ giúp"**. Tuyên bố CNN hay tuyến tính thì yếu. Vì vậy nên **chạy cả hai** trên ViSEC thay vì tin theo bài.
- Với tiếng Việt, đường cao độ thô chứa cả thanh điệu lẫn cảm xúc. PCM không xử lý chuyện này, và đó là chỗ nhóm có thể đóng góp: chuẩn hoá cao độ theo người nói hoặc vùng miền, hoặc khử thanh điệu.

### 2.5 SAILER (Interspeech 2025)

**Tuyên bố:** một hệ thống đơn giản (Whisper + RoBERTa, học phân bố nhãn, trộn audio) đạt top đầu challenge mà không cần ensemble lớn.

**Bằng chứng:** **mạnh nhất trong 5 bài, nhờ đánh giá bên ngoài.**
- Tập test **kín**, chia theo người nói, cân bằng lớp, do ban tổ chức chấm.
- So với 93 đội.
- Kết quả: hạng 2 (0,4281), sát đội nhất (0,4316), dù đội nhất dùng ensemble 14 model.

**Cái gì thật sự tạo ra mức tăng (development, Bảng 2–5):**

| Thành phần | Mức tăng Macro-F1 |
|---|---|
| Whisper-large-v3 thay WavLM-large (chỉ giọng nói) | +0,007 |
| **Thêm nhánh văn bản** | **+0,013 đến +0,019** |
| Hai cách tăng dữ liệu | +0,005 (nhưng average precision lớp hiếm tăng tới 0,035) |
| Học thêm nhãn phụ | +0,005 |
| **Ensemble 3 model** | **+0,020** |

**Đe doạ tính đúng đắn:** các bảng thành phần đều đo trên development, 1 seed. Mức tăng 0,002–0,005 không đáng tin. Riêng thứ hạng challenge là bằng chứng đáng tin.

**Bài học cho ViSEC:**
- Nhánh văn bản là thành phần đơn lẻ có mức tăng rõ nhất. Nhưng ViSEC lấy từ phim/YouTube và không có transcript, nên phải dùng ASR tiếng Việt. Khi đó cần đo xem lỗi ASR làm giảm bao nhiêu.
- **Whisper-large-v3 có sẵn trọng số cảm xúc**, dùng được làm baseline zero-shot thứ hai bên cạnh ExHuBERT.

## 3. So sánh chéo

### 3.1 Độ mạnh của bằng chứng

| Bài | Chia theo người nói | Test kín / bên ngoài | Nhiều seed | Baseline cân bằng | Xếp hạng bằng chứng |
|---|---|---|---|---|---|
| SAILER | ✅ | ✅ (challenge) | ❌ | ✅ (cùng tập test với 93 đội) | **1** |
| Emo-DNA | ✅ (khác bộ dữ liệu) | ❌ | ✅ (3 lần) | ✅ (cùng đầu vào, cùng encoder) | 2 |
| PCM | ✅ (IEMOCAP, MSP) | ❌ | ❌ | 🟡 (baseline lấy từ bài khác) | 3 |
| ExHuBERT | 🟡 (không rõ với 6 bộ mới) | ❌ | ❌ | ❌ (Whisper có thể chưa tune đúng) | 4 |
| EmotionThinker | ❌ (không mô tả) | ❌ | ❌ | ❌ (train trong miền, baseline zero-shot) | 5 |

**Bài có số cao nhất (EmotionThinker) lại có bằng chứng yếu nhất.** Đây là điểm nên nói khi trình bày với thầy.

### 3.2 Những gì cả 5 bài cùng cho thấy

1. **Dữ liệu và model nền quyết định phần lớn kết quả; mẹo phương pháp chỉ thêm ít.**
   - ExHuBERT: EmoSet++ +7,8, block mở rộng +2–3.
   - EmotionThinker: RL theo nhãn +10, SFT ngữ điệu +1,8.
   - SAILER: chọn Whisper và thêm văn bản quan trọng hơn các mẹo nhỏ.
2. **Mọi mức tăng nhỏ (dưới 2–3 điểm) trong các bài đều chưa vượt nhiễu,** vì gần như không bài nào chạy nhiều seed. Nhóm nên chạy nhiều seed và có khoảng tin cậy, như đã làm với bootstrap theo người nói.
3. **Cách chia dữ liệu làm đổi kết quả rất nhiều.** Trên ViSEC, chia theo câu cao hơn chia theo người nói khoảng 10 điểm (mục 5d của `code/EXHUBERT.md`). Chỉ SAILER và PCM chia theo người nói rõ ràng.
4. **Mâu thuẫn về Whisper:** kém nhất trong ExHuBERT, mạnh nhất trong SAILER và EmoBox. Cần tự kiểm chứng trên ViSEC.
5. **Cao độ: các bài không cùng một kết luận.** PCM: thêm cao độ giúp. EmotionThinker: nghe cao độ tốt hơn nhưng accuracy gần như không tăng. Với ngôn ngữ có thanh điệu thì càng chưa ai trả lời. Đây là khoảng trống rõ nhất cho nhóm.
6. **Không bài nào trong 5 bài đánh giá trên tiếng Việt.** Gần nhất là ExHuBERT có tiếng Quan Thoại, tiếng Miến Điện trong dữ liệu train, và Emo-DNA có CASIA (Quan Thoại).

## 4. Hệ quả cho các phần còn lại của rubric

**Phân tích chuyên sâu (20%): chọn ExHuBERT**, vì đã có đủ chuỗi kết quả trên ViSEC: zero-shot → hiệu chỉnh → linear probe theo tầng → fine-tune theo hai cách chia.

**Ablation (30%), xếp theo mức đáng làm:**

| # | Thí nghiệm | Kiểm chứng bài nào | Chi phí |
|---|---|---|---|
| 1 | ExHuBERT + nhánh cao độ (không / tuyến tính / CNN; có / không chuẩn hoá theo người nói) | PCM, câu hỏi thanh điệu | ~15 giờ GPU (4 biến thể × 5 fold) |
| 2 | Căn chỉnh không cần nhãn (MMD + nhãn giả) trên embedding ExHuBERT, so với "trừ độ lệch" | Emo-DNA | CPU (embedding đã có) |
| 3 | Whisper-large-v3 cảm xúc zero-shot và fine-tune đầu ra, so với ExHuBERT | SAILER, mâu thuẫn về Whisper | ~5 giờ GPU |
| 4 | Thêm nhánh văn bản (PhoWhisper → PhoBERT) | SAILER | ~6 giờ GPU |
| 5 | EmotionThinker 4-bit zero-shot trên một phần ViSEC | EmotionThinker | ~2 giờ GPU, rủi ro chạy không được |
| 6 | **Model pretrain tiếng Việt so với tiếng Anh:** fine-tune `nguyenvulebinh/wav2vec2-base-vi` (wav2vec2 base 95M, pretrain trên 13.000 giờ YouTube tiếng Việt, CC-BY-NC-4.0), so với ExHuBERT, có và không có nhánh cao độ | PCM (cách nhúng cao độ phụ thuộc lệch ngôn ngữ), ExHuBERT (lệch arousal khi chạy zero-shot); đây cũng là baseline của bài gốc ViSEC và ViP-VL | ~3–4 giờ GPU (5 fold) |
| 7 | **Mốc giọng trung tính:** ExHuBERT zero-shot trên VIVOS (giọng đọc tiếng Việt, không có cảm xúc). Nếu model vẫn đoán nhiều câu là "giận" thì lỗi nằm ở âm tiếng Việt (thanh điệu), không ở cảm xúc của ViSEC | Giả thuyết D2 (`gaps_and_contributions.md`) | ~15 phút GPU |

Mọi thí nghiệm đều chạy 5 fold theo người nói, báo UA kèm khoảng tin cậy, và chạy nhiều seed nếu đủ quota.

## 5. Câu hỏi thầy có thể hỏi và câu trả lời

- **"Vì sao không chọn bài có số cao nhất?"** Số không so được giữa các bài (khác dữ liệu, cách chia, thước đo). Bài có số cao nhất (EmotionThinker) lại có bằng chứng yếu nhất (mục 3.1). Nhóm vẫn đưa nó vào để đại diện cho hướng LLM.
- **"State-of-the-art là gì?"** Không có một bài duy nhất. Trên sân công bằng nhất (Interspeech 2025 Challenge), công thức dẫn đầu là model giọng nói lớn + văn bản + ensemble. SAILER đại diện cho công thức này ([top5_methods.md](top5_methods.md) mục 2b).
- **"Nhóm đóng góp gì?"**
  - (1) Đánh giá ViSEC theo người nói, và chỉ ra chia theo câu làm số cao hơn khoảng 10 điểm.
  - (2) Chẩn đoán lệch arousal khi model đa ngôn ngữ chạy zero-shot trên tiếng Việt.
  - (3) Kiểm chứng trên tiếng Việt các tuyên bố về cao độ và thích nghi miền mà các bài chưa kiểm chứng trên ngôn ngữ có thanh điệu.
