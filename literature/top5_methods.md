# 5 bài đọc chính và lý do chọn (29/10/2026)

Rubric (30%): *"Với topic đã chọn, hiện tại trên thế giới (và trong nước) đang giải quyết như thế nào?"* Tìm ít nhất 5 bài Q1/Q2 hoặc A/A\* trong 3–5 năm gần đây, đọc, tóm tắt, phân tích ưu/nhược điểm.

Vì vậy 5 bài phải **đại diện cho các hướng chính mà giới nghiên cứu đang dùng để giải SER**, không chọn vì "method tốt nhất". Các bài SER đo trên dữ liệu, tác vụ và thước đo khác nhau (UAR, WAR nhị phân, CCC, weighted F1), nên không có cách so trực tiếp method nào tốt hơn method nào.

## 1. Quy trình chọn (trả lời câu "vì sao 5 bài này mà không phải bài khác")

**Bước 1: tìm có hệ thống.**
- **Lần 1 (25/10):** dùng ISCA và OpenAlex, có lọc venue. Ra 974 bài, sàng tiêu đề còn **196 bài SER lấy audio làm trung tâm, 2024–2026**, gom thành 13 hướng (`screened_2024_2026.csv`).
- **Lần 2 (29/10):** dùng `scripts/07_lit_search.py`. Tìm theo từ khoá ở 4 nguồn (OpenAlex, Semantic Scholar, Crossref, arXiv) và lần theo trích dẫn từ 8 bài hạt giống. Ra 2.309 bài, trong đó 1.477 bài liên quan (`raw/lit_search_2026-10-29.md`).

**Bước 2: chọn hướng theo đặc điểm bài toán của nhóm.** Bài toán là SER tiếng Việt trên ViSEC, có các đặc điểm:
- ít dữ liệu (3,18 giờ);
- **có thanh điệu**;
- model có sẵn đều train trên ngôn ngữ khác;
- **chỉ có audio, không có transcript**.

| Hướng (số bài 2024–2026) | Giữ? | Lý do |
|---|---|---|
| T1 Model tự học biểu diễn, SSL (17) | ✅ | Cách giải chủ đạo hiện nay; nhóm dùng làm nền |
| T2 Audio / Speech LLM (18) | ✅ | Hướng tăng nhanh nhất: số bài có nhãn "Audio LLM" theo năm 2023–2026 là 7 → 7 → 23 → 26 (`direction_counts_by_year.csv`) |
| T4 + T5 Chuyển giữa bộ dữ liệu / ngôn ngữ (20 + 23) | ✅ | Đúng tình huống model có sẵn chạy trên tiếng Việt |
| T8 Ngữ điệu / cao độ (16) | ✅ | Tiếng Việt có thanh điệu, cao độ vừa mang nghĩa từ vừa mang cảm xúc |
| T10 Kết hợp âm học + nội dung lời nói (19) | ✅ | Là công thức của các đội dẫn đầu (mục 2b); với ViSEC thì lấy transcript bằng ASR tiếng Việt |
| T7 Nhiễu, dữ liệu tự nhiên (25) | ❌ | ViSEC là dữ liệu sạch |
| T3 Nhãn mơ hồ (24) | ❌ | ViSEC chỉ có một nhãn cho mỗi câu, không có nhãn của nhiều người gán |
| Hội thoại (ERC), đa phương thức | ❌ | ViSEC chỉ có câu đơn, chỉ có audio |
| T6 Fairness, T9 Benchmark, T11–T13 | ❌ | Không phải cách giải bài toán nhận dạng; benchmark chỉ dùng làm nguồn số liệu |

**Bước 3: mỗi hướng chọn một bài đại diện.** Tiêu chí theo thứ tự:
1. Venue A\*/A/Q1/Q2, xuất bản 2023–2026.
2. **Tải được toàn văn**, để cả nhóm đọc được.
3. Báo cáo kết quả trên bộ dữ liệu công khai, để có số tham chiếu.
4. Có code, ưu tiên có trọng số.
5. Ý tưởng áp dụng được cho tiếng Việt.

## 2. Năm bài được chọn

| # | Hướng | Bài | Venue | Ý chính của phương pháp | Toàn văn / Code | Tóm tắt |
|---|---|---|---|---|---|---|
| 1 | SSL | **ExHuBERT** ([arXiv 2406.10275](https://arxiv.org/abs/2406.10275)) | Interspeech 2024 (A) | Fine-tune HuBERT trên 37 bộ dữ liệu cảm xúc (15 ngôn ngữ), chèn block khởi tạo 0 để chuyển sang bộ mới mà không quên kiến thức cũ | arXiv ✅ / [HF](https://huggingface.co/amiriparian/ExHuBERT) có trọng số | [03](summaries/03_ExHuBERT.md) |
| 2 | Audio LLM | **EmotionThinker** ([arXiv 2601.15668](https://arxiv.org/abs/2601.15668)) | ICLR 2026 oral (A\*) | Dạy Qwen2.5-Omni-7B nghe ngữ điệu (SFT), rồi huấn luyện RL (GRPO) có thưởng cho cả đáp án lẫn lập luận; vừa đoán cảm xúc vừa giải thích | arXiv ✅ / [GitHub](https://github.com/dingdongwang/EmotionThinker) 66★, có trọng số | [09](summaries/09_EmotionThinker.md) |
| 3 | Chuyển bộ dữ liệu | **Emo-DNA** ([arXiv 2308.02190](https://arxiv.org/abs/2308.02190)) | ACM MM 2023 (A\*) | Tách đặc trưng cảm xúc khỏi đặc trưng bộ dữ liệu bằng contrastive; căn chỉnh hai mức (nhãn giả + MMD); không cần nhãn ở bộ đích | arXiv ✅ / [GitHub](https://github.com/Jiaxin-Ye/Emo-DNA) có checkpoint | [12](summaries/12_EmoDNA.md) |
| 4 | Cao độ | **PCM** ([PDF](https://www.isca-archive.org/interspeech_2025/ryu25_interspeech.pdf)) | Interspeech 2025 (A) | Đường cao độ làm query của cross-attention trên wav2vec2 đóng băng; cách nhúng cao độ tốt nhất phụ thuộc vào việc có lệch ngôn ngữ hay không | ISCA ✅ / [GitHub](https://github.com/snucclab/PCM) | [13](summaries/13_PCM.md) |
| 5 | Âm học + nội dung (công thức đang dẫn đầu) | **SAILER** ([PDF](https://www.isca-archive.org/interspeech_2025/feng25_interspeech.pdf)) | Interspeech 2025 (A) | Whisper-large-v3 + RoBERTa ghép nối, học phân bố nhãn bằng KL, trộn audio và bỏ bớt nhãn để xử lý lớp hiếm. **Hạng 2/93 đội** ở Interspeech 2025 SER Challenge | ISCA ✅ / [GitHub](https://github.com/tiantiaf0627/vox-profile-release) 96★, có trọng số (bản chỉ giọng nói) | [14](summaries/14_SAILER.md) |

## 2b. State-of-the-art của SER hiện nay đứng ở đâu

SER không có một bài state-of-the-art duy nhất; "tốt nhất" phụ thuộc vào benchmark.

| Sân | Đặc điểm | Dẫn đầu | Số |
|---|---|---|---|
| **Interspeech 2025 SER Challenge** (MSP-Podcast) | Giọng tự nhiên, 8 cảm xúc, chia theo người nói, test cân bằng và kín, 93 đội | NTUA / MEDUSA (ensemble 14 model); **SAILER** hạng 2 | Macro-F1 0,4316 / **0,4281** (baseline 0,329) |
| IEMOCAP 4 lớp | Giọng đóng vai; không có cách chia thống nhất | **EmotionThinker** (cách chia không rõ); SALMONN-13B; Whisper-large-v3 đóng băng | UA khoảng 77,7 / 74,9 / 73,5 |
| EmoBox (32 bộ, 14 ngôn ngữ) | Nhiều ngôn ngữ, model đóng băng | Whisper-large-v3 | Nhất ở 23/32 bộ |

Theo bài tổng kết challenge ([Naini et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/naini25_interspeech.pdf)), công thức chung của các đội dẫn đầu là:
- **model giọng nói lớn ghép với model văn bản** (76% đội);
- **ensemble** (95% đội);
- loss có trọng số hoặc nhãn mềm để xử lý lớp hiếm.

Vị trí của 5 bài:
- **SAILER và EmotionThinker** đại diện cho nhóm đang dẫn đầu.
- **ExHuBERT, Emo-DNA, PCM** không đứng đầu sân chung nào, nhưng giải đúng các vấn đề riêng của tiếng Việt: chuyển ngôn ngữ, lệch miền, thanh điệu.
- Bài *Charting 15 Years* (TAC 2026) cho thấy tiến bộ đã chững lại từ khi có model tự học biểu diễn, và không có model nào thắng ở mọi bộ dữ liệu.

## 3. Bài cùng hướng bị loại, và lý do

| Hướng | Bài được chọn | Bài bị loại | Lý do loại |
|---|---|---|---|
| SSL | ExHuBERT | emotion2vec (ACL Findings 2024, 468 trích dẫn) | Findings không có hạng CORE riêng nên khó chứng minh đạt chuẩn venue. Vẫn dùng làm baseline |
| | | Vesper (TAFFC 2024, Q1) | Cùng hướng với ExHuBERT, không công bố trọng số. Trích ở phần liên quan |
| Audio LLM | EmotionThinker | **SECap** (AAAI 2024, A\*) | Xem mục 4 |
| | | C²SER (TASLP) | Năm và volume chưa xác minh được trên IEEE Xplore |
| Chuyển bộ dữ liệu | Emo-DNA | Phonetically-Anchored DA (TAFFC 2025) | Chưa thấy code |
| | | Layer-Anchoring (Interspeech 2024) | Không có code |
| | | NOVA-ARC (ACL 2026) | Mới đăng, không có code |
| Cao độ | PCM | Pitch-fusion (ICASSP 2024, bài gốc ViSEC) | ICASSP hạng B (CORE2023), không đạt chuẩn. Đưa vào mục "trong nước" |
| | | Improving PTM-based SER from Low-Level Features (IEEE TMM 2024) | Không đọc được toàn văn (IEEE chặn) |
| Âm học + nội dung | SAILER | MEDUSA (NTUA, hạng 1, Macro-F1 0,4316) | Ensemble 14 model, khó tái lập; chưa thấy code |
| | | CARE (TASLP 2025, Q1) | Không đứng đầu sân nào, không công bố trọng số. Trích ở phần liên quan ([tóm tắt 07](summaries/07_CARE.md)) |

## 4. EmotionThinker hay SECap (cùng hướng Audio LLM)

| Tiêu chí | SECap (AAAI 2024) | EmotionThinker (ICLR 2026 oral) |
|---|---|---|
| Hạng venue | A\* | A\* |
| Bài toán | **Sinh câu mô tả** cảm xúc bằng tiếng Trung (captioning) | **Phân loại cảm xúc** kèm lời giải thích |
| Thước đo | BLEU, CIDEr, độ giống câu, MOS. **Không có UA/WA** | Accuracy trên IEMOCAP, MELD, RAVDESS, SAVEE. So được với SER thường |
| Dữ liệu | EMOSpeech **nội bộ**, 7 người nói, chia ngẫu nhiên theo câu. Chỉ công bố tập test | Bộ dữ liệu công khai, cộng EmotionCoT-35K do tác giả tạo. RAVDESS/SAVEE đánh giá zero-shot |
| Liên quan cao độ / ngữ điệu | Không xét riêng | **Trọng tâm của bài.** Có đo khả năng nghe ngữ điệu của model, và cách dạy model nghe ngữ điệu |
| Độ mới, xu hướng | 2024, 39 trích dẫn | 2026, đại diện cho làn sóng RL kiểu R1 trong speech |
| Chạy trên tài nguyên của nhóm | LLaMA-7B tiếng Trung; ViSEC không có caption | 7B, khoảng 17,9 GB, cần lượng tử hoá 4-bit để chạy trên T4. Dùng được làm baseline zero-shot |
| Điểm yếu chính | Không chia theo người nói; không có số phân loại | Chuỗi lập luận sinh khi GPT-4o đã biết nhãn đúng; không chia theo người nói; GPT-4o vừa tạo dữ liệu vừa chấm điểm |

**Chọn EmotionThinker**, vì:
- Bài làm đúng bài toán phân loại và có số so được.
- Nhắm thẳng vào ngữ điệu, đúng vấn đề của tiếng Việt.
- Đại diện cho xu hướng mới nhất của hướng LLM.

SECap vẫn được trích như bài mở đầu hướng "mô tả cảm xúc bằng ngôn ngữ".

## 5. Trong nước

Chưa tìm thấy bài nào vừa của nhóm Việt Nam / trên dữ liệu tiếng Việt, vừa đạt chuẩn venue, vừa **tải được toàn văn**. Ngày tra: 29/10/2026. Nguồn: OpenAlex, Semantic Scholar, Crossref, arXiv, Unpaywall. Phần "trong nước" của rubric vì vậy trình bày thành một mục bối cảnh riêng, không tính vào 5 bài:

| Bài | Venue | Nội dung | Dùng thế nào |
|---|---|---|---|
| EmoDim (Ta, Le, Huỳnh, Đỗ; ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi) | Information Sciences 2025 (Q1) | Contrastive riêng cho arousal và valence; **77,40 UA trên ViSEC** | **Không có bản mở**: OpenAlex ghi "closed", SSRN từ chối kết nối. Chỉ dùng abstract và code để trích số |
| Pitch-fusion (Thanh et al.) | ICASSP 2024 (B) | Bài tạo ra ViSEC; nhánh cao độ CNN tăng UA từ 61,7 lên 72,7 | Nguồn của dataset; liên hệ với PCM |
| ViP-VL | arXiv 2026 | Model tự học biểu diễn cho tiếng Việt; 74,45 UA trên ViSEC | Số tham chiếu |
| VLSP 2025 shared task | Workshop VLSP | SER tiếng Việt 2 lớp | Bối cảnh cộng đồng trong nước |

Tất cả các bài trên **đều chia ViSEC theo câu**, nên cùng một người nói có ở cả train và test (`code/EXHUBERT.md` mục 5d). Đây là điểm nhóm bổ sung: đánh giá theo người nói.

## 6. Bảng so sánh chung 5 bài

| | ExHuBERT | EmotionThinker | Emo-DNA | PCM | SAILER |
|---|---|---|---|---|---|
| Đầu vào → model | waveform → HuBERT-L, 48 tầng | waveform → Qwen2.5-Omni-7B | MFCC → CNN + TCN + Bi-LSTM (nhỏ) | waveform + cao độ → wav2vec2-L đóng băng + cross-attention | waveform + transcript → Whisper-large-v3 + RoBERTa-large |
| Ngôn ngữ dữ liệu | 15 ngôn ngữ (có Quan Thoại, Miến Điện) | Anh | Trung, Đức, Ý, Anh | Anh, Hàn | Anh (MSP-Podcast, giọng tự nhiên) |
| Chia theo người nói | Có với bộ trong EmoSet; không ghi rõ với 6 bộ mới | Không mô tả | Khác bộ dữ liệu, nên người nói ở bộ đích là người mới | Có (IEMOCAP, MSP) | Có; tập test cân bằng và kín |
| Thước đo | UAR | Accuracy (bài gọi là "unweighted") | WAR, F1 (nhị phân) | CCC | Macro-F1 (8 lớp) |
| Kết quả chính | 74,2 UAR trung bình 6 bộ mới (HuBERT EmoSet++: 71,1) | 68,89 trung bình 4 bộ (BLSP-Emo: 65,41) | Arousal 74,3 WAR (không thích nghi: 60,0) | IEMOCAP CCC trung bình 0,646 (không cao độ: 0,610) | Test 0,4281, hạng 2/93 (baseline 0,329; đội nhất 0,4316) |
| Chạy lại được trên Kaggle T4 | ✅ (đã chạy) | 🟡 chỉ chạy suy luận, cần 4-bit | ✅ CPU | ✅ | ✅ zero-shot bằng trọng số có sẵn; train lại nhánh giọng nói vừa T4 |
| Áp dụng cho tiếng Việt | Model chính; zero-shot 0,387 → fine-tune 0,595 / 0,694 UA | Baseline zero-shot; pipeline trích ngữ điệu | Thay "trừ độ lệch" bằng thích nghi không cần nhãn | Ghép nhánh cao độ vào ExHuBERT (khả năng vượt 73–74% nhất) | Đo xem nội dung lời nói (PhoWhisper → PhoBERT) có giúp SER tiếng Việt không; Whisper làm model nền thứ hai |

## 7. Còn phải xác minh
- Hạng venue lấy theo CORE2023 cho hội nghị; tạp chí chưa tra trực tiếp quartile trên Scimago.
- EmotionThinker: bài ghi "unweighted accuracy" nhưng cột Avg không bằng trung bình cộng 4 bộ (xem mục 8 của tóm tắt 09).
- Số trích dẫn của EmotionThinker chưa lấy được (Semantic Scholar giới hạn tốc độ).
