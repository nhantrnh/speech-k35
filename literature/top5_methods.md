# Danh sách đọc chính (5 + 1 bài) và lý do chọn (29/10/2026)

Rubric (30%): *"Với topic đã chọn, hiện tại trên thế giới (và trong nước) đang giải quyết như thế nào?"* Tìm ít nhất 5 bài Q1/Q2 hoặc A/A\* trong 3–5 năm gần đây, đọc, tóm tắt, phân tích ưu/nhược điểm.

Vì vậy 5 bài phải **đại diện cho các hướng chính mà giới nghiên cứu đang dùng để giải SER**, không chọn vì "method tốt nhất". Các bài SER đo trên dữ liệu, tác vụ và thước đo khác nhau (UAR, WAR nhị phân, CCC, weighted F1), nên không có cách so trực tiếp method nào tốt hơn method nào.

## 1. Quy trình chọn (trả lời câu "vì sao 5 bài này mà không phải bài khác")

**Bước 1: tìm có hệ thống.**
- **Lần 1 (25/10):** dùng ISCA và OpenAlex, có lọc venue. Ra 974 bài, sàng tiêu đề còn **196 bài SER lấy audio làm trung tâm, 2024–2026**, gom thành 13 hướng (`screened_2024_2026.csv`).
- **Lần 2 (29/10):** dùng `scripts/07_lit_search.py`. Tìm theo từ khoá ở 4 nguồn (OpenAlex, Semantic Scholar, Crossref, arXiv) và lần theo trích dẫn từ 8 bài hạt giống. Ra 2.309 bài, trong đó 1.477 bài liên quan (`raw/lit_search_2026-10-29.md`).

**Bước 2: chọn hướng bằng quy tắc viết sẵn, có script tính lại được** (`scripts/08_score_directions.py`).

Danh sách đọc gồm hai phần, mỗi phần một quy tắc khác nhau.

**Phần A, "thế giới đang giải tốt nhất bằng gì" (2 bài).** Chỉ dùng bằng chứng bên ngoài, không dùng phán đoán của nhóm:
- **A1. Hướng của đội dẫn đầu sân đánh giá công bằng nhất.** Interspeech 2025 SER Challenge: 93 đội, test kín, chia theo người nói. Theo bài tổng kết, 76% đội top ghép giọng nói + văn bản. Hướng tương ứng là T10, cũng là hướng lớn tăng nhanh nhất: 95% số bài nằm trong 2025–2026.
- **A2. Hướng lớn tăng nhanh thứ hai** (chỉ xét hướng có ít nhất 10 bài): T2 Audio LLM, 89% số bài nằm trong 2025–2026. T12 có 100% nhưng chỉ 4 bài nên không xét.

**Phần B, "cái gì giải vấn đề của tiếng Việt" (3 bài).** Chấm điểm 13 hướng theo công thức viết trước khi tính:
- **Điểm = P + A + R**, mỗi thành phần từ 0 đến 1.
  - **P (độ phổ biến):** số bài của hướng chia cho số bài của hướng lớn nhất.
  - **A (áp dụng được cho dữ liệu ViSEC):** ViSEC có audio, một nhãn mỗi câu, mã người nói, giới tính, vùng miền, lấy từ YouTube. A = 1 nếu không cần gì ViSEC thiếu; 0,5 nếu cần thứ tạo tự động được (transcript từ ASR); 0 nếu cần thứ ViSEC không có, hoặc không phải phương pháp nhận dạng.
  - **R (nhắm vào lỗi nhóm đã thấy trên ViSEC):** 1 hoặc 0, dựa trên kết quả trong `code/EXHUBERT.md`.
- Mỗi giá trị A và R đều có lý do ghi trong script.

| Hướng | Số bài | P | A | R | Điểm | Lỗi đã thấy trên ViSEC |
|---|---|---|---|---|---|---|
| **T5 Đa ngôn ngữ / ít tài nguyên** | 23 | 0,92 | 1 | 1 | **2,92** | Model tiếng Anh chạy trên tiếng Việt |
| **T4 Chuyển giữa bộ dữ liệu** | 20 | 0,80 | 1 | 1 | **2,80** | Zero-shot đoán 61% câu là giận |
| **T1 SSL** | 17 | 0,68 | 1 | 1 | **2,68** | Model nền quyết định kết quả (0,529 → 0,545 → 0,595) |
| **T8 Cao độ / ngữ điệu** | 16 | 0,64 | 1 | 1 | **2,64** | Thanh điệu lẫn với cảm xúc (giả thuyết chính D2) |
| T6 Fairness (giới tính, vùng miền) | 14 | 0,56 | 1 | 1 | 2,56 | Giọng Nam 0,555, thấp hơn Bắc 0,609 / Trung 0,619 |
| T13 Theo người nói | 7 | 0,28 | 1 | 1 | 2,28 | Một người nói chiếm 42% dữ liệu |
| T7 Nhiễu, dữ liệu tự nhiên | 25 | 1,00 | 1 | 0 | 2,00 | Chưa thấy lỗi do nhiễu |
| T2 Audio LLM | 18 | 0,72 | 1 | 0 | 1,72 | (vào qua phần A) |
| T3 Nhãn mơ hồ | 24 | 0,96 | 0,5 | 0 | 1,46 | Cần nhãn của nhiều người gán |
| T10 Âm học + văn bản | 19 | 0,76 | 0,5 | 0 | 1,26 | (vào qua phần A) |
| T11, T9, T12 | 2 / 7 / 4 | | | | ≤ 1,08 | Quá ít bài / không phải phương pháp / cần nhãn arousal–valence |

**Kết quả phần B:** T4 và T5 được **gộp thành một hướng "chuyển miền / chuyển ngôn ngữ"**, vì cùng giải một việc: đưa model sang dữ liệu khác phân bố. Emo-DNA làm cả hai, chuyển giữa 6 bộ thuộc 4 ngôn ngữ. Ba hướng điểm cao nhất sau khi gộp là **T4/T5, T1, T8**.

**Độ nhạy của kết quả, ghi rõ để không giấu:**
- T8 (2,64) chỉ hơn T6 Fairness (2,56) 0,08 điểm. Đổi trọng số một chút là hai hướng đổi chỗ cho nhau.
- Phần fairness nhóm vẫn có trong phân tích riêng (UA theo vùng miền, theo giới tính). Nếu thầy muốn thêm một bài thì T6 là hướng kế tiếp.
- Nếu không gộp T4 với T5 thì phần B là T5, T4, T1, và T8 bị đẩy ra. Lúc đó phải thêm một bài chuyển ngôn ngữ riêng (ví dụ Layer-Anchoring, Interspeech 2024).

**Lý do sai ở bản trước, đã sửa:**
- Bản trước bỏ T7 vì "ViSEC là dữ liệu sạch". Điều này sai: ViSEC lấy từ YouTube. T7 bị loại vì **chưa thấy lỗi do nhiễu trên ViSEC** (R = 0), không phải vì dữ liệu sạch.
- Bản trước bỏ T6 vì "không phải cách giải bài toán nhận dạng". Điều này cũng sai: T6 áp dụng được (ViSEC có nhãn vùng miền) và nhắm đúng lỗi đã thấy. T6 chỉ thua T8 rất sát.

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

## 2a. Bài thứ 6: emotion2vec

| Hướng | Bài | Venue | Ý chính | Toàn văn / Code | Tóm tắt |
|---|---|---|---|---|---|
| SSL (model nền mặc định của SER) | **emotion2vec** ([arXiv 2312.15185](https://arxiv.org/abs/2312.15185)) | Findings of ACL 2024 | Pretrain tiếp data2vec 2.0 trên 262 giờ giọng cảm xúc không nhãn, loss mức câu + mức khung. Đóng băng + lớp tuyến tính đã vượt WavLM-large trên IEMOCAP | arXiv ✅ / [GitHub](https://github.com/ddlBoJack/emotion2vec), có trọng số | [15](summaries/15_emotion2vec.md) |

**Vì sao thêm:** đây là model SER được dùng làm nền mặc định nhiều nhất hiện nay, và là baseline của nhóm (script 07). Thiếu bài này thì câu trả lời "thế giới đang giải thế nào" có lỗ hổng.

**Vì sao là bài thứ 6, không thay bài nào:** venue Findings of ACL không có hạng CORE riêng. Phân tích trích dẫn cho thấy bài ở Findings tương đương khoảng hạng A ([KInIT](https://kinit.sk/sk/?p=33704)), nhưng đó không phải hạng chính thức. Vì vậy:
- **5 bài chính đạt chuẩn venue chặt** (ICLR, ACM MM, Interspeech × 3);
- emotion2vec là bài bổ sung.

Rubric ghi "ít nhất 5 bài", nên dù thầy có chấp nhận Findings hay không, danh sách vẫn đạt yêu cầu.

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
| SSL | ExHuBERT | emotion2vec (ACL Findings 2024) | **Không loại nữa, đưa vào làm bài thứ 6** (mục 2a) |
| | | Vesper (TAFFC 2024, Q1) | Cùng hướng với ExHuBERT, không công bố trọng số. Trích ở phần liên quan |
| Audio LLM | EmotionThinker | **SECap** (AAAI 2024, A\*) | Xem mục 4 |
| | | C²SER (TASLP) | Năm và volume chưa xác minh được trên IEEE Xplore |
| Chuyển bộ dữ liệu | Emo-DNA | Phonetically-Anchored DA (TAFFC 2025) | Chưa thấy code |
| | | Layer-Anchoring (Interspeech 2024) | Không có code |
| | | NOVA-ARC (ACL 2026) | Mới đăng, không có code |
| Cao độ | PCM | Pitch-fusion (ICASSP 2024, bài gốc ViSEC) | ICASSP hạng B (CORE2023), không đạt chuẩn. Đưa vào mục "trong nước" |
| | | Improving PTM-based SER from Low-Level Features (IEEE TMM 2024) | Không đọc được toàn văn (IEEE chặn) |
| Âm học + nội dung | SAILER | MEDUSA (NTUA, hạng 1, Macro-F1 0,4316; code [emopodntua/medusa](https://github.com/emopodntua/medusa)) | Hơn SAILER 0,0035 Macro-F1. Sai số chuẩn trên 3.200 câu test khoảng 0,009, nên hai đội không phân biệt được về thống kê. MEDUSA cần ensemble 14 model và chưa thấy công bố trọng số; SAILER công bố trọng số và có kết quả của một model đơn |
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
