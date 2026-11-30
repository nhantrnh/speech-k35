# Phần 1. Nhận dạng cảm xúc qua giọng nói: thế giới và trong nước đang giải quyết như thế nào (30%)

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

Script và dữ liệu thô của hai lần tìm đều được lưu trong repo để tính lại được (Phụ lục C).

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
| **Interspeech 2025 SER Challenge** (MSP-Podcast) | Giọng tự nhiên, 8 cảm xúc, chia theo người nói, test kín. 93 đội tham gia cả hai task, 166 bài nộp ở task 1 [7] | Task 1: MEDUSA của đội NTUA (Macro-F1 0,4316), SAILER (0,4281). Baseline: 0,329 [7, Bảng 1] |
| IEMOCAP | Giọng đóng vai. Mỗi bài khác số lớp, cách chia, metric, nên **không xếp hạng được** | EmotionThinker: accuracy 77,68; train 9 lớp, có IEMOCAP trong train, không nêu cách chia [2, tr. 4, 6]. SALMONN-7B / 13B: weighted F1 75,8 / 72,9 (UA 76,9 / 74,9), 4 lớp, 5 fold, đã thấy IEMOCAP lúc pretrain [12, Bảng II]. Whisper-large-v3 đóng băng: UA 73,54, 5 lớp, 5 fold theo session [11, Bảng 1, 4] |
| EmoBox [11] (32 bộ, 14 ngôn ngữ) | Nhiều ngôn ngữ, model đóng băng | Whisper-large-v3 nhất ở 23/32 bộ |

**Công thức chung của các đội dẫn đầu** (theo bài tổng kết challenge; tỉ lệ tính trên 17 đội vượt baseline task 1 có trả lời khảo sát [7, tr. 3]):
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
1. venue đạt chuẩn, xuất bản 2023–2026 (trong khung 3–5 năm của đề). Khung chọn bài là 2023–2026; riêng bước đếm số bài theo hướng dùng 2024–2026;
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

Mỗi bài được phân tích theo cùng một khung, theo hướng dẫn đọc bài của môn học: bài toán và khoảng trống → phương pháp → thí nghiệm và kết quả (dữ liệu, cách chia, metric, cái gì tạo ra kết quả và vì sao) → điểm mạnh, điểm yếu → take-away và hướng phát triển → liên hệ với ViSEC và với thí nghiệm của nhóm. Mọi số và số trang lấy từ toàn văn PDF; "tr." là số trang trong bản PDF nhóm đọc. Mũi tên "→ 3a.5" chỉ tới mục trong các phần sau nơi nhóm kiểm chứng ý đó.

### [1] ExHuBERT: mở rộng HuBERT và fine-tune trên 37 bộ dữ liệu cảm xúc

*Đã đọc toàn văn bản arXiv (5 trang) và tài liệu bổ sung (supplementary material) trên trang model (3 trang).*

#### Bài toán, động lực và khoảng trống
- **Bài toán:** mỗi bộ dữ liệu cảm xúc chỉ có ít câu và ít người nói, nên khó train một mạng lớn trên một bộ. Các bộ lại khác nhau về điều kiện thu âm, kiểu cảm xúc (diễn, gợi, tự nhiên) và ngôn ngữ (tr. 1).
- **Động lực:** model Transformer pretrain như W2V2 và HuBERT đã tổng quát tốt. Wagner et al. fine-tune chúng trên MSP-Podcast và đạt kết quả tốt trên nhiều bộ (tr. 1).
- **Khoảng trống:** các cách làm nhiều bộ dữ liệu trước đó cần chiến lược riêng, như thích nghi miền hay adapter (EmoNet). Theo tác giả, chưa ai kiểm tra liệu có học được *một* model chuyển giao tốt trên tập rất không đồng nhất mà không cần các chiến lược đó (tr. 1).

#### Phương pháp chi tiết
1. **Gom EmoSet++ và fine-tune nhiều bộ (§2, §3.1).**
   - 37 bộ, 15 ngôn ngữ, 150.907 câu, 119,5 giờ; phần lớn câu dài 0–5 giây [1, Hình 1].
   - 106 nhãn gốc được gộp về 6 ô: {kích động thấp, cao} × {âm, trung tính, dương}, theo mô hình Circumplex của Russell.
   - Tác giả viết là tạo cách chia theo người nói cho mọi bộ, bằng ba cách: lấy cách chia có sẵn, tự dựng, hoặc chỉ chia 10% test và 10% validation khi bộ không có thông tin người nói (tr. 1–2). Với cách thứ ba, việc tách người nói không được bảo đảm. Không cân bằng lại mẫu.
   - Fine-tune kiểu round-robin: mỗi bước lấy một batch từ từng bộ, nên mỗi bộ đóng góp như nhau.
2. **Chọn model nền (§4.1).** 6 Transformer (XLS-R 300M và 1B, Whisper Medium và Large-v3, HuBERT Large và XLarge), mỗi model gắn một lớp tuyến tính 6 lớp, fine-tune round-robin trên 26 bộ của EmoSet. HuBERT Large đạt UA trung bình cao nhất trên 8 bộ thường dùng (62,7, Bảng 1).
3. **Mở rộng khối (Backbone Block Expansion, BBE, §3.2)**, mượn từ LLaMA Pro:
   - nhân đôi mỗi tầng encoder **cùng trọng số của nó**, chèn bản sao ngay sau tầng gốc (24 → 48 tầng);
   - cuối mỗi tầng bản sao có một lớp tuyến tính khởi tạo bằng 0 (Zero Linear Layer) và skip connection, nên lúc đầu model mở rộng cho đầu ra giống hệt model gốc;
   - tầng gốc và CNN đóng băng; chỉ tầng bản sao và đầu phân loại được train trên bộ đích [1, Hình 2].

| Thành phần | Giá trị trong bài |
|---|---|
| Model nền | HuBERT Large, checkpoint hubert-large-ls960-ft, tức đã fine-tune cho nhận dạng lời nói (chú thích 5, tr. 2) |
| Tham số được train trên bộ đích | 336,68M (Bảng 2). Tổng số tham số: bài không nêu |
| Đầu vào | Sóng âm 16 kHz; riêng Whisper dùng log-Mel 80 hoặc 128 bin |
| Bước chọn model nền | AdamW (β1 = 0,9, β2 = 0,999), lr 1e-5, 3.000 bước, CNN đóng băng |
| Train trên bộ đích | Đường UA validation vẽ tới 10.000 bước [1, Hình 3]. Learning rate riêng của bước này: bài không nêu |
| Phần cứng | 1 RTX-3090 24 GB, tổng 313 giờ: 121 giờ chọn model nền, 87 giờ fine-tune EmoSet++, 17 giờ chấm HuBERT EmoSet++, 88 giờ giai đoạn hai (tr. 4) |
| Code, trọng số | Trọng số công khai trên Hugging Face |

#### Thí nghiệm và kết quả
- **Thí nghiệm 1, trong EmoSet (Bảng 1, tr. 3):** 8 bộ (EMO-DB, DEMoS, EmoFilm, EmotiW-2014, eNTERFACE, IEMOCAP, MELD, MES), chấm trên phần test chưa thấy. Metric UA (bài gọi là UAR), chọn vì không thiên vị lớp đông.
  - HuBERT Large 62,7; XLS-R 300M 57,1; HuBERT XLarge 56,0; Whisper Medium / Large-v3 42,0 / 41,4.
  - Thêm 5 bộ mới (83,7% EmoSet++): 64,9. Đủ EmoSet++: 69,7.
- **Thí nghiệm 2, 6 bộ ngoài EmoSet++ (Bảng 2, tr. 4):** AESI, ASVP-ESD, JL-Corpus, MLEnd, SyntAct, VIVAE. Bài không nói 6 bộ này có chia theo người nói hay không.

| Model (Bảng 2) | UA trung bình 6 bộ | Tham số được train |
|---|---|---|
| W2V2 Emotion (fine-tune trên MSP-Podcast) | 52,1 | 161,13M |
| W2V2 XLS-R | 54,7 | 311,49M |
| HuBERT Large LS960 | 63,3 | 311,49M |
| HuBERT Large EmoSet++ | 71,1 | 311,49M |
| ExHuBERT Large LS960 (mở rộng khối, không qua EmoSet++) | 61,3 | 336,68M |
| **ExHuBERT Large EmoSet++** | **74,2** | 336,68M |
| ExHuBERT Non-Frozen (mở băng tầng gốc) | 66,5 | 664,18M |
| ExHuBERT XLarge (nhân ba mỗi tầng) | 42,0 | 664,18M |

**Cái gì tạo ra kết quả, vì sao:**
- **Dữ liệu cảm xúc đóng góp nhiều nhất:** +7,8 trên 6 bộ ngoài (63,3 → 71,1) và +7,0 trên 8 bộ trong (62,7 → 69,7). EmoFilm và MES ngừng tăng sau 5 bộ mới đầu tiên (tr. 3).
- **Mở rộng khối chỉ giúp khi model nền đã học cảm xúc:** +3,1 (71,1 → 74,2). Áp lên HuBERT gốc thì giảm 2,0 (63,3 → 61,3). Tác giả kết luận mở rộng khối có ích khi khoảng cách miền giữa nguồn và đích nhỏ (tr. 4).
- **+3,1 phần lớn nhờ SyntAct** (giọng tổng hợp): 84,6 → 93,0. Bỏ SyntAct thì trung bình 5 bộ còn lại chỉ tăng từ 68,3 lên 70,4 (+2,1); MLEnd còn giảm (81,4 → 80,0). Với SyntAct, fine-tune cảm xúc làm giảm điểm (93,7 → 84,6); tác giả *đặt giả thuyết* tri thức pretrain bị ghi đè sớm nếu không có mở rộng khối (tr. 3–4), không có thí nghiệm kiểm.
- **Giữ tầng gốc đóng băng là cần thiết:** mở băng thì thấp hơn cả fine-tune thường (66,5); nhân ba tầng bị overfit nặng (42,0).
- Fine-tune trên EmoSet++ còn giúp hội tụ nhanh hơn trên cả 6 bộ [1, Hình 3].

#### Điểm mạnh
- Bộ nhiều ngữ liệu lớn nhất có model công khai lúc đó (37 bộ, 15 ngôn ngữ).
- Ablation tách được đóng góp của dữ liệu và của kiến trúc (LS960 hay EmoSet++, có hay không mở rộng khối), cùng hai biến thể đóng băng và số bản sao.
- Khởi tạo bằng 0 làm model mở rộng bắt đầu đúng từ model gốc, nên fine-tune ổn định. Cách này rẻ và dùng lại được.
- Gộp nhãn theo Circumplex là cách thực tế để trộn các bộ có bộ nhãn khác nhau.

#### Điểm yếu / giới hạn
- **1 lần chạy, không có độ lệch chuẩn.** Mức +2–3 điểm của mở rộng khối chưa chắc vượt nhiễu.
- **So sánh chưa cân về dung lượng.** Mở rộng khối thêm khoảng 25M tham số được train (311,49M → 336,68M). Bài không có đối chứng cùng số tham số như LoRA hay adapter.
- **Baseline chưa cân.** HuBERT dùng bản đã fine-tune nhận dạng lời nói. Whisper được train cùng cấu hình (3.000 bước, lr 1e-5), có thể chưa được tune. Kết quả Whisper kém nhất ở đây ngược với EmoBox [11] và SAILER [5].
- **6 bộ "chưa thấy" khá đặc biệt:** SyntAct là giọng tổng hợp, VIVAE là âm thanh không lời, MLEnd là bộ đọc số. Cách chia 6 bộ không được mô tả.
- **Gộp 6 ô làm mất các lớp rời rạc.** Muốn dùng cho bài toán 4 lớp thì phải ánh xạ lại.
- **Kết quả trên ngôn ngữ thanh điệu lẫn lộn: 2 tăng, 1 đứng yên, 1 giảm.** EmoSet++ không có tiếng Việt; ngôn ngữ thanh điệu chỉ có các bộ tiếng Quan Thoại và tiếng Miến Điện. So với HuBERT fine-tune trên EmoSet (26 bộ), bản fine-tune trên EmoSet++: BES (Miến Điện) 52,5 → 41,2 (giảm); MES 67,5 → 67,5 (đứng yên); CASIA 46,8 → 49,8 (tăng); CVE 66,5 → 75,5 (tăng) [1, supp-mat, Bảng 1].
- Số trong văn bản và trong bảng lệch nhau một chỗ: Whisper Large-v3 ghi 41,1 ở tr. 2 nhưng 41,4 ở Bảng 1.
- Tác giả tự nêu: fine-tune và triển khai tốn tài nguyên (tr. 4).

#### Take-away và hướng phát triển
- Fine-tune trung gian trên dữ liệu cảm xúc đáng giá hơn tăng kích thước model: HuBERT XLarge thua HuBERT Large (56,0 so với 62,7, Bảng 1).
- Khi chuyển sang bộ nhỏ: giữ tầng gốc đóng băng, chỉ train phần mới, khởi tạo phần mới bằng 0.
- **Tác giả đề xuất (tr. 4):** thêm MSP-Podcast vào EmoSet++; dự đoán liên tục arousal, valence, dominance.
- **Còn mở:** ngôn ngữ có thanh điệu (kết quả lẫn lộn trên 4 bộ thanh điệu ở trên); so với LoRA hay adapter ở cùng số tham số; ảnh hưởng của việc một người nói chiếm phần lớn bộ đích.

#### Liên hệ với ViSEC và với nhóm
- **Hợp với ViSEC ở điểm nào:** ViSEC nhỏ (3,18 giờ), đúng tình huống bài nhắm tới. ExHuBERT đã học cảm xúc trên 15 ngôn ngữ, có cả tiếng Quan Thoại, và có trọng số công khai.
- **Không hợp ở điểm nào:** đầu ra 6 ô không có lớp "vui" và "trung tính" riêng theo nghĩa của ViSEC; bài không thử ngôn ngữ nào giống tiếng Việt; trên 4 bộ thanh điệu, thêm dữ liệu EmoSet++ cho kết quả lẫn lộn (2 tăng, 1 đứng yên, 1 giảm).
- **Nhóm đã làm (→ 2.2, 3a.2):** chạy bốn cách dùng, tăng dần mức thích nghi: zero-shot 0,387 → hiệu chỉnh không nhãn 0,424 → embedding + LogisticRegression 0,545 → fine-tune 24 tầng mở rộng, giữ 24 tầng gốc 0,595 ± 0,058 (UA trung bình fold). Bước cuối áp dụng đúng công thức của bài; nhóm không có nhánh fine-tune thường hay mở băng để so, nên chưa kiểm lại được kết luận "mở rộng khối tốt hơn" của bài.
- **Nhóm thấy thêm điều bài không đo:**
  - Zero-shot đoán 61% số câu là giận; 81,7% câu bị xem là kích động cao, trong khi thực tế là 51,0% (→ 3a.2). Sau fine-tune còn 49,6% (→ 3a.4).
  - Dò theo tầng: tầng giữa (cặp 9–14) tốt nhất, các tầng cuối giảm dần (→ 3a.2). Bài không phân tích theo tầng.
  - Model đã fine-tune tự tin quá mức (ECE 0,178, → 4.1), và sai rất tự tin trên ghi âm thật (→ 3b.6). Bài không đo độ tin cậy. Nhóm áp dụng hiệu chỉnh nhiệt độ [24]: ECE 0,178 → 0,090 (→ 4.6).
  - Phải chạy fp32; chạy fp16 thì loss thành NaN ngay epoch 1 (→ 3a.2).
- **Bằng chứng ngược chiều với lựa chọn của bài:** ở 3 seed, wav2vec2-base tiếng Việt (95M) nhỉnh hơn ExHuBERT ở cả 3 seed (+0,030 / +0,018 / +0,000 UA gộp, → 4.5), dù ExHuBERT lớn hơn khoảng 7 lần và đã học cảm xúc. Hai bên train khác số epoch (9 so với 4), nên chỉ nói được là "không kém". Kết quả này hợp với take-away của chính bài: dữ liệu đúng miền (ở đây là đúng ngôn ngữ) quan trọng hơn cỡ model.
- **Hướng mở cho nhóm (→ 1.7):** train nhiều bộ có tiếng Việt (ý tưởng 3); adapter nhẹ khởi tạo bằng 0 thay cho 24 tầng bản sao (ý tưởng 6).

### [2] EmotionThinker: suy luận cảm xúc bằng RL, có tăng cường ngữ điệu

*Đã đọc toàn văn bản arXiv v2 (27 trang, kể cả phụ lục A–F).*

#### Bài toán, động lực và khoảng trống
- **Bài toán:** LLM giọng nói (SpeechLLM) vẫn coi SER là phân loại nhãn rời rạc, nên không giải thích được "vì sao" chọn nhãn đó. Khả năng suy luận của LLM bị bỏ phí (tr. 1).
- **Ba khoảng trống tác giả nêu (tr. 2):**
  - thiếu dữ liệu có chú thích âm học chi tiết để dạy suy luận;
  - SpeechLLM nghe ngữ điệu (trọng âm, ngữ điệu, cao độ) yếu;
  - thưởng theo luật (chỉ chấm đáp án đúng hay sai) không kiểm soát được chất lượng lập luận, nên model có thể đúng nhãn nhưng lý lẽ sai.
- **Bối cảnh (tr. 3):** các model mô tả cảm xúc bằng câu (captioning) chỉ mô tả bề mặt, thiếu liên kết nhân quả giữa đặc trưng âm học và cảm xúc. RL kiểu DeepSeek-R1 đã thành công với model ảnh–ngôn ngữ nhưng còn ít được thử trong tiếng nói.

#### Phương pháp chi tiết
Ba giai đoạn, xây trên Qwen2.5-Omni-7B:
1. **Bộ dữ liệu lập luận EmotionCoT-35K (§3.1, tr. 4; phụ lục B, tr. 16–18).**
   - 35.000 cặp tiếng nói – lập luận, khoảng 200 giờ, 9 nhãn (Neutral, Happy, Sad, Angry, Contempt/Disgust, Confused, Whisper, Surprise, Fear), lấy từ IEMOCAP, MELD, Expresso, MEAD, EARS.
   - Chú thích tự động: cao độ và năng lượng tính bằng xử lý tín hiệu trên khung ngắn; tốc độ nói từ forced alignment mức âm vị; trọng âm từ WhiStress (Whisper đóng băng + đầu dự đoán); đường ngữ điệu làm mượt bằng Savitzky–Golay rồi xếp thành kiểu (expressive / flat) và mẫu (lên, xuống, lên–xuống, xuống–lên); giới tính và nhóm tuổi từ bộ phân loại trên wav2vec 2.0.
   - GPT-4o nhận các thuộc tính này và sinh câu trả lời gồm hai phần: lập luận trong thẻ think, đáp án trong thẻ answer. **Prompt có chứa nhãn đúng**, chỉ kèm câu "hãy giả sử bạn không biết nhãn" [2, Hình 2, tr. 3; Hình 5, tr. 18].
2. **SFT tập trung vào ngữ điệu → EmotionThinker-Base (§3.2; phụ lục C, tr. 17–18).** Khoảng 500 giờ gồm:
   - (i) Stress-17K (nhận biết trọng âm từ);
   - (ii) hỏi–đáp mức cao độ, năng lượng, tốc độ, ngữ điệu trên GigaSpeech, nhãn lấy từ cùng pipeline;
   - (iii) augmentation so sánh: cùng một câu được đổi cao độ, năng lượng, tốc độ rồi nối lại, model phải đoán thứ tự (ví dụ thấp → cao → trung bình);
   - (iv) 5.000 mẫu lập luận để khởi động.
   - Stage I: train toàn bộ audio encoder, adapter và LLM, trộn thêm 20% dữ liệu chỉ văn bản và 20% dữ liệu ASR (LibriSpeech, GigaSpeech), 1 epoch, lr 1e-5. Stage II: LoRA chỉ trên LLM, 5.000 mẫu lập luận, 2 epoch, lr 1e-5.
3. **RL bằng GRPO-PTR (§3.3, tr. 5–6).** Thưởng tổng R = α_f·R_f + α_o·R_o + α_t·τ·R_t:

| Thành phần | Cách tính |
|---|---|
| R_f (định dạng) | 1 nếu đúng khuôn hai thẻ think và answer, ngược lại 0 |
| R_o (đáp án) | 1 nếu nhãn đoán đúng, ngược lại 0 |
| R_t (lập luận) | Reward model Qwen2.5-Omni-3B, fine-tune trên 101.400 bộ (prompt, lập luận, điểm). Chấm 4 tiêu chí (bám sự thật, chất lượng diễn giải, độ đầy đủ, độ trôi chảy), mỗi tiêu chí 1–5, chuẩn hoá rồi cộng có trọng số. Dữ liệu: 20.000 lập luận "vàng" (điểm 5) cộng các biến thể GPT-4o cố ý viết kém theo điểm gán ngẫu nhiên (phụ lục D, tr. 19) |
| τ (trọng số tin cậy) | Trong mỗi nhóm câu trả lời: τ = 1 nếu R_t trung bình của nhóm đúng ≥ nhóm sai; ngược lại τ = exp(hiệu hai trung bình), tức giảm ảnh hưởng của R_t |
| Đưa vào dần (progressive) | Ban đầu chỉ dùng R_o + R_f, đến khi accuracy ổn định ở một mức (ví dụ 50%) mới bật R_t |

- Siêu tham số RL (tr. 7): 3.000 bước, hệ số KL 0,04, lr 1e-6, K = 8 câu trả lời mẫu cho mỗi đầu vào, trọng số đáp án / định dạng / lập luận = 1,0 / 0,3 / 0,5. Phần cứng và thời gian train: bài không nêu.

#### Thí nghiệm và kết quả
- **Dữ liệu và cách chia (tr. 6):** RL trên 30.000 mẫu của EmotionCoT-35K. Chấm trên tập test của IEMOCAP và MELD, và zero-shot trên RAVDESS, SAVEE (đều tiếng Anh). Bài không mô tả cách chia IEMOCAP, MELD và không nói có tách người nói hay không; hai bộ này có trong dữ liệu train (tr. 4).
- **Metric:** SER đo bằng "unweighted accuracy" (tr. 7). Chất lượng lập luận do GPT-4o chấm 1–5 theo 4 tiêu chí. Thêm 4 người chấm trên 100 câu trả lời, tức 20 câu cho mỗi model trong 5 model (tr. 8, Bảng 3).
- **Baseline:** 13 SpeechLLM và OmniLLM tổng quát, 3 SpeechLLM chuyên cảm xúc (BLSP-Emo, SECap, OSUM-EChat).

| Model (Bảng 2, tr. 7) | IEMOCAP | MELD | RAVDESS | SAVEE | Avg | Lập luận (1–5) |
|---|---|---|---|---|---|---|
| Qwen-Audio-Chat | 38,80 | 55,70 | 70,11 | 71,53 | 54,86 | 2,31 |
| Kimi-Audio | 57,72 | 59,13 | 61,07 | 55,21 | 58,83 | 2,72 |
| BLSP-Emo | 76,00 | 57,30 | 72,00 | 63,73 | 65,41 | 2,73 |
| Qwen2.5-Omni-7B | 45,70 | 54,64 | 64,77 | 52,49 | 50,83 | 2,87 |
| **EmotionThinker** | **77,68** | **59,71** | 71,56 | **73,96** | **68,89** | **3,98** |

- Cột Avg đo trên "overall test dataset" (chú thích Bảng 4), không bằng trung bình cộng 4 bộ (70,73 với EmotionThinker).
- Người chấm: EmotionThinker 4,4, Qwen2.5-Omni 3,5 điểm trung bình (Bảng 3).

| Ablation (Bảng 4, tr. 8), cùng dữ liệu | Accuracy SER | Điểm lập luận |
|---|---|---|
| Qwen2.5-Omni-7B | 50,83 | 2,87 |
| EmotionThinker-Base (sau SFT ngữ điệu) | 52,63 | 3,41 |
| V1: SFT trên dữ liệu lập luận | 53,91 | 3,78 |
| V2: GRPO, chỉ thưởng theo luật | 62,91 | 3,45 |
| V3: GRPO-PTR, reward model chưa train | 66,67 | 3,36 |
| V4: GRPO-PTR, bỏ τ | 67,71 | 3,74 |
| V5: GRPO-PTR, không đưa vào dần | 62,80 | 3,76 |
| V6: GRPO-PTR đầy đủ | 68,89 | 3,98 |

| Nhận biết ngữ điệu (Bảng 5, tr. 9), accuracy % | Cao độ | Tốc độ | Năng lượng | Ngữ điệu | Trọng âm |
|---|---|---|---|---|---|
| Qwen2.5-Omni-7B | 25,71 | 29,94 | 27,67 | 25,83 | 30,24 |
| EmotionThinker-Base | 75,11 | 68,70 | 69,42 | 60,25 | 71,50 |

**Cái gì tạo ra kết quả, vì sao:**
- **RL thưởng đáp án đúng đóng góp nhiều nhất:** 62,91 so với 53,91 khi SFT trên cùng dữ liệu (+9,0), và +10,3 so với EmotionThinker-Base. Tức là tối ưu thẳng theo nhãn.
- **Thưởng lập luận thêm +6,0** (62,91 → 68,89). Trong đó đưa vào dần là quan trọng nhất: bật mọi thưởng cùng lúc thì chỉ còn 62,80, gần như mất hết mức tăng. Reward model chưa train còn 66,67; bỏ τ còn 67,71 (-1,2).
- **SFT ngữ điệu nâng khả năng nghe ngữ điệu rất mạnh** (cao độ 25,71 → 75,11) **nhưng accuracy cảm xúc chỉ tăng 1,8** (50,83 → 52,63). Mức +1,8 này là tác dụng gộp: EmotionThinker-Base còn được train trên 5.000 mẫu lập luận EmotionCoT để khởi động (tr. 4) cùng dữ liệu văn bản và ASR (phụ lục C), không riêng SFT ngữ điệu. Dù vậy, nghe được ngữ điệu tốt hơn nhiều mà accuracy chỉ nhích ít. Tóm tắt của bài thì viết rằng tăng cường ngữ điệu cải thiện việc hiểu cảm xúc.
- Số mẫu K từ 4 đến 16 gần như không đổi kết quả (Bảng 6: Avg 67,06–67,66). Tăng trọng số lập luận lên α_t = 1,0 làm Avg giảm còn 65,52 (Bảng 7, tr. 9).

#### Điểm mạnh
- Một trong những bài đầu đưa RL kiểu R1 vào SER, có thưởng cho quá trình lập luận và cơ chế chống "đúng nhãn nhưng lý lẽ sai" (τ).
- **Đo định lượng được** rằng một SpeechLLM (Qwen2.5-Omni-7B) nghe ngữ điệu kém: khoảng 26–30% đúng cho từng thuộc tính (Bảng 5). Có một công thức SFT cụ thể để cải thiện.
- Pipeline chú thích ngữ điệu tự động dùng lại được: cao độ, năng lượng, tốc độ, đường ngữ điệu đều tính bằng xử lý tín hiệu.
- Ablation đủ cho từng thành phần của RL; so với 16 model; công bố code và model.

#### Điểm yếu / giới hạn
- **So sánh không cân bằng.** IEMOCAP và MELD có trong dữ liệu train (tr. 4), trong khi phần lớn baseline chạy zero-shot. Chỉ RAVDESS và SAVEE là zero-shot với mọi model: trên RAVDESS, EmotionThinker thua BLSP-Emo (71,56 so với 72,00); trên SAVEE hơn model kế tiếp (Qwen-Audio-Chat, 71,53) 2,4 điểm. So với các model tổng quát, khoảng cách lớn nhất nằm ở bộ có trong train (IEMOCAP: 77,68 so với Kimi-Audio 57,72); trên hai bộ zero-shot nó chỉ còn khoảng 0–2 điểm so với model tốt nhất kế tiếp.
- **Lập luận được sinh khi GPT-4o đã biết nhãn đúng**, nên thực chất là hợp lý hoá ngược từ nhãn. **GPT-4o vừa tạo dữ liệu vừa chấm điểm lập luận**, với rubric gần giống rubric dùng train reward model (phụ lục D, E).
- **Biến động giữa các lần chạy ngang mức tăng của ablation.** Bảng 6 với K = 8 (cấu hình mặc định) cho Avg 67,35, bảng chính ghi 68,89. Chênh khoảng 1,5 điểm, lớn hơn đóng góp của τ (1,2). Không có nhiều seed hay độ lệch chuẩn.
- **Mọi biến thể V1–V6 đều xây trên model đã SFT ngữ điệu**, không có bản bỏ bước này, nên không biết ngữ điệu giúp model cuối bao nhiêu.
- **Thí nghiệm ngữ điệu là trong miền:** nhãn ngữ điệu đến từ chính pipeline tự động, không báo số lớp của từng thuộc tính (không biết mức đoán bừa). Phụ lục nói pipeline đáng tin trên tiếng Anh và tiếng Quan Thoại nhưng không đưa số (tr. 16).
- Người chấm ít (20 câu mỗi model), không báo độ đồng thuận giữa người chấm. Không có mục Limitations.
- Bảng và văn bản lệch nhau: Bảng 4 ghi V5 là "w-progressive", văn bản gọi là "w/o-progressive"; văn bản gọi Bảng 6 là "Table 7" (tr. 9).

#### Take-away và hướng phát triển
- "LLM giọng nói nghe ngữ điệu kém" là điều đo được, ít nhất với Qwen2.5-Omni-7B. Có thể dạy ngữ điệu bằng tác vụ phụ rẻ: hỏi mức cao độ/năng lượng/tốc độ và so sánh thứ tự.
- Với SER, RL chỉ thưởng đáp án đã tăng accuracy nhiều hơn SFT trên cùng dữ liệu.
- Thưởng mềm do model chấm phải được đưa vào dần và kiểm tra khớp với đáp án (τ).
- **Tác giả:** không có mục hướng phát triển riêng; kết luận chỉ nói hướng tới suy luận đa phương thức có thể giải thích.
- **Còn mở:** chấm lập luận độc lập với GPT-4o, ví dụ so khẳng định về ngữ điệu trong lời giải thích với F0 và năng lượng đo thật; suy luận cảm xúc cho ngôn ngữ có thanh điệu; đánh giá theo người nói.

#### Liên hệ với ViSEC và với nhóm
- **Không train lại được:** cần SFT model 7B trên khoảng 500 giờ, 3.000 bước GRPO với K = 8, và GPT-4o để sinh dữ liệu. WhiStress và các bộ chấm đều cho tiếng Anh. Chỉ có thể chạy zero-shot nếu lượng tử hoá 4-bit; nhóm chưa kiểm là chạy được.
- **Với tiếng Việt, câu hỏi "nghe ngữ điệu" khó hơn:** cao độ vừa mang thanh điệu vừa mang cảm xúc. Nhãn "cao độ cao" tính trên câu sẽ phản ánh cả người nói (speaker 0 là nữ, chiếm 42% câu) lẫn thanh điệu, nên phải chuẩn hoá theo người nói trước.
- **Nhóm đã lấy gì:**
  - Bài học "nghe được ngữ điệu chưa chắc giúp nhận cảm xúc" (+1,8, là tác dụng gộp của SFT ngữ điệu, mẫu lập luận khởi động và dữ liệu văn bản, ASR). Vì vậy nhóm không giả định nhánh cao độ sẽ giúp mà đo trực tiếp: nhánh cao độ trên ExHuBERT chênh -0,003 đến +0,005 UA gộp, KTC đều chứa 0 (→ 3a.5). Đây là phép đo độc lập với [2]: Bảng 4 của [2] không có biến thể bỏ SFT ngữ điệu, nên không có số nào của bài để so trực tiếp.
  - Bài học về đánh giá: mức tăng nhỏ hơn độ dao động giữa các lần chạy thì chưa kết luận được. Nhóm chạy lại các so sánh chính với 3 seed và quy tắc viết trước (→ 4.5).
  - App vẽ đường F0 thật cạnh đường xác suất cảm xúc (→ 3b.1). Đây là dạng rất thô của "giải thích dựa trên ngữ điệu", không sinh lời giải thích.
- **Hướng mở cho nhóm (→ 1.7):** tác vụ phụ về ngữ điệu không cần LLM (ý tưởng 4); kiểm chứng lập luận của SpeechLLM trên tiếng Việt bằng số đo thật (ý tưởng 5).

### [3] Emo-DNA: tách và căn chỉnh đặc trưng cảm xúc khi chuyển bộ dữ liệu

*Đã đọc toàn văn bản arXiv v1 (10 trang; bản tác giả có ghi định dạng trích dẫn ACM MM 2023, chưa đối chiếu bản ACM DL).*

#### Bài toán, động lực và khoảng trống
- **Bài toán:** train trên một bộ có nhãn (nguồn), chạy trên một bộ khác không có nhãn (đích). Hai bộ khác nhau về ngôn ngữ, văn hoá, người nói, nội dung và quy mô (tr. 1). Đây là thích nghi miền không giám sát (UDA).
- **Động lực:** các cách UDA chính (căn chỉnh bằng độ đo phân kỳ như MMD, MK-MMD; học đối kháng như DANN) chỉ kéo phân bố toàn cục của nguồn và đích lại gần nhau (tr. 1–2).
- **Khoảng trống, hai lỗi tác giả đặt tên (tr. 2):**
  - **Căn chỉnh nhầm:** đặc trưng cảm xúc và đặc trưng bộ dữ liệu (ngôn ngữ, người nói) lẫn vào nhau, nên kéo hai phân bố lại gần cũng kéo luôn phần không liên quan cảm xúc.
  - **Lẫn lớp:** căn chỉnh toàn cục không giữ đúng lớp, nên đặc trưng "kích động cao" ở đích có thể bị kéo về phía "kích động thấp" ở nguồn.
  - Theo tác giả, đây là bài đầu tiên coi hai lỗi này là yếu tố chính giới hạn SER khác bộ dữ liệu.

#### Phương pháp chi tiết
- **Đầu vào:** 40 hệ số MFCC (librosa). Không dùng model pretrain (tr. 5).
- **Kiến trúc (tr. 4, 6):** backbone 3 khối CNN 1D (kernel 3, 64 kênh, BN, ReLU, dropout 0,1, max-pool), dùng chung. Encoder cảm xúc là TCN 5 khối residual (kernel 2, thay weight norm bằng batch norm). Encoder bộ dữ liệu là Bi-LSTM 64 đơn vị ẩn.
- **Bốn loss, tổng không trọng số (Eq. 12):**

| Loss | Tính trên | Vai trò |
|---|---|---|
| L_emotion (cross-entropy, Eq. 2) | Đặc trưng cảm xúc của nguồn | Học cảm xúc |
| L_corpus (cross-entropy nhị phân, Eq. 3) | Đặc trưng bộ dữ liệu của cả nguồn và đích | Học "câu này thuộc bộ nào" |
| L_decouple (contrastive, Eq. 4–5) | 4 prototype mỗi mini-batch: cảm xúc nguồn, cảm xúc đích, bộ dữ liệu nguồn, bộ dữ liệu đích (trung bình sau projection head, chuẩn hoá ℓ2) | Kéo prototype cảm xúc của nguồn và đích lại gần, đẩy chúng xa prototype bộ dữ liệu |
| L_align = MK-MMD + α1·SCL (Eq. 8–11) | Đặc trưng cảm xúc của nguồn và của đích có nhãn giả | Căn chỉnh mức toàn bộ (MK-MMD) và mức lớp (supervised contrastive) |

- **Nhãn giả có ngưỡng thích nghi (Eq. 6–7, tr. 4):** ngưỡng τ_t là trung bình trượt (EMA) của độ tự tin trung bình trên đích, bắt đầu bằng 1/số lớp và tăng dần khi model tự tin hơn. Chỉ giữ mẫu đích có xác suất cao nhất ≥ τ_t. Hệ số EMA λ: bài không nêu giá trị.
- **Siêu tham số (tr. 6):** nhiệt độ τ_p = τ_s = 0,01; α1 = 0,1; RAdam, lr 1e-3, batch 64; mỗi thí nghiệm chạy 3 lần. Baseline UDA chung dùng cùng đầu vào và cùng encoder; baseline SER chạy theo cài đặt gốc. Phần cứng: bài không nêu.

#### Thí nghiệm và kết quả
- **Dữ liệu (tr. 5–6):** 6 bộ: CASIA (Trung), EMODB (Đức), EMOVO (Ý), IEMOCAP, RAVDESS, SAVEE (Anh), ghép thành 30 cặp nguồn → đích.
- **Tác vụ:** không phân loại nhiều cảm xúc. Nhãn được quy về hai bài toán nhị phân theo Geneva Emotion Wheel (Bảng 1, tr. 5):
  - kích động: thấp = boredom, calm, neutral, sad; cao = anger, disgust, fear, happiness, surprise;
  - valence: âm = anger, boredom, disgust, fear, sad; dương = calm, happiness, neutral, surprise.
- **Cách chia (Task setup, tr. 6):** ví dụ cặp CASIA → EMODB: train bằng CASIA có nhãn và EMODB không nhãn, rồi **test trên chính EMODB**. Tức là transductive. Bài không nói cách chọn checkpoint khi đích không có nhãn.
- **Metric:** WAR và F1. Định nghĩa WAR ở tr. 6 mơ hồ ("dùng xác suất lớp để cân recall các lớp"), nên không so trực tiếp với UA.
- **Baseline:** UDA chung (DANN, DAN, JAN, CDAN, BSP) và UDA cho SER (CLSTM, ADDI, DIFL, CAAM).

| Trung bình 30 cặp (Bảng 2–3, tr. 6–7) | Kích động WAR | Kích động F1 | Valence WAR | Valence F1 |
|---|---|---|---|---|
| Không thích nghi (Source Only) | 60,0 ± 0,5 | 62,5 ± 1,4 | 52,1 ± 0,0 | 29,4 ± 0,3 |
| DANN | 61,0 | 69,2 | 52,5 | 47,8 |
| CDAN | 66,8 | 75,9 | 55,3 | 56,0 |
| CAAM (tốt nhất trong baseline SER, kích động) | 68,3 | 76,2 | 53,7 | 54,7 |
| **Emo-DNA** | **74,3 ± 0,3** | **79,9 ± 0,4** | **58,6 ± 0,2** | **57,5 ± 0,2** |

| Ablation (Bảng 4, tr. 7), kích động | WAR | F1 |
|---|---|---|
| V1: không thích nghi | 60,0 | 62,5 |
| V2: chỉ thêm encoder bộ dữ liệu | 60,6 | 66,0 |
| V3: bỏ L_decouple | 71,5 | 77,7 |
| V4: bỏ L_align | 64,4 | 69,8 |
| V5: bỏ toàn bộ phần tách đặc trưng | 65,1 | 72,1 |
| Đầy đủ | 74,3 | 79,9 |

**Cái gì tạo ra kết quả, vì sao:**
- **Căn chỉnh hai mức đóng góp chính:** bỏ đi (V4) thì kích động giảm 9,9 WAR. Contrastive tách đặc trưng thêm khoảng 2,8 (V3 71,5 → 74,3).
- **Ngưỡng nhãn giả là yếu tố quyết định trong phần căn chỉnh** (Bảng 6, tr. 8): không ngưỡng 63,3; ngưỡng cố định 0,9 là 67,5; ngưỡng thích nghi 74,3 WAR kích động. Bỏ ngưỡng còn thấp hơn bỏ hẳn loss căn chỉnh theo lớp (63,3 so với 64,8), dù F1 cao hơn (72,0 so với 70,5); bài cho là nhãn giả nhiễu làm lẫn lớp nặng hơn.
- SCL cắm vào UDA khác giúp DANN, DAN, JAN nhưng làm CDAN và BSP giảm ở kích động (Bảng 5, tr. 8); bài cho là SCL xung đột với các cách vốn đã nhắm vào phân biệt lớp.
- [3, Hình 3] (UMAP, CASIA → EMODB): bỏ phần tách thì các cụm cảm xúc vẫn trộn vào nhau.

#### Điểm mạnh
- Đặt tên rõ hai lỗi và thiết kế một thành phần cho mỗi lỗi; ablation tách bạch từng thành phần.
- **Chạy 3 lần, có độ lệch chuẩn** – điều hiếm trong 5 bài.
- Baseline cân bằng một phần: các baseline UDA chung (DANN, DAN, JAN, CDAN, BSP) dùng cùng đầu vào và cùng encoder; các baseline UDA cho SER (CLSTM, ADDI, DIFL, CAAM) được chạy lại theo cài đặt gốc của từng bài (tr. 6).
- Model nhỏ (CNN + TCN + Bi-LSTM trên MFCC); có code.

#### Điểm yếu / giới hạn
- **Chỉ kích động và valence nhị phân.** Tác giả tự nêu: quy cảm xúc về chiều là cách xấp xỉ thô (tr. 8). Chưa biết có giữ được khi phân loại 4 lớp.
- **Chỉ MFCC, không model pretrain.** Baseline "không thích nghi" yếu (60,0), nên mức tăng dễ đạt; chưa biết có giữ được khi đầu vào đã mạnh (đặc trưng pretrain) hay không.
- **Transductive, không nói cách chọn checkpoint** khi đích không nhãn. Nếu chọn theo kết quả test của đích thì số báo cáo lạc quan.
- Valence khó hơn nhiều: mọi phương pháp ở khoảng 52–59 WAR. F1 valence 29,4 của baseline cho thấy model gần như chỉ đoán một lớp, nên một phần mức tăng F1 đến từ việc hết đoán dồn.
- Số lệch nhỏ: valence của ngưỡng thích nghi ghi 58,5 ở Bảng 6 nhưng 58,6 ở Bảng 2–4.
- Ngôn ngữ thanh điệu chỉ có CASIA; tiếng Trung chỉ là đích trong 5/30 cặp.

#### Take-away và hướng phát triển
- Khi chuyển bộ dữ liệu hay ngôn ngữ, kéo phân bố toàn cục lại gần là chưa đủ: cần tách thông tin bộ dữ liệu (ngôn ngữ, người nói, cách thu) ra trước, và căn chỉnh theo lớp.
- Nhãn giả cần ngưỡng tăng dần.
- **Tác giả đề xuất (tr. 8):** thêm modality khác; giảm sai lệch khi quy nhãn rời rạc về chiều.
- **Còn mở:** dùng đặc trưng model pretrain thay MFCC; phân loại nhiều lớp; ngôn ngữ thanh điệu; cách chọn model không dùng nhãn đích.

#### Liên hệ với ViSEC và với nhóm
- **Hợp với ViSEC ở điểm nào:**
  - Lỗi zero-shot của ExHuBERT là lệch kích động ở mức toàn bộ dữ liệu (81,7% câu bị xem là kích động cao, thực tế 51,0%, → 3a.2). Đây đúng loại lệch mà căn chỉnh mức toàn bộ nhắm tới.
  - Ý "tách đặc trưng không liên quan cảm xúc" hợp với vấn đề người nói của ViSEC: speaker 0 chiếm 42% câu và 58% câu angry (→ 0.2).
- **Không hợp ở điểm nào:** ở ViSEC, cảm xúc gắn chặt với người nói: 75/147 người nói chỉ có 1–2 cảm xúc (→ 0.2). Nên "xoá thông tin người nói" có thể xoá luôn thông tin cảm xúc. Dữ liệu của nhóm đã cho thấy điều này: trừ độ lệch theo từng người nói làm UA giảm (0,382, → 3a.2), chuẩn hoá đặc trưng theo người nói kém trung bình xác suất -0,072 / -0,070 / -0,070 (→ 4.5).
- **Nhóm đã làm (→ 3a.2):** trừ độ lệch trung bình trên đầu ra ExHuBERT zero-shot, không cần nhãn. UA 0,387 → 0,424, UA kích động 0,579 → 0,614. Cách này trừ độ lệch trung bình trên đầu ra, gần với hiệu chỉnh tiên nghiệm lớp; khác bản chất với căn chỉnh phân bố đặc trưng của Emo-DNA (MK-MMD và SCL trên nhãn giả). Phương pháp chính của [3] chưa được thử (ý tưởng 1).
- **Hướng mở cho nhóm (→ 1.7):** tách đặc trưng người nói theo kiểu Emo-DNA, có kiểm soát để không xoá cảm xúc (ý tưởng 1).

### [4] PCM: ghép đường cao độ vào model pretrain bằng cross-attention

*Đã đọc toàn văn bản ISCA Archive (5 trang, tr. 4353–4357; "tr. 1" dưới đây là trang đầu, tr. 4353).*

#### Bài toán, động lực và khoảng trống
- **Bài toán:** SER theo chiều (valence, arousal, dominance) với model pretrain kiểu Transformer.
- **Động lực:** các tầng cao của wav2vec 2.0 và HuBERT mang ngữ cảnh tốt nhưng làm mờ thông tin âm học, nhất là cao độ (tr. 1). Nghiên cứu tâm lý học tiếng nói cho thấy hình dạng đường cao độ quan trọng hơn giá trị tuyệt đối.
- **Khoảng trống:** bài gốc ViSEC (Pitch-fusion [8]) nhúng cao độ bằng CNN, chỉ nhìn từng đoạn cục bộ nên có thể làm méo hình dạng chung của đường cao độ (tr. 1). Pitch-fusion cho thấy cao độ quan trọng với ngôn ngữ thanh điệu; PCM kiểm tra điều đó với ngôn ngữ **không** thanh điệu (Anh, Hàn) (tr. 2).

#### Phương pháp chi tiết
Bốn khối [4, Hình 1, tr. 2]:
1. **Model pretrain** wav2vec2-large-robust, **đóng băng**; đầu ra Transformer làm key và value (Eq. 1).
2. **Khối xử lý đường cao độ:** trích cao độ bằng Parselmouth (Praat); chuẩn hoá z-score (tuỳ biến thể) để bớt khác biệt giữa người nói và ngôn ngữ; nhúng hai bước P′ = W_align·P (đưa vector cao độ dài seq_len thành d chiều, Eq. 2) rồi Q = W_enc·P′ + b_enc (Eq. 3).
3. **Cross-attention:** Z = softmax(QKᵀ/√d_k)·V (Eq. 4). Cao độ "chọn" phần nào của đặc trưng tiếng nói cần chú ý, không đổi cấu trúc của đặc trưng đó.
4. **Hồi quy tuyến tính** từ Z ra 3 điểm V-A-D.

| Biến thể (§3.2) | Nhúng cao độ | Chuẩn hoá z-score |
|---|---|---|
| BM (mốc) | Không có nhánh cao độ | — |
| PCM-le-norm (model chính) | Tuyến tính | Có |
| PCM-le-noNorm | Tuyến tính | Không |
| PCM-cnn | CNN | Bài không nêu rõ |

- **Huấn luyện (§4.2, tr. 3):** batch 1, AdamW, lr 1e-5, loss MSE; 500 epoch với IEMOCAP, 100 với MVD, 10 với MSP-Podcast; mọi model khởi tạo cùng tham số ngẫu nhiên. Cách chọn epoch và phần cứng: bài không nêu.
- Eq. 2 ngầm định vector cao độ có độ dài cố định; bài không nói cắt hay đệm câu dài ngắn khác nhau, cũng không nói xử lý đoạn không có tiếng thế nào.

#### Thí nghiệm và kết quả
- **Dữ liệu (Bảng 1, tr. 3):**

| Bộ | Ngôn ngữ | Train / Val / Test | Cách chia | Chênh SD cao độ giữa valence cao và thấp |
|---|---|---|---|---|
| MSP-Podcast v1.11 | Anh | 84.030 / 19.815 / 30.647 | Chia sẵn, theo người nói | 4,56 |
| IEMOCAP | Anh | 5.766 / 2.103 / 2.170 | Session 1–3 / 4 / 5, theo người nói | 16,74 |
| MVD | Hàn | 8.000 / 1.000 / 1.000 | Lấy 10.000 câu từ 300 diễn viên, cân bằng theo 4 khoảng điểm; không nói có tách người nói | 16,01 |

- **Metric:** CCC cho từng chiều và trung bình. **Baseline:** BM, và số lấy từ bài khác (3 đội đầu Odyssey 2024 trên MSP-Podcast; Atmaja, Srinivasan trên IEMOCAP).

| CCC trung bình (Bảng 2, tr. 4) | MSP-Podcast | IEMOCAP | MVD, pretrain tiếng Anh | MVD, pretrain tiếng Hàn |
|---|---|---|---|---|
| Baseline tốt nhất từ bài khác | 0,533 (Goncalves.a) | 0,598 (Srinivasan.a) | — | — |
| BM (không cao độ) | 0,564 | 0,610 | 0,504 | 0,520 |
| PCM-le-noNorm | **0,571** | **0,646** | 0,535 | 0,541 |
| PCM-le-norm | 0,552 | 0,645 | 0,520 | **0,553** |
| PCM-cnn | 0,556 | 0,593 | **0,555** | 0,535 |

**Cái gì tạo ra kết quả, vì sao:**
- **Biến thể tốt nhất của mỗi bộ đều hơn BM:** IEMOCAP +0,036, MVD +0,051 (tiếng Anh) và +0,033 (tiếng Hàn), MSP-Podcast chỉ +0,007.
- **Nhưng không phải biến thể nào cũng hơn:** trên MSP-Podcast 2/3 biến thể thấp hơn BM (0,552; 0,556); trên IEMOCAP, PCM-cnn cũng thấp hơn (0,593). Trên MSP-Podcast, cao độ giúp chủ yếu ở valence (0,575 → 0,627) còn arousal không đổi (0,581).
- **Chuẩn hoá z-score là một tham số theo bộ:** hại trên MSP-Podcast (0,552 so với 0,571), gần như không đổi trên IEMOCAP (0,645 so với 0,646). Bài giải thích bằng chênh SD cao độ nhỏ ở MSP-Podcast (4,56 so với 16,74); đây là giả thuyết, chưa có thí nghiệm kiểm.
- **Khớp ngôn ngữ đổi cách nhúng tốt nhất:** model tiếng Anh chạy trên tiếng Hàn thì CNN tốt nhất (0,555); model tiếng Hàn thì tuyến tính có chuẩn hoá tốt nhất (0,553). Tác giả liên hệ với việc người học ngoại ngữ dựa vào biến thiên cục bộ (tr. 4) – suy diễn, không kiểm chứng. Kết quả CNN tốt với tiếng Trung, Thái, Việt là tác giả trích lại từ [8].

#### Điểm mạnh
- Đơn giản: một khối cao độ và một tầng cross-attention, model pretrain giữ đóng băng. Về nguyên tắc gắn được vào model khác (bài chỉ thử wav2vec2).
- Có thí nghiệm lệch ngôn ngữ giữa lúc pretrain và lúc train (Anh → Hàn so với Hàn → Hàn), ít bài SER làm.
- IEMOCAP và MSP-Podcast chia theo người nói. Có code.
- Báo đặc điểm cao độ của từng bộ (chênh SD), giúp giải thích vì sao kết quả khác nhau giữa các bộ.

#### Điểm yếu / giới hạn
- **1 lần chạy, không có độ lệch chuẩn;** nhiều chênh lệch chỉ 0,01–0,02 CCC.
- **Biến thể tốt nhất đổi theo từng bộ và được chọn khi đã nhìn kết quả test.** Kết luận về CNN hay tuyến tính dựa trên một cặp so sánh mỗi chiều (0,555 so với 0,535; 0,553 so với 0,535).
- Baseline từ bài khác không cùng thiết lập; BM mới là đối chứng đúng.
- Chi phí train lạ (batch 1, 500 epoch với IEMOCAP), không nói cách chọn epoch.
- Chỉ ngôn ngữ không thanh điệu (tác giả tự nêu phạm vi, tr. 4); MVD không rõ tách người nói.

#### Take-away và hướng phát triển
- Model pretrain đóng băng vẫn thiếu cao độ ở tầng cao; đưa F0 vào qua cross-attention có thể giúp, nhưng mức tăng phụ thuộc bộ dữ liệu.
- Chuẩn hoá cao độ nên được thử như một tham số, không bật mặc định.
- Model khác ngôn ngữ với dữ liệu thì nhúng CNN có vẻ tốt hơn; bằng chứng còn mỏng.
- **Tác giả đề xuất (tr. 4):** chạy trên nhiều ngôn ngữ hơn.
- **Còn mở:** tách phần cao độ do thanh điệu khỏi phần do cảm xúc; dùng cho phân loại cảm xúc thay vì chỉ hồi quy.

#### Liên hệ với ViSEC và với nhóm
- **Hợp với ViSEC ở điểm nào:** bài gốc ViSEC [8] báo nhánh cao độ tăng UA mạnh trên tiếng Việt (chia theo câu, mục 1.6). PCM cho cách gắn nhánh cao độ vào một model pretrain bất kỳ.
- **Không hợp ở điểm nào:** với tiếng Việt, đường cao độ thô chứa cả thanh điệu lẫn cảm xúc. PCM không nêu phạm vi chuẩn hoá (tr. 2); nhóm chọn theo câu, và z-score theo câu không tách được thanh điệu khỏi cảm xúc. Speaker 0 (nữ, giọng miền Nam) chiếm 42% câu, nên chuẩn hoá theo câu hay theo người nói cho kết quả khác nhau.
- **Nhóm đã làm (→ 3a.5):** nhánh cao độ kiểu PCM trên ExHuBERT (Praat qua Parselmouth [20], 10 ms), đổi đầu hồi quy thành phân loại 4 lớp, thử 3 biến thể. Chênh UA gộp so với ExHuBERT: tuyến tính, chuẩn hoá theo câu -0,003 [-0,013; +0,010]; CNN, theo câu -0,002 [-0,016; +0,013]; CNN, theo người nói +0,005 [-0,005; +0,023]. Cả ba KTC chứa 0.
  - Hai điểm khác PCM: PCM giữ wav2vec2 đóng băng và đưa thẳng đầu ra cross-attention Z vào lớp hồi quy (tr. 2); nhóm nối đầu ra này với vector gộp của ExHuBERT đã fine-tune rồi mới đưa vào bộ phân loại, nên model có đường tắt để bỏ qua F0.
  - Kết quả này giống MSP-Podcast trong PCM (mức tăng gần 0) hơn là IEMOCAP.
  - Dự đoán của PCM cho trường hợp lệch ngôn ngữ (ExHuBERT pretrain tiếng Anh) là CNN tốt hơn tuyến tính. Trên ViSEC hai bản theo câu gần như bằng nhau, nên chưa ủng hộ cũng chưa bác dự đoán này.
  - Giới hạn nhóm tự ghi: chưa kiểm nhánh có thật sự dùng F0 không (xáo trộn F0 lúc test), mới train 4 epoch (→ 3a.5).
- **Hướng mở cho nhóm (→ 1.7):** chuẩn hoá cao độ có biết thanh điệu, và lặp lại thí nghiệm khớp ngôn ngữ của PCM trên wav2vec2-vi (ý tưởng 2).

### [5] SAILER: hệ thống đơn giản đạt top đầu Interspeech 2025 SER Challenge

*Đã đọc toàn văn bản ISCA Archive (5 trang, tr. 4643–4647) và bài tổng kết challenge [7] (5 trang, tr. 4668–4672). Trong bảng xếp hạng của [7], đội có tên "SAIL".*

#### Bài toán, động lực và khoảng trống
- **Bài toán:** phân loại 8 cảm xúc trên giọng tự nhiên (podcast). Hai khó khăn chính (tr. 1): nhãn chủ quan, mỗi câu có ít nhất 5 người gán và họ thường không đồng ý; phân bố lớp rất lệch (neutral 29.243 câu train, fear và surprise mỗi lớp 1.120, Bảng 1).
- **Động lực:** ở Odyssey 2024 SER Challenge, đội nhất chỉ đạt Macro-F1 khoảng 0,35 cho 8 cảm xúc (tr. 1).
- **Khoảng trống (tr. 1):**
  - phần lớn hệ thống dùng nhãn cứng theo đa số phiếu, nên bỏ phí 15.932 câu train không có đa số (khoảng 19%);
  - tăng dữ liệu để xử lý lệch lớp ít được thử;
  - các đội dẫn đầu thường ensemble từ 5 model trở lên, khó tái lập.

#### Phương pháp chi tiết
- **Nhánh giọng nói (§2.1, §3.2):**
  - Whisper-large-v3: **đóng băng, chỉ train phần đầu ra**, dùng tầng cuối;
  - WavLM-large: fine-tune cùng phần đầu ra, lấy trung bình có trọng số mọi tầng;
  - phần đầu ra lấy từ PEFT-SER: 3 lớp conv 1D theo từng điểm (256 bộ lọc), trung bình theo thời gian, MLP 2 lớp. Tác giả dựa vào tài liệu khác để nói kiến trúc phần đầu ra ít ảnh hưởng (tr. 2), không tự thử.
- **Nhánh văn bản:** RoBERTa-large trên transcript, trung bình có trọng số các tầng rồi trung bình theo thời gian; nối với vector giọng nói, qua MLP 2 lớp [5, Hình 1]. Tập test không phát transcript [7, tr. 2]; bài không nói dùng ASR nào cho tập test.
- **Học phân bố nhãn (§2.2):** nhãn mỗi câu là phân bố phiếu (ví dụ angry 0,6 / disgust 0,2 / neutral 0,2), loss KL-divergence. Nhờ vậy dùng được cả câu không có đa số [5, Hình 2].
- **Hai cách tăng dữ liệu (§2.3; [5, Hình 3]):**
  - *bỏ bớt nhãn:* khi train, bỏ ngẫu nhiên 20% phiếu của mỗi câu, ưu tiên phiếu thuộc lớp đông;
  - *trộn audio:* với xác suất p_a, ghép một câu lớp đông với một câu lớp hiếm (lấy mẫu ngược với tần suất lớp); thứ tự ngẫu nhiên; giữa hai câu chèn khoảng lặng hoặc cho chồng nhau, dài 0–2 giây; nhãn là trung bình hai phân bố. Giá trị p_a: bài không nêu.
- **Lựa chọn kỹ thuật cho lớp hiếm (§2.4):** nhân phân bố nhãn với trọng số 1/tần suất lớp; thêm average precision của lớp hiếm (mAP lớp hiếm) làm metric validation; học thêm cảm xúc phụ và điểm arousal/valence/dominance.
- **Cài đặt (tr. 3):** lr 5e-4, 15 epoch, audio tối đa 15 giây, một seed cố định. Bản Whisper cần khoảng 12 GB GPU và khoảng 15 giờ GPU.
- **Ensemble 3 hệ (§4.4):** WavLM-large chỉ giọng nói; Whisper + văn bản + cảm xúc phụ; Whisper + văn bản + cảm xúc phụ + điểm thuộc tính.

#### Thí nghiệm và kết quả
- **Dữ liệu (Bảng 1, tr. 3; [7, tr. 2]):** MSP-Podcast v1.12. Train 84.260 câu (2.114 người nói), development 31.961 câu (714 người nói), test 3.200 câu (256 người nói, **cân bằng 400 câu mỗi lớp, nhãn giữ kín**). Các tập **chia theo người nói**.
- **Metric:** Macro-F1 (xếp hạng), accuracy, mAP lớp hiếm. Mỗi đội chỉ được nộp test 1 lần mỗi tuần [7, tr. 2], nên phần lớn bảng của bài là kết quả trên development.

| Development, 1 seed | Macro-F1 | Ghi chú |
|---|---|---|
| WavLM-large, chỉ giọng nói / có văn bản | 0,376 / 0,389 | Bảng 2 |
| Whisper-large-v3, chỉ giọng nói / có văn bản | 0,383 / 0,402 | Bảng 2 |
| Whisper + văn bản: không tăng dữ liệu → cả hai cách | 0,401 → 0,406 | Bảng 3; mAP lớp hiếm 0,301 → 0,328 (riêng trộn audio 0,336) |
| + cảm xúc phụ + điểm thuộc tính | 0,411 | Bảng 4; mAP lớp hiếm giảm 0,328 → 0,316 |
| Ensemble 2 / 3 hệ | 0,424 / 0,431 | Bảng 5 |

- **Trên tập test kín:** ensemble 3 hệ đạt Macro-F1 0,4281, hạng 2 ở task 1 [7, Bảng 2]; đội nhất NTUA đạt 0,4316 với ensemble 14 model [7, tr. 3]. Baseline của ban tổ chức (WavLM-large fine-tune): 0,329 [7, Bảng 1]. Một model WavLM-large chỉ giọng nói đã đạt trên 0,37, lọt top 30/166 bài nộp (tr. 4).

**Cái gì tạo ra kết quả, vì sao:**
- **Thêm văn bản và ensemble tăng nhiều nhất:** văn bản +0,013 (WavLM) và +0,019 (Whisper); ensemble 3 hệ +0,020 so với hệ đơn tốt nhất.
- **Whisper hơn WavLM** 0,007 khi chỉ giọng nói; tác giả cho là nhờ dữ liệu pretrain lớn hơn, không kiểm thêm (tr. 4).
- **Hai cách tăng dữ liệu** chỉ thêm 0,005 Macro-F1 và không tăng accuracy, nhưng tăng mAP lớp hiếm 0,301 → 0,321–0,336.
- **Học thêm nhãn phụ** tăng Macro-F1 nhưng làm lớp hiếm kém đi: có đánh đổi giữa metric tổng và lớp hiếm.

#### Điểm mạnh
- **Bằng chứng mạnh nhất trong 5 bài:** tập test kín do ban tổ chức chấm, chia theo người nói, cân bằng lớp, so với 93 đội.
- Đơn giản, ít siêu tham số, chi phí vừa phải (bản Whisper chỉ train phần đầu ra); công bố trọng số model đơn.
- Nêu từng lựa chọn và tác dụng của nó, dùng được như danh sách kiểm tra khi xây hệ SER.
- Học phân bố nhãn tận dụng được dữ liệu mà nhiều đội bỏ đi.

#### Điểm yếu / giới hạn
- **Các bảng thành phần đo trên development, 1 seed, không có độ lệch chuẩn.** Các mẹo nhỏ chỉ tăng 0,002–0,005, nằm trong nhiễu.
- **Hai bảng không cùng tập train:** Bảng 2 chỉ dùng tập train; từ Bảng 3 có thêm câu "other" và "no agreement" của development (tr. 4). Vì vậy 0,402 (Bảng 2) và 0,401 (Bảng 3, "không tăng dữ liệu") không phải cùng một cấu hình.
- **Không có bảng so nhãn mềm với nhãn cứng.** Câu "học phân bố nhãn tốt hơn cross-entropy" (tr. 1) không có số đi kèm; §5 còn dẫn nghiên cứu cho thấy soft cross-entropy thắng KL.
- **Bài tự mâu thuẫn về model đơn:** tóm tắt viết model đơn vượt hơn 95% bài nộp; phần mở đầu gán mức 95% cho bản ensemble; §4.3 ghi model đơn đạt top 15.
- Nhánh văn bản cần transcript; bài không nói ASR nào và lỗi ASR ảnh hưởng thế nào. Chỉ một bộ dữ liệu tiếng Anh.

#### Take-away và hướng phát triển
- Công thức dẫn đầu 2025 là model giọng nói lớn + model văn bản đọc lời + xử lý lệch lớp + ensemble. Bài tổng kết xác nhận đây là xu hướng chung: 76% đội dẫn đầu ghép giọng nói với văn bản, 95% dùng ensemble [7, tr. 3].
- Lớp yếu cần metric riêng khi chọn model; Macro-F1 tổng có thể bị lớp đông chi phối.
- **Tác giả đề xuất (§5, tr. 4):** dùng model pretrain riêng cho cảm xúc (emotion2vec); thử soft cross-entropy; trộn audio có hệ thống hơn; học thêm giới tính và tuổi.
- **Còn mở:** nhánh văn bản giúp bao nhiêu khi ASR kém (ngôn ngữ ít tài nguyên); kết quả nhiều seed.

#### Liên hệ với ViSEC và với nhóm
- **Hợp với ViSEC ở điểm nào:**
  - Lỗi chính trên ViSEC là happy và neutral nhầm qua lại (baseline emotion2vec: 373 câu happy → neutral, 383 câu neutral → happy, → 2.1; ExHuBERT: 31% câu happy → neutral, → 4.1). Nội dung lời nói có thể giúp phân biệt hai lớp này khi giọng ít khác nhau.
  - ViSEC có nhãn giới tính và vùng miền (→ 4.1), đúng loại nhãn phụ tác giả đề xuất.
- **Không hợp ở điểm nào:** ViSEC chỉ có một nhãn mỗi câu, nên không học được phân bố phiếu; không có transcript, phải chạy ASR tiếng Việt (PhoWhisper → PhoBERT) trên giọng phim, lỗi ASR chưa đo được vì không có transcript chuẩn. Các lớp ViSEC khá cân (neutral 1.507, sad 1.079 câu), nên "lớp hiếm" ở đây là lớp yếu (happy) chứ không phải lớp ít mẫu.
- **Nhóm đã lấy gì:**
  - **Chia theo người nói** như challenge: kết quả chia theo câu cao hơn +0,117 UA gộp (→ 3a.3).
  - **Ensemble** – thành phần có mức tăng rõ nhất của SAILER và của 95% đội dẫn đầu: trung bình xác suất ExHuBERT + wav2vec2-vi đạt 0,606 ± 0,008 UA gộp (3 seed), hơn model đơn mạnh hơn +0,014 ở mọi seed. Phần do khác encoder nhỏ: +0,010 [+0,004; +0,024] theo quy tắc chốt trước (5 seed), chỉ +0,004 [-0,004; +0,021] khi so với bản ghép 2 seed của riêng wav2vec2-vi (→ 3a.7, 4.5). Tức phần lớn mức tăng do lấy trung bình hai model – điều bài SAILER cũng không tách.
  - **Ghép đặc trưng bằng nối vector + MLP**, như cách SAILER ghép giọng nói và văn bản: không hơn trung bình xác suất (-0,001 / +0,006 / -0,016, → 4.5).
- **Hướng mở cho nhóm (→ 1.7):** nhánh văn bản qua ASR, nhãn phụ giới tính và vùng miền, metric validation riêng cho lớp yếu (ý tưởng 7).

### [6] emotion2vec (bài bổ sung): pretrain tự học cho biểu diễn cảm xúc

*Đã đọc toàn văn bản arXiv v1 (12 trang). Phân tích ở mức gọn hơn 5 bài chính.*

- **Bài toán và khoảng trống:** cần một biểu diễn chung cho mọi tác vụ cảm xúc, chỉ thêm một lớp nhẹ. wav2vec 2.0, HuBERT, WavLM không hoàn toàn hợp với cảm xúc; fine-tune thì tốn và kết luận phụ thuộc từng bộ; model riêng cho cảm xúc trước đó (Vesper [22]) chỉ được thiết kế cho SER (tr. 1).
- **Phương pháp (§3–4):**
  - Pretrain tiếp từ data2vec 2.0 (LibriSpeech 960 giờ) trên 262 giờ giọng cảm xúc tiếng Anh **không nhãn**: IEMOCAP, MELD, MEAD, CMU-MOSEI, MSP-Podcast v1.8 (Bảng 1).
  - Chưng cất trực tuyến thầy–trò, cùng kiến trúc: CNN 7 lớp (50 Hz) + 12 tầng Transformer 768 chiều. Mục tiêu là **trung bình 8 tầng trên cùng** của thầy. Trò nhận đầu vào bị che (mỗi khung có xác suất 0,5 làm điểm bắt đầu, che 5 khung) cộng token câu.
  - Loss = loss mức khung (MSE trên khung bị che) + α·loss mức câu (MSE giữa trung bình theo thời gian), α = 1. Thầy cập nhật bằng EMA, τ tăng tuyến tính 0,999 → 0,99999.
  - 4 GPU A10, 100 epoch, mỗi epoch khoảng 37 phút; Adam, lr 7,5e-5 (tr. 4).
- **Thí nghiệm:** model đóng băng + 2 lớp tuyến tính (hidden 256) theo SUPERB.
  - IEMOCAP 4 lớp, leave-one-session-out 5 fold: WA 71,79, hơn WavLM-large (70,03) và data2vec 2.0 mà nó khởi tạo từ (68,58) (Bảng 2, tr. 7). Leave-one-speaker-out 10 fold: 72,94.
  - Số có dấu \* (74,48; 77,64) dùng cùng một fold cho validation và test, tức chọn model theo test.
  - RAVDESS, SAVEE và 9 bộ ngôn ngữ khác: chia ngẫu nhiên theo câu, 10 fold 80/10/10 (tr. 4). UA hơn data2vec 2.0 ở cả 9 ngôn ngữ, mức hơn 0,7–4,0 điểm (Bảng 4). Trên SAVEE, UA thấp hơn data2vec 2.0 (82,30 so với 82,94, Bảng 3).
- **Ablation (Bảng 8–11, tr. 9, IEMOCAP UA):** khởi tạo ngẫu nhiên 62,71, từ data2vec 70,93, từ data2vec 2.0 72,69. Chỉ loss mức câu: 25,0 (không học được). Chỉ loss mức khung: 71,61. Cả hai: 72,69.
- **Điểm mạnh:** model base (93,79M) đóng băng đã vượt WavLM-large lớn gấp 3; thử trên SER 10 ngôn ngữ, bài hát, dự đoán cảm xúc trong hội thoại, sentiment; có code, trọng số và đặc trưng trích sẵn.
- **Điểm yếu:**
  - IEMOCAP và MELD có trong dữ liệu pretrain (không nhãn), nên kết quả chính có lợi thế trong miền.
  - Các bộ ngoài tiếng Anh chia theo câu, không theo người nói.
  - Ý tưởng mới (loss mức câu) chỉ thêm khoảng 1,1 UA; 1 lần chạy.
  - Ngôn ngữ thanh điệu duy nhất là Quan Thoại (M3ED, UA 26,98).
- **Take-away:** pretrain tiếp trên giọng cảm xúc không nhãn là cách rẻ để có biểu diễn tốt cho SER; khởi tạo từ model pretrain quan trọng hơn loss mới (Bảng 8–9). **Tác giả đề xuất:** tìm quy luật mở rộng theo dữ liệu và cỡ model (tr. 10). **Còn mở:** pretrain tiếp trên giọng nói tiếng Việt không nhãn; đánh giá theo người nói ngoài tiếng Anh.
- **Liên hệ với nhóm:**
  - Là baseline của nhóm (emotion2vec+base, → 2.1). Linear probe theo người nói: tầng cuối UA 0,502, trung bình 8 tầng 0,529; thua ExHuBERT fine-tune (0,595) ở cả 5/5 fold (→ 2.2).
  - Nhóm tự quan sát, không phải kết quả của bài: trung bình nhiều tầng tốt hơn tầng cuối (+2,8 điểm, chọn trên test, → 3a.1). Bài dùng trung bình 8 tầng làm *mục tiêu pretrain*, nhưng Bảng 8–11 không so theo tầng khi dùng.
  - App mặc định dùng emotion2vec (v1) vì ít sai tự tin hơn ngoài ViSEC (→ 3b.2).
  - Hướng mở (→ 1.7, ý tưởng 8): pretrain tiếp trên giọng nói tiếng Việt không nhãn.

## 1.5 So sánh chéo

**Bảng so sánh 5 bài chính theo cùng các tiêu chí.** Số giữa các bài không so trực tiếp được vì khác dữ liệu, cách chia và thước đo. "Không nêu" nghĩa là nhóm đã tìm trong toàn văn mà không thấy.

| Tiêu chí | ExHuBERT [1] | EmotionThinker [2] | Emo-DNA [3] | PCM [4] | SAILER [5] |
|---|---|---|---|---|---|
| Đầu vào | Sóng âm 16 kHz | Audio + câu hỏi văn bản; đầu ra là lập luận + nhãn | 40 MFCC | Sóng âm + đường F0 (Praat) | Sóng âm + transcript |
| Model nền, cỡ | HuBERT Large mở rộng 48 tầng; 336,68M tham số được train | Qwen2.5-Omni-7B; reward model 3B | CNN + TCN + Bi-LSTM; cỡ không nêu | wav2vec2-large-robust đóng băng + cross-attention | Whisper-large-v3 (đóng băng) hoặc WavLM-large + RoBERTa-large; ensemble 3 hệ |
| Dữ liệu train | EmoSet++: 37 bộ, 15 ngôn ngữ, 150.907 câu, 119,5 giờ | EmotionCoT-35K (khoảng 200 giờ) cho RL; khoảng 500 giờ cho SFT ngữ điệu | 1 bộ nguồn có nhãn + 1 bộ đích không nhãn (trong 6 bộ, 4 ngôn ngữ) | 84.030 / 5.766 / 8.000 câu train (MSP-Podcast / IEMOCAP / MVD) | MSP-Podcast v1.12: 84.260 câu, 2.114 người nói |
| Cách chia | Theo người nói khi bộ có thông tin người nói (EmoSet++); 6 bộ ngoài: không nêu | Không nêu; IEMOCAP, MELD có trong train | Khác bộ, nhưng transductive (test trên chính bộ đích không nhãn) | Theo người nói (IEMOCAP, MSP-Podcast); MVD không nêu | Theo người nói, test kín, cân bằng lớp |
| Metric | UA (UAR) | Unweighted accuracy; điểm lập luận 1–5 | WAR, F1 (nhị phân) | CCC (hồi quy V-A-D) | Macro-F1, accuracy, mAP lớp hiếm |
| Cao độ, ngữ điệu | Ngầm trong encoder | Tường minh: SFT hỏi–đáp cao độ, năng lượng, tốc độ, ngữ điệu, trọng âm; đưa vào lập luận | Gián tiếp qua MFCC; không có F0 riêng | Tường minh: F0 làm query của cross-attention | Không xử lý riêng; dựa thêm vào nội dung lời |
| Số lần chạy | 1 | 1 | 3, có độ lệch chuẩn | 1 | 1 seed cố định |
| Chi phí | 1 RTX-3090, tổng 313 giờ | SFT 7B + 3.000 bước GRPO (K = 8) + GPT-4o; phần cứng không nêu | Model nhỏ; phần cứng không nêu | Batch 1, 10–500 epoch; phần cứng không nêu | Khoảng 12 GB GPU, khoảng 15 giờ GPU (bản Whisper) |
| Code, trọng số | Trọng số trên Hugging Face | Trang dự án trên GitHub | Code trên GitHub | Code trên GitHub | Code, trọng số model đơn |
| Kết quả chính | 74,2 UA (6 bộ chưa thấy) | 68,89 accuracy (cột Avg của bài) | Kích động 74,3 WAR so với 60,0 khi không thích nghi | IEMOCAP 0,610 → 0,646 CCC | 0,4281 Macro-F1, hạng 2 ở task 1 |

emotion2vec [6] (bài bổ sung): sóng âm; data2vec 2.0 base (93,79M) pretrain tiếp trên 262 giờ không nhãn; IEMOCAP chia theo session, các bộ khác chia theo câu; WA, UA; cao độ ngầm; 4 GPU A10, 100 epoch; có code và trọng số; IEMOCAP WA 71,79.

| Bài | Ưu điểm | Nhược điểm |
|---|---|---|
| ExHuBERT [1] | Model đa ngữ liệu lớn nhất công khai; ablation rõ | Phần lớn mức tăng do dữ liệu; 1 seed; không rõ cách chia 6 bộ test; kết quả lẫn lộn trên bộ thanh điệu |
| EmotionThinker [2] | Giải thích được; đo được Qwen2.5-Omni-7B nghe ngữ điệu kém | IEMOCAP/MELD có trong train; GPT-4o vừa tạo dữ liệu vừa chấm |
| Emo-DNA [3] | 3 lần chạy, có độ lệch; baseline UDA chung cùng encoder; có code | Chỉ MFCC, nhãn nhị phân; transductive; chọn checkpoint chưa rõ |
| PCM [4] | Đơn giản, về nguyên tắc gắn được vào model pretrain khác (bài chỉ thử wav2vec2); IEMOCAP, MSP-Podcast chia theo người nói | 1 seed; mức chênh nhỏ, 2/3 biến thể thua mốc trên MSP-Podcast; chưa thử ngôn ngữ có thanh điệu |
| SAILER [5] | Test kín, chia theo người nói; tái lập được | Ablation trên development, 1 seed; cần ASR |
| emotion2vec [6] | Đóng băng + tuyến tính đã mạnh; dùng được nhiều tác vụ | IEMOCAP có trong dữ liệu pretrain; nhiều bộ chia theo câu |

**Độ mạnh bằng chứng:**

| Bài | Chia theo người nói | Test kín | Nhiều seed | Baseline cân bằng | Hạng (1 = mạnh nhất) |
|---|---|---|---|---|---|
| SAILER | Có | Có | Không | Có | 1 |
| Emo-DNA | Một phần (a) | Không | Có | Một phần (c) | 2 |
| PCM | Một phần (b) | Không | Không | Một phần | 3 |
| ExHuBERT | Một phần | Không | Không | Không | 4 |
| EmotionThinker | Không | Không | Không | Không | 5 |

(a) Khác bộ nên khác người nói, nhưng transductive: train bằng audio không nhãn của chính tập đích rồi test trên đó; không nêu cách chọn checkpoint. (b) MVD không nói có tách người nói. (c) Chỉ các baseline UDA chung dùng cùng encoder; các baseline UDA cho SER chạy theo cài đặt gốc.

**Các khuôn mẫu bảng trên cho thấy:**

1. **Không xếp hạng được các bài theo con số, và con số không đi cùng độ mạnh bằng chứng.** Các số ở bảng trên khác bộ dữ liệu, cách chia và thước đo (EmotionThinker 68,89 accuracy trên 4 bộ tiếng Anh; Emo-DNA 74,3 WAR kích động nhị phân; ExHuBERT 74,2 UA trên 6 bộ khác). Bài có số "đẹp" nhất (EmotionThinker) có bằng chứng yếu nhất; bài có bằng chứng mạnh nhất (SAILER) có con số thấp nhất, vì bài toán 8 lớp trên giọng tự nhiên khó hơn.
2. **Dữ liệu và cách khởi tạo thường đóng góp nhiều hơn thay đổi kiến trúc hay loss.** EmoSet++ +7,8 so với mở rộng khối +3,1 (ExHuBERT); khởi tạo +10 so với loss mới +1,1 (emotion2vec); trong SAILER, thêm văn bản và ensemble (khoảng +0,02 mỗi thứ) hơn hẳn các mẹo nhỏ (+0,002–0,005). Ngoại lệ: trong EmotionThinker, RL chỉ thưởng đáp án hơn SFT trên cùng dữ liệu +9,0 (62,91 so với 53,91), nhiều hơn hẳn SFT ngữ điệu (+1,8). Nhưng đó cũng là "tối ưu thẳng theo nhãn", không phải thêm thông tin âm học mới.
3. **Cao độ được xử lý theo ba cách, và chưa cách nào cho mức tăng chắc chắn.**
   - Ngầm trong encoder: ExHuBERT, SAILER, emotion2vec.
   - Nhánh F0 tường minh: PCM. Mức tăng phụ thuộc bộ dữ liệu: +0,036 CCC trên IEMOCAP nhưng chỉ +0,007 trên MSP-Podcast, nơi 2/3 biến thể thua mốc; biến thể chọn khi nhìn test, 1 lần chạy.
   - Dạy model nhận biết ngữ điệu: EmotionThinker. Nhận biết ngữ điệu tăng mạnh (cao độ 25,71 → 75,11) nhưng accuracy cảm xúc chỉ +1,8 (tác dụng gộp của cả bước SFT); không có thí nghiệm bỏ SFT ngữ điệu, nên cũng không kết luận được là cao độ không giúp.
   - **Không bài nào tách phần cao độ do thanh điệu khỏi phần do cảm xúc.** Với tiếng Việt, đây là chỗ trống lớn nhất.
4. **Chi phí và độ chặt của đánh giá đi ngược nhau.** Bài rẻ nhất (Emo-DNA, MFCC + model nhỏ) là bài duy nhất chạy nhiều lần. Bài đắt nhất (EmotionThinker, 7B + RL) không chạy lặp, và độ dao động giữa hai lần chạy cùng cấu hình (67,35 so với 68,89) lớn hơn đóng góp của một thành phần (τ, 1,2). Gần như không bài nào chạy nhiều seed, nên các mức tăng dưới 2–3 điểm chưa chắc vượt nhiễu.
5. **Cách chia dữ liệu khác nhau từ gốc.** Chỉ SAILER và PCM (IEMOCAP, MSP-Podcast) chia theo người nói rõ ràng. emotion2vec chia theo câu với các bộ ngoài tiếng Anh; EmotionThinker không mô tả; ExHuBERT không mô tả với 6 bộ ngoài. Với ViSEC, nơi một người nói chiếm 42% câu, lựa chọn này làm đổi kết quả nhiều nhất (+0,117 UA gộp, → 3a.3).
6. **Không bài nào cho biết cách chọn model mà không nhìn test một cách thuyết phục.** Emo-DNA không nói cách chọn checkpoint khi đích không nhãn; PCM chọn biến thể theo kết quả test và không nói cách chọn epoch; emotion2vec có các số dấu \* chọn trên test. Nhóm gặp cùng vấn đề: epoch chọn trên validation chỉ 16–21 người nói, chưa kiểm được có giúp không (→ 4.2).
7. **Không bài nào đo độ tin cậy của xác suất (calibration).** Cả 6 bài chỉ báo accuracy, UA, F1, CCC. Trên ViSEC, nhóm thấy ExHuBERT fine-tune tự tin quá mức (ECE 0,178) và sai rất tự tin ngoài ViSEC (→ 4.1, 3b.6). Đây là chiều đánh giá các bài bỏ qua nhưng quan trọng khi đưa model vào app.
8. **Hai chỗ trông như mâu thuẫn, nhưng thật ra chưa so được:**
   - **Whisper** kém nhất trong ExHuBERT (fine-tune cả model) nhưng tốt nhất trong EmoBox và SAILER (đều đóng băng; trong SAILER chỉ hơn WavLM 0,007, 1 seed). Ba giao thức khác nhau.
   - **Khớp ngôn ngữ:** PCM cho rằng model khác ngôn ngữ với dữ liệu thì nên nhúng cao độ bằng CNN; ExHuBERT cho thấy thêm dữ liệu cảm xúc nhiều ngôn ngữ cho kết quả lẫn lộn trên 4 bộ thanh điệu (2 tăng, 1 đứng yên, tiếng Miến Điện giảm). Cả hai đều dựa trên rất ít so sánh.
9. **Không bài nào trong 6 bài trên đánh giá trên tiếng Việt.** Trong các bảng kết quả chính, ngôn ngữ thanh điệu chỉ có tiếng Trung: CASIA trong Emo-DNA (đích trong 5/30 cặp), MES trong ExHuBERT (Bảng 1) và M3ED trong emotion2vec (Bảng 4).

## 1.6 Trong nước

Bài trong nước đạt chuẩn venue là EmoDim (Information Sciences, Q1 theo SJR 2024 [14]), nhưng không có bản mở toàn văn (tra ngày 29/10/2026). Vì vậy nhóm phân tích EmoDim ở mức thông tin công khai. Bài gốc ViSEC (Pitch-fusion, ICASSP 2024, hạng B) không đạt chuẩn venue, nhưng là bài duy nhất đã thử cao độ trên ViSEC nên cũng được tóm tắt. Các công trình còn lại (chưa đạt chuẩn venue hoặc chưa có bài đầy đủ) nằm trong bảng ở cuối mục.

### [8] Pitch-fusion (bài gốc ViSEC): ghép đường cao độ vào wav2vec 2.0 bằng cross-attention

*Chỉ dựa trên tóm tắt, repo [github.com/thanhpv2102/ViSEC](https://github.com/thanhpv2102/ViSEC) và số do bài khác trích lại ([4], [13]); nhóm không có toàn văn.*

- **Vấn đề:** SER cho ngôn ngữ có thanh điệu, nơi model làm trên tiếng Anh chưa chắc đáng tin; chưa có bộ SER tiếng Việt công khai (theo tóm tắt).
- **Khoảng trống:** model như wav2vec 2.0 không đưa cao độ vào tường minh, trong khi cao độ quan trọng ở ngôn ngữ thanh điệu (tóm tắt; PCM [4, tr. 2]).
- **Phương pháp** (tóm tắt + code):
  - Đường cao độ (Kaldi pitch) nội suy về độ dài sóng âm, mã hoá bằng một CNN cùng kiến trúc bộ trích đặc trưng của wav2vec 2.0.
  - Cross-attention hai chiều giữa cao độ và đặc trưng wav2vec 2.0, rồi self-attention, trung bình theo thời gian, lớp phân loại.
  - Repo fine-tune wav2vec2-base-vi (chỉ đóng băng CNN), 30 epoch, cho cả bản có cao độ lẫn bản mốc.
- **Dữ liệu, metric, benchmark:** giới thiệu ViSEC (5.280 câu, 147 người nói, 4 lớp), cùng các bộ tiếng Trung, tiếng Thái (theo [4, tr. 4] và [13]). Tóm tắt gọi metric là "weighted accuracy", nhưng code của bài tính balanced accuracy (trung bình recall các lớp), tức UA. So với wav2vec 2.0 không có nhánh cao độ.
- **Kết quả:** theo tóm tắt, hơn wav2vec 2.0 từ 9,53 đến 21,11 điểm trên các bộ thanh điệu. Trên ViSEC, theo Wang et al. [13, Bảng VI]: UA 72,72 so với 61,74, chia 4.224 / 528 / 528 câu (80/10/10 giữ tỉ lệ lớp, Bảng II), không ghi tách người nói.
- **Cái gì hiệu quả, vì sao:** không kiểm được, vì không đọc được ablation (nếu có).
- **Ưu điểm:** bộ SER tiếng Việt công khai đầu tiên, có nhãn vùng miền; ý tưởng đơn giản; có code.
- **Nhược điểm:**
  - Không ghi tách người nói, trong khi một người nói chiếm 42% số câu ViSEC; repo không có file chia.
  - Script train chỉ chấm validation sau mỗi epoch, không có bước chọn checkpoint hay chấm test, và import hai lớp không có trong file model nên không chạy được nguyên trạng.
  - PCM [4, tr. 4] viết bài này fine-tune model pretrain tiếng Anh, nhưng repo nạp wav2vec2-base-vi.
- **Take-away:** mức +11 điểm đo khi cùng người nói có ở cả train và test. Nhóm thêm nhánh cao độ (kiểu PCM, trên ExHuBERT), chia theo người nói, thì chênh UA chỉ -0,003 đến +0,005, khoảng tin cậy đều chứa 0 (mục 3a.5). Hai thí nghiệm khác backbone và cách ghép, nên chưa kết luận được mức tăng của Pitch-fusion là do lộ người nói.
- **Hướng phát triển:** không kiểm được đề xuất của tác giả. Còn mở: chạy lại khi chia theo người nói, tách cao độ do thanh điệu khỏi cao độ do cảm xúc.

### [9] EmoDim (trong nước): học tương phản độc lập theo từng chiều cảm xúc, có nhãn giả

*Chỉ dựa trên tiêu đề, thông tin công khai và repo code; nhóm không đọc được toàn văn.*

- **Vấn đề:** nhận dạng cảm xúc qua giọng nói, có đánh giá trên ViSEC (tiếng Việt).
- **Phương pháp:** học tương phản (contrastive) riêng cho từng chiều cảm xúc (arousal, valence), kết hợp nhãn giả (theo tiêu đề bài).
- **Kết quả:** 77,40 UA trên ViSEC, cao nhất trong các số công bố trên bộ này.
- **Ưu điểm:** nhóm Việt Nam (ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi), venue Q1; có repo code công khai.
- **Nhược điểm:** repo không có file chia dữ liệu và thiếu script train, nên không tái lập hay so trực tiếp được. Bài báo có nêu cách chia ViSEC hay không thì nhóm chưa kiểm tra được.
- **Take-away cho nhóm:** tách arousal và valence là một hướng để thử. Nhưng với model đã fine-tune của nhóm, lỗi không tập trung ở trục kích động (mục 4.1), nên chưa có lý do riêng từ dữ liệu ViSEC để ưu tiên hướng này. Con số 77,40 cũng chưa thể so với kết quả chia theo người nói của nhóm.
- **Hướng phát triển:** đánh giá lại theo người nói, công bố file chia và script train.

**Tổng hợp kết quả trong nước** (số của bài khác lấy từ tóm tắt hoặc nguồn trích lại; chưa đối chiếu toàn văn):

| Công trình | Venue | Dữ liệu | Kết quả (UA) | Cách chia |
|---|---|---|---|---|
| Pitch-fusion [8] | ICASSP 2024 (hạng B) | ViSEC, 4 lớp | 72,72 (mốc wav2vec 2.0 không có cao độ: 61,74), theo [13] | 80/10/10 theo câu, không ghi tách người nói |
| EmoDim [9] | Information Sciences (Q1) | ViSEC, 4 lớp | 77,40 | Chưa kiểm được |
| Nhóm: ExHuBERT fine-tune (mục 3a.3) | — | ViSEC, 4 lớp | 69,4 (chia theo câu); 59,5 (chia theo người nói) | Cả hai cách |
| VLSP 2025 SER [23] | Workshop VLSP 2025 | Bộ dữ liệu riêng, 2 lớp | Không so được với ViSEC | — |

**Hai kết quả đã công bố trên ViSEC ([8], [9]) đều chia theo câu hoặc chưa rõ cách chia**; khi chia theo câu, cùng người nói có ở cả train và test. Nhóm chạy ExHuBERT fine-tune theo cả hai cách chia: **chia theo câu đạt 0,694, chia theo người nói chỉ 0,595** (UA trung bình fold). Vậy các số công bố trước đây có thể cao hơn khả năng với người nói mới: chênh +0,099 theo trung bình fold, +0,117 UA gộp, còn +0,062 UA gộp nếu bỏ speaker 0 (mục 3a.3).

## 1.7 Khoảng trống, cầu nối sang thí nghiệm và hướng tiếp theo

### Ba khoảng trống chính

1. **Chưa thấy đánh giá ViSEC theo người nói** trong các bài nhóm đã đọc. Nhóm báo cáo kết quả chia theo người nói, kèm khoảng tin cậy bootstrap theo người nói.
2. **Model hướng cảm xúc dùng zero-shot đánh giá quá cao mức kích động của giọng đọc, nhất là đoạn ngắn.** ExHuBERT zero-shot xem 81,7% câu ViSEC là kích động cao (thực tế 51,0%), và 24–57% đoạn 3 giây của giọng đọc trung tính là kích động (mục 3a.4). Chưa tách được tác dụng của riêng tiếng Việt hay thanh điệu: nghe nguyên câu thì tiếng Việt và tiếng Anh gần như không khác. Sau khi fine-tune trên ViSEC, lệch này biến mất (mục 4.2).
3. **Lợi ích của cao độ trên tiếng Việt chưa được kiểm khi chia theo người nói.** Pitch-fusion [8] tăng khoảng 11 điểm UA trên ViSEC, nhưng chia theo câu (80/10/10, không ghi tách người nói). Khi chia theo người nói, nhánh cao độ nhóm thêm vào ExHuBERT chênh khoảng 0 (mục 3a.5). Thích nghi miền (Emo-DNA) mới được thử với MFCC và nhãn nhị phân, chưa thử với model pretrain và 4 lớp như ViSEC. Không bài nào tách cao độ do thanh điệu khỏi cao độ do cảm xúc (mục 1.5, ý 3).

### Từ tài liệu đến thí nghiệm của nhóm

Bảng dưới nối mỗi quan sát từ tài liệu với ý tưởng nhóm rút ra, nơi đã thử trong các phần sau và kết quả. Số của nhóm chép từ các phần sau; "UA gộp" và "KTC" theo định nghĩa ở mục 0.3.

| Quan sát từ tài liệu | Ý tưởng | Nhóm thử ở | Kết quả | Còn mở / bước tiếp theo |
|---|---|---|---|---|
| [1] Fine-tune trên dữ liệu cảm xúc đóng góp nhiều nhất; khi sang bộ nhỏ, giữ tầng gốc đóng băng, chỉ train tầng bản sao | Dùng ExHuBERT theo 4 mức thích nghi, mức cuối áp dụng đúng công thức của bài | 2.2, 3a.2 | 0,387 (zero-shot) → 0,424 → 0,545 → 0,595 ± 0,058 (fine-tune), UA trung bình fold | Chưa có nhánh fine-tune thường hay mở băng để so, nên chưa kiểm lại được "mở rộng khối tốt hơn". Phần train vẫn rất lớn so với ViSEC; model tự tin quá mức. Thử adapter nhẹ (ý tưởng 6) |
| [3] Căn chỉnh mức toàn bộ dữ liệu sửa lệch phân bố giữa nguồn và đích | Trừ độ lệch trung bình trên đầu ra zero-shot, không cần nhãn; gần với hiệu chỉnh tiên nghiệm lớp, khác bản chất với căn chỉnh phân bố đặc trưng của [3] | 3a.2 | UA 0,387 → 0,424; UA kích động 0,579 → 0,614. Trừ theo từng người nói: 0,382 | Phương pháp chính của [3] chưa được thử (ý tưởng 1) |
| [5], [7] Challenge chia theo người nói; [4] chia IEMOCAP theo session; các số đã công bố trên ViSEC chia theo câu | Chạy cùng công thức với hai cách chia | 3a.3 | Chia theo câu cao hơn +0,117 UA gộp; +0,062 khi bỏ speaker 0 | Chưa tách rò rỉ người nói khỏi rò rỉ cùng clip, cùng cảnh |
| [6] Mục tiêu pretrain là trung bình 8 tầng trên; [1] không phân tích theo tầng | Trung bình nhiều tầng thay cho tầng cuối | 3a.1, 3a.2 | emotion2vec: +2,8 UA (trung bình fold), chọn trên test. ExHuBERT: tầng giữa (cặp 9–14) tốt nhất | Chọn tầng bằng cross-validation lồng nhau |
| [4] Nhánh F0 + cross-attention; [8] +11 điểm trên ViSEC khi chia theo câu | Nhánh cao độ trên ExHuBERT, 3 biến thể | 3a.5 | -0,003 [-0,013; +0,010], -0,002 [-0,016; +0,013], +0,005 [-0,005; +0,023] UA gộp; cả ba KTC chứa 0 | Kiểm nhánh có dùng F0 không; tách thanh điệu; thử trên wav2vec2-vi (ý tưởng 2) |
| [2] Nghe ngữ điệu tốt hơn (25,71 → 75,11) nhưng accuracy chỉ +1,8 (tác dụng gộp, gồm cả mẫu lập luận khởi động và dữ liệu văn bản, ASR) | Không giả định cao độ giúp; đo trực tiếp | 3a.5 | Như dòng trên (KTC đều chứa 0). Phép đo độc lập với [2]; [2] không có biến thể bỏ SFT ngữ điệu để so | Tác vụ phụ về ngữ điệu, rẻ hơn LLM (ý tưởng 4) |
| [4] Khớp ngôn ngữ pretrain đổi cách nhúng tốt nhất; [1] lẫn lộn trên bộ thanh điệu; [6] chỉ pretrain tiếng Anh | Encoder pretrain tiếng Việt so với tiếng Anh, cùng kiến trúc | 3a.6, 4.5 | wav2vec2-vi - wav2vec2-en: +0,044 [+0,008; +0,062], thắng 5/5 fold. wav2vec2-vi - ExHuBERT: +0,030 / +0,018 / +0,000 (3 seed) | Chưa tách ngôn ngữ khỏi lượng dữ liệu pretrain; encoder tiếng Việt lớn hơn (5.3) |
| [5], [7] Ensemble là thành phần tăng rõ nhất; 95% đội dẫn đầu dùng | Trung bình xác suất ExHuBERT + wav2vec2-vi | 3a.7, 4.5 | 0,606 ± 0,008 UA gộp (3 seed); +0,014 so với model đơn mạnh hơn, dương ở mọi seed. Phần do khác encoder: +0,010 [+0,004; +0,024] theo quy tắc chốt trước (5 seed), +0,004 [-0,004; +0,021] khi so hai bản ghép cùng cỡ | Khác encoder giúp thêm ít; độ lớn còn phụ thuộc mốc so |
| [5] Ghép hai nhánh bằng nối vector rồi MLP | Ghép đặc trưng hai encoder | 4.5 | Không hơn trung bình xác suất: -0,001 / +0,006 / -0,016 | Không làm tiếp |
| [1] Model zero-shot với 6 ô kích động × cảm xúc; dữ liệu train phần lớn 0–5 giây | E1: giọng đọc trung tính có bị xem là kích động? | 3a.4 | Nguyên câu 2–4%, đoạn 3 giây 13–27% (FLEURS); ở 3 giây tiếng Việt - tiếng Anh +0,10 [+0,04; +0,16], nguyên câu +0,004 [-0,015; +0,022] | Ngôn ngữ còn lẫn với người đọc; chưa phải bằng chứng về thanh điệu |
| Cả 6 bài không đo calibration; kỹ thuật lấy từ [24] | Hiệu chỉnh nhiệt độ, chọn T trên người nói khác | 4.6 | ECE 0,178 → 0,090; sai với độ tin cậy > 0,8: 14,6% → 6,1% số câu; UA không đổi | Chưa đo trên ghi âm thật (5.3) |
| [1], [2], [4], [5] chạy 1 lần; [2] dao động giữa hai lần chạy cỡ 1,5 điểm | Chạy lại các so sánh chính với 3 seed, quy tắc viết trước | 4.5 | Bản ghép hơn model đơn ở mọi seed; sửa phần đệm ExHuBERT +0,004 / +0,012 / +0,018, chưa qua quy tắc | Đã chạy 5 seed cho phép đo Δ (4.5); các cải tiến khác vẫn 1–3 seed |

**Đọc bảng:** trong ba hướng tài liệu hứa hẹn nhất cho tiếng Việt, cao độ tường minh và ensemble đã được thử; thích nghi miền mới chỉ có bản hiệu chỉnh độ lệch đầu ra, chưa phải phương pháp của [3]. Nhánh F0 thô (4 epoch) không thấy cải thiện; hiệu chỉnh độ lệch đầu ra giúp bản zero-shot, nhưng lệch mà nó sửa không còn sau fine-tune (→ 4.2); ensemble giúp ít và chưa tách được nguyên nhân. Điều chắc nhất nhóm rút ra là về đánh giá (chia theo người nói, nhiều seed, calibration), không phải về một kỹ thuật tăng UA.

### Ý tưởng cải tiến mới, rút từ tài liệu, nhóm chưa thử

Các vấn đề cụ thể của ViSEC mà ý tưởng nhắm tới (→ 0.2, 4.1, 4.2):
- **(P1)** speaker 0 chiếm 42% câu và 58% câu angry; fold 0 (chỉ speaker 0) UA 0,516, so với 0,615 ở các fold khác;
- **(P2)** happy là lớp yếu nhất, 31% câu happy bị đoán thành neutral; neutral bị kéo về cả ba phía;
- **(P3)** cao độ mang cả thanh điệu lẫn cảm xúc;
- **(P4)** dữ liệu rất nhỏ (3,18 giờ); fold 0 chỉ có 2.590 câu train;
- **(P5)** model tự tin quá mức và sai rất tự tin trên ghi âm ngoài ViSEC;
- **(P6)** cảm xúc gắn chặt với người nói: 75/147 người nói chỉ có 1–2 cảm xúc.

Mọi ý tưởng dưới đây giữ cùng giao thức của các phần sau: 5 fold theo người nói, UA gộp với KTC bootstrap theo người nói, 3 seed và quy tắc "dương ở mọi seed trên ba góc nhìn" (→ 4.5), báo thêm số khi bỏ speaker 0.

**Ý tưởng 1. Tách đặc trưng người nói khỏi đặc trưng cảm xúc, theo Emo-DNA [3].**
- *Nguồn:* encoder "bộ dữ liệu" và loss L_decouple của [3]: đẩy prototype cảm xúc ra xa prototype không liên quan cảm xúc. Thay "bộ dữ liệu" bằng "người nói" (hoặc "có phải speaker 0 không").
- *Vì sao hợp ViSEC:* nhắm vào P1. Model của fold 0 yếu ở happy và neutral của speaker 0 (recall 0,328 và 0,417, → 4.1); nếu model đang dựa vào đặc điểm giọng thay vì cảm xúc thì tách đặc trưng sẽ giúp.
- *Rủi ro đã biết:* P6. Hai cách "xoá người nói" thô của nhóm đều làm hại: trừ độ lệch theo người nói (0,382, → 3a.2) và chuẩn hoá đặc trưng theo người nói (-0,072, → 4.5). L_decouple của [3] tác động lên prototype mức batch, mềm hơn trừ trung bình, nhưng vẫn có thể xoá cả cảm xúc.
- *Cách thử:* trên wav2vec2-vi và ExHuBERT fine-tune, thêm một encoder người nói nhỏ và L_decouple (nhiệt độ 0,01 như [3]). Ablation giống V3 của [3]: có và không có L_decouple. Ngoài UA gộp, đo UA fold 0, recall happy/neutral, và accuracy của một probe nhận dạng người nói trên embedding cảm xúc (kỳ vọng giảm). Nếu probe giảm mà UA cũng giảm thì xác nhận P6.

**Ý tưởng 2. Chuẩn hoá cao độ có biết thanh điệu cho nhánh PCM [4], và lặp lại thí nghiệm khớp ngôn ngữ.**
- *Nguồn:* [4] cho thấy cách chuẩn hoá là một tham số theo bộ dữ liệu và khớp ngôn ngữ đổi cách nhúng tốt nhất; [4] ghi rõ chỉ thử ngôn ngữ không thanh điệu.
- *Vì sao hợp ViSEC:* nhắm vào P3. Nhánh F0 thô không giúp (→ 3a.5). Nếu phần dao động do thanh điệu che phần do cảm xúc thì trừ phần thanh điệu đi có thể làm lộ tín hiệu cảm xúc.
- *Cách thử, theo thứ tự rẻ đến đắt:*
  1. Kiểm nhánh hiện tại có dùng F0 không: xáo trộn F0 giữa các câu lúc test; nếu UA không đổi thì nhánh chưa học được gì (giới hạn đã ghi ở 3a.5). Train lâu hơn 4 epoch.
  2. Lặp lại thí nghiệm khớp ngôn ngữ của [4] trên tiếng Việt: wav2vec2-vi (khớp ngôn ngữ) và ExHuBERT (lệch ngôn ngữ), mỗi model cả nhúng tuyến tính và CNN. [4] dự đoán tuyến tính tốt hơn khi khớp, CNN tốt hơn khi lệch.
  3. Phần dư F0: dùng ASR tiếng Việt (PhoWhisper) lấy âm tiết và thanh. PhoWhisper chỉ trả văn bản, không có mốc thời gian theo âm tiết, nên cần thêm bước căn chỉnh cưỡng bức (forced alignment), ví dụ căn chỉnh CTC bằng wav2vec2 tiếng Việt. Ước lượng đường cao độ mẫu của từng thanh trên toàn tập train, hoặc trên giọng đọc trung tính của VIVOS, không ước lượng theo từng người nói: mẫu theo người nói sẽ hút luôn phần cảm xúc (P6), như chuẩn hoá theo người nói đã làm hại (-0,072, → 4.5). Trừ đường mẫu đi rồi đưa phần dư vào nhánh PCM. ViSEC không có transcript nên lỗi ASR và lỗi căn chỉnh là biến gây nhiễu; cần ghi lại tỉ lệ câu ASR trả về rỗng hoặc rất ngắn.

**Ý tưởng 3. Train nhiều bộ kiểu round-robin như ExHuBERT [1], có thêm dữ liệu tiếng Việt.**
- *Nguồn:* trong [1], thêm dữ liệu cảm xúc (+7,8) lớn hơn mọi thay đổi kiến trúc; round-robin cho mỗi bộ đóng góp như nhau; gộp nhãn theo Circumplex để trộn các bộ khác bộ nhãn.
- *Vì sao hợp ViSEC:* nhắm vào P4 và P1. Fold 0 chỉ có 2.590 câu train; thêm dữ liệu giảm tỉ trọng của speaker 0 trong tập train. Nguồn tiếng Việt khác: dữ liệu SER của VLSP 2025 [23] (2 lớp, phải đăng ký). Nguồn thanh điệu: các bộ tiếng Quan Thoại như CASIA.
- *Rủi ro đã biết:* trong [1], thêm dữ liệu cho kết quả lẫn lộn trên bộ thanh điệu (CASIA, CVE tăng; MES đứng yên; tiếng Miến Điện giảm 52,5 → 41,2). Nhãn 2 lớp của VLSP không khớp 4 lớp của ViSEC, cần đầu phân loại riêng cho từng bộ.
- *Cách thử:* fine-tune wav2vec2-vi round-robin trên ViSEC + một bộ thêm, mỗi bộ một đầu phân loại, cùng tổng số bước với bản chỉ ViSEC. Thêm từng bộ một (VLSP, rồi CASIA, rồi một bộ tiếng Anh) để tách tác dụng của "thêm tiếng Việt" với "thêm ngôn ngữ thanh điệu" với "thêm dữ liệu bất kỳ". Chỉ chấm trên ViSEC.

**Ý tưởng 4. Tác vụ phụ về ngữ điệu theo EmotionThinker [2], không cần LLM.**
- *Nguồn:* SFT ngữ điệu của [2] gồm hỏi mức cao độ, năng lượng, tốc độ, ngữ điệu (nhãn tạo tự động bằng xử lý tín hiệu) và augmentation so sánh thứ tự. Nó nâng nhận biết ngữ điệu từ khoảng 26% lên 60–75%.
- *Vì sao hợp ViSEC:* nhắm vào P2. Theo cách chia của báo cáo, happy thuộc nhóm kích động cao còn neutral thuộc nhóm thấp (→ 4.1), nên tín hiệu năng lượng và tốc độ có thể giúp tách hai lớp. Nhãn ngữ điệu tự động không cần người gán, nên rẻ với bộ dữ liệu nhỏ (P4).
- *Kỳ vọng thấp, ghi trước:* trong [2], accuracy cảm xúc chỉ tăng 1,8 sau bước SFT ngữ điệu (bước này còn gồm mẫu lập luận khởi động và dữ liệu văn bản, ASR, nên +1,8 là tác dụng gộp). Nếu trên ViSEC cũng vậy thì kết quả âm này vẫn có giá trị, vì nó lặp lại [2] trên một ngôn ngữ thanh điệu.
- *Cách thử:* thêm 3 đầu phụ dự đoán mức F0, năng lượng, tốc độ nói (3 mức, chuẩn hoá theo người nói trên tập train để tránh P1), loss phụ trọng số nhỏ. Đo recall happy, neutral và UA. Augmentation chỉ đổi năng lượng và tốc độ, hoặc dời cao độ cả câu, để giữ hình dạng thanh điệu.

**Ý tưởng 5. Kiểm chứng lập luận của SpeechLLM trên tiếng Việt bằng số đo thật, theo câu hỏi mở của EmotionThinker [2].**
- *Nguồn:* [2] để GPT-4o vừa tạo vừa chấm lập luận; pipeline ngữ điệu chỉ được nói là đáng tin trên tiếng Anh và tiếng Quan Thoại, không có số (tr. 16).
- *Vì sao hợp ViSEC:* nhắm vào P3 và P5. Với tiếng Việt, câu "cao độ cao nên giận" có thể chỉ phản ánh thanh hoặc giọng nữ. App cần lời giải thích mà người dùng tự kiểm được, vì model sai rất tự tin ngoài ViSEC (→ 3b.6).
- *Cách thử:* chạy EmotionThinker zero-shot (lượng tử hoá 4-bit; chưa kiểm chạy được) trên vài trăm câu ViSEC của nhiều người nói. Tách các khẳng định về mức cao độ, năng lượng, tốc độ trong phần lập luận (thẻ think), so với mức đo bằng xử lý tín hiệu đã chuẩn hoá theo người nói. Báo tỉ lệ khẳng định đúng cho từng thuộc tính, và UA sau khi ánh xạ 9 nhãn về 4 lớp. Đây là phép đo, không phải cải tiến UA.

**Ý tưởng 6. Adapter nhẹ khởi tạo bằng 0 thay cho 24 tầng bản sao, theo câu hỏi mở của ExHuBERT [1].**
- *Nguồn:* [1] chứng minh "giữ tầng gốc đóng băng + khởi tạo bằng 0" có ích, và phần train quá lớn thì hại (nhân ba tầng: 42,0). [1] chưa so với LoRA hay adapter ở cùng số tham số.
- *Vì sao hợp ViSEC:* nhắm vào P5 và P4. Model v2 của app train 24 tầng bản sao, projector và đầu phân loại trên 4.920 câu; nhóm đã nêu giả thuyết chưa kiểm rằng phần train lớn này học cả dấu hiệu riêng của ViSEC (cách thu, lối diễn), dẫn tới sai rất tự tin ngoài ViSEC (→ 3b.6).
- *Cách thử:* giữ ExHuBERT đóng băng hoàn toàn, chỉ thêm adapter khởi tạo bằng 0 (hoặc LoRA) ở các tầng giữa, nơi dò tầng cho kết quả tốt nhất (→ 3a.2). So với bản 24 tầng bản sao về UA gộp, ECE trước hiệu chỉnh, và trên 304 câu của speaker 2 và 15 mà model app chưa thấy (→ 3b.6). Đây là phép kiểm trực tiếp giả thuyết ở 3b.6.

**Ý tưởng 7. Nhánh văn bản, nhãn phụ và metric chọn model cho lớp yếu, theo SAILER [5].**
- *Nguồn:* trong [5], thêm văn bản là thành phần đơn lẻ tăng nhiều nhất (+0,013 đến +0,019); dùng mAP lớp hiếm làm metric validation; tác giả đề xuất học thêm giới tính và tuổi.
- *Vì sao hợp ViSEC:* nhắm vào P2. Khi giọng của happy và neutral giống nhau, lời nói có thể khác. ViSEC có nhãn giới tính và vùng miền (→ 4.1). Epoch hiện chọn theo UA trên validation nhỏ (→ 4.2); dùng recall happy làm metric phụ là cách nhắm thẳng lớp yếu.
- *Rủi ro đã biết:* nhãn phụ giới tính và vùng miền tương quan với speaker 0 (nữ, giọng miền Nam), nên có thể làm model dựa nhiều hơn vào người nói (P1, P6). [5] cũng thấy nhãn phụ làm lớp hiếm kém đi.
- *Cách thử:* (a) PhoWhisper → PhoBERT, nối với vector giọng nói như [5]; so chỉ giọng nói với giọng nói + văn bản. (b) Đầu phụ giới tính, vùng miền; báo riêng UA nhóm nữ / miền Nam khi bỏ speaker 0. (c) Chọn epoch theo UA + recall happy trên validation, so với chọn theo UA.

**Ý tưởng 8. Pretrain tiếp trên giọng nói tiếng Việt không nhãn, theo emotion2vec [6].**
- *Nguồn:* trong [6], khởi tạo từ model pretrain rồi pretrain tiếp trên dữ liệu cảm xúc đúng miền là phần tạo ra kết quả (Bảng 8–9). SAILER [5] cũng đề xuất dùng model nền riêng cho cảm xúc.
- *Vì sao hợp ViSEC:* nhắm vào P4. wav2vec2-vi (13.000 giờ tiếng Việt, chưa học cảm xúc) không kém ExHuBERT (đã học cảm xúc trên tiếng Anh và nhiều ngôn ngữ khác) (→ 4.5). Pretrain tiếp wav2vec2-vi trên giọng tiếng Việt giàu cảm xúc (phim, YouTube, cùng miền với ViSEC) gộp được cả hai lợi thế.
- *Rủi ro:* chi phí cao ([6] dùng 4 GPU A10 × 100 epoch × khoảng 37 phút); phải loại khỏi dữ liệu không nhãn mọi clip có thể trùng với ViSEC để không rò rỉ.
- *Cách thử:* pilot vài chục giờ, so linear probe và fine-tune trên ViSEC của wav2vec2-vi trước và sau pretrain tiếp.

**Thứ tự ưu tiên đề xuất:**

| Ý tưởng | Nhắm vào | Chi phí | Ưu tiên |
|---|---|---|---|
| 2, bước 1–2: kiểm nhánh F0, khớp ngôn ngữ | P3 | Thấp: dùng lại script 3a.5 | 1 |
| 6: adapter khởi tạo bằng 0 | P5, P4 | Trung bình | 2 |
| 1: tách đặc trưng người nói | P1, P6 | Trung bình | 3 |
| 7: văn bản, nhãn phụ, metric lớp yếu | P2 | Trung bình (cần ASR) | 4 |
| 4: tác vụ phụ ngữ điệu | P2 | Thấp | 5 |
| 3: nhiều bộ dữ liệu | P4, P1 | Trung bình (cần đăng ký VLSP) | 6 |
| 5: kiểm chứng lập luận SpeechLLM | P3, P5 | Cao, rủi ro không chạy được | 7 |
| 8: pretrain tiếp tiếng Việt | P4 | Cao | 8 |

Ưu tiên theo hai tiêu chí: chi phí thấp, và trả lời được một câu hỏi mà Phần 3a–4 để ngỏ. Ý tưởng 2 và 6 đứng đầu vì mỗi cái kiểm trực tiếp một giới hạn nhóm đã ghi (3a.5 và 3b.6).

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
[15] A. Baevski, Y. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020. arXiv:2006.11477. (Checkpoint tiếng Anh dùng ở mục 3a.6: facebook/wav2vec2-base.)
[16] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, A. Mohamed. *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units.* IEEE/ACM Trans. Audio, Speech, and Language Processing, vol. 29, 2021. arXiv:2106.07447.
[17] B. Nguyen (nguyenvulebinh). *wav2vec2-base-vi:* wav2vec 2.0 base pretrain trên 13.000 giờ tiếng Việt. Model card Hugging Face: https://huggingface.co/nguyenvulebinh/wav2vec2-base-vi (truy cập 11/2026).
[18] H. T. Luong, H. Q. Vu. *A Non-Expert Kaldi Recipe for Vietnamese Speech Recognition System.* WLSI/OIAF4HLT Workshop, COLING 2016. (Bộ VIVOS.)
[19] A. Conneau et al. *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech.* IEEE SLT 2022. arXiv:2205.12446.
[20] P. Boersma, D. Weenink. *Praat: doing phonetics by computer* (phần mềm), https://www.praat.org; Y. Jadoul, B. Thompson, B. de Boer. *Introducing Parselmouth: A Python Interface to Praat.* Journal of Phonetics, vol. 71, 2018.
[21] Y. Xu et al. *SECap: Speech Emotion Captioning with Large Language Model.* AAAI 2024. arXiv:2312.10381.
[22] W. Chen, X. Xing, P. Chen, X. Xu. *Vesper: A Compact and Effective Pretrained Model for Speech Emotion Recognition.* IEEE Trans. Affective Computing, 2024. arXiv:2307.10757.
[23] M. H. Cao, C. D. Hoang, Q. T. Le, V. H. Do. *VLSP 2025 ASR/SER: Vietnamese Speech Recognition and Speech Emotion Recognition Challenge: Technical Analysis and Insights.* Proc. 11th International Workshop on Vietnamese Language and Speech Processing (VLSP 2025), pp. 2–6, 2025. https://aclanthology.org/2025.vlsp-1.1
[24] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. arXiv:1706.04599. (Hiệu chỉnh nhiệt độ, dùng ở mục 4.6.)

*Toàn văn PDF của từng bài được nhóm đọc trực tiếp; PDF không đưa lên repo vì bản quyền. Bản tóm tắt theo template 8 mục của từng bài, phân tích chéo chi tiết, quy tắc chọn bài và script chấm điểm các hướng đều có trong repo (Phụ lục C).*
