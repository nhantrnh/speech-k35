# Kế hoạch thực hiện và phân công: Đồ án SER tiếng Việt

| | |
|---|---|
| **Hạn nộp** | Chủ nhật **15/11/2026, 23:59** |
| **Repo** | https://github.com/nhantrnh/speech-k35 |
| **Giả định công sức** | ~4 giờ/người/ngày trong tuần, ~6 giờ/người/ngày cuối tuần |
| **Nguyên tắc** | **Cả nhóm đọc paper trước** (26–27/10), thống nhất khoảng trống rồi mới làm kỹ thuật (từ 28/10) |
| **Cập nhật gần nhất** | 01/11/2026, xem mục 0 |

| Thành viên | Vai trò | Phụ trách sau giai đoạn đọc |
|---|---|---|
| **Nhân** (lead) | Điều phối, related work, biên tập | Phần 0, 1, 5 của báo cáo; ghép báo cáo; merge vào `main` |
| **Vỹ** | Kỹ thuật và app (chính) | Web app (v2 → deploy), pipeline trích embedding dùng chung, code chạy lại được; Phần 2, 3b |
| **Quang** | Nghiên cứu và thí nghiệm | Prosody, benchmark các backbone, đề xuất cải tiến; Phần 3a, 4 |

---

## 0. Cập nhật 01/11/2026

Tổng quan cho cả nhóm, có link để kiểm tra lại: [PROGRESS.md](PROGRESS.md).

### Đã xong (30/10–1/11)

| Việc | Kết quả | Link |
|---|---|---|
| Ablation #1 (cao độ), #6 (ngôn ngữ pretrain), ghép model | Cao độ không giúp; tiếng Việt hơn tiếng Anh +3,2 UA; **ghép ExHuBERT + wav2vec2-vi đạt UA 0,622, thắng 5/5 fold** | [code/EXHUBERT.md](code/EXHUBERT.md) §5f |
| App v2 + tab thời gian thực | ExHuBERT fine-tune; bắt được đoạn giận ở cả hai câu mẫu | [code/app.py](code/app.py) |
| Phân tích lỗi + điểm yếu về phần đệm | Đã kiểm chứng trên CPU; code sửa + 17 test | [report/report.md](report/report.md) Phần 4 |
| **Bản nháp báo cáo đủ các phần** (thay N5) | Nguồn `report/report.md`; bản ghép có Phần 1: `report/report_full.{md,docx,pdf}` (24 trang) | [report/](report/) |
| **Slide** (thay N3 và D4 bản nháp) | 13 slide, có ghi chú cho người trình bày | [report/slides.pdf](report/slides.pdf) |
| Proposal paper (ngoài đồ án) | Kế hoạch ablation có điểm dừng, làm sau 15/11 | [paper/PROPOSAL.md](paper/PROPOSAL.md) |

**Không chạy thêm GPU cho đồ án.**

### Việc còn lại đến 15/11

| Mã | Người | Việc | Hạn |
|---|---|---|---|
| F1 | Nhân | Đọc lại báo cáo và slide (`report/slides.pdf`; file .pptx chỉ ở máy, tạo lại bằng `report/build/build_slides.js`) | 5/11 |
| F2 | Nhân | ✅ Model app đã lên Drive; link gửi trong nhóm chat (không để trên git). App tự tải nếu đặt `EXHUBERT_DRIVE_ID` | 3/11 |
| F3 | Vỹ | Sửa Phần 2, 3b trong `report/report.md`; ảnh chụp app cho slide 9; video demo ≤ 3 phút | 12/11 (video 13/11) |
| F4 | Quang | Sửa Phần 3a, 4 trong `report/report.md` | 12/11 |
| F5 | Nhân | Ghép bản cuối: `python report/build/build_report.py` (cần `pip install pypandoc_binary`, Chrome) | 14/11 |
| F6 | Cả nhóm | Tập trình bày theo ghi chú trong slide | 14/11 |
| F7 | Nhân | Nộp bài | 15/11 23:59 |

**Quy tắc sửa báo cáo:** chỉ sửa `report/report.md` và `literature/report_part1_papers.md`. Các file `report_full.*` được tạo lại bằng script, không sửa tay.

---

## 0b. Cập nhật 29/10/2026

### Đã xong (26–29/10)

| Việc | Kết quả | Link |
|---|---|---|
| ExHuBERT trên ViSEC | Zero-shot 38,7 → hiệu chỉnh 42,4 → linear probe 54,9 → **fine-tune 59,5 ± 5,8 UA** (thắng emotion2vec 5/5 fold). Chia theo câu: 69,4 | [code/EXHUBERT.md](code/EXHUBERT.md), `code/results/exhubert_*.csv` |
| File chia fold cố định | Theo người nói + theo câu; dùng chung cho máy cá nhân và Kaggle | `code/results/folds_visec.csv` (script 16) |
| Tìm tài liệu lại ở nhiều nguồn | 2.309 bài từ 4 nguồn + lần theo trích dẫn | `literature/scripts/07_lit_search.py` |
| **Chốt danh sách đọc: 5 + 1 bài** | ExHuBERT, EmotionThinker, Emo-DNA, PCM, SAILER + emotion2vec; chọn theo quy tắc | [literature/top5_methods.md](literature/top5_methods.md) |
| Tóm tắt, phân tích chéo | Tóm tắt mới 12–15; phân tích độ mạnh bằng chứng | [literature/analysis_top5.md](literature/analysis_top5.md) |
| **Bản nộp Phần 1** (thay N1 + N2) | Đủ các mục rubric 30%, có bảng so sánh chung và mục trong nước | [literature/report_part1_papers.md](literature/report_part1_papers.md) |

### Thay đổi so với kế hoạch ban đầu
- **Danh sách đọc đổi từ 11 bài sang 5 + 1 bài.** Task R (đọc 11 bài) không còn bắt buộc. Ai đã đọc bài thuộc danh sách mới (03 ExHuBERT, 09 EmotionThinker) thì bổ sung mục 9 vào tóm tắt như cũ.
- **Giải pháp phân tích sâu là ExHuBERT**, không còn là emotion2vec + prosody. Prosody (Q1) vẫn cần, vì đó là đầu vào cho ablation nhánh cao độ.
- **N1 và N2 đã thay bằng bản nộp Phần 1** ở trên.

### Task mới đến M2 (30/10)

#### N3 · Nhân · 30/10 18:00 · 3 giờ
- **Mục tiêu:** slide Phần 1 (6–8 slide) cho M2: các hướng, state-of-the-art, vì sao chọn 5 bài, so sánh chéo, trong nước.
- **Nghiệm thu:** trình bày trong 10 phút; mọi số khớp `report_part1_papers.md`.

#### E1 · Nhân · 30/10 18:00 · 1 giờ (15 phút GPU Kaggle)
- **Mục tiêu:** ExHuBERT zero-shot trên VIVOS (giọng đọc trung tính) để kiểm tra giả thuyết thanh điệu.
- **Nghiệm thu:** tỷ lệ câu bị đoán là giận trên VIVOS so với ViSEC neutral (zero-shot đoán giận 61% trên toàn ViSEC).

#### M2 · Cả nhóm · 30/10 21:00 · 45 phút (chương trình cập nhật)
1. Nhân trình bày Phần 1 và kết quả E1 (10 phút).
2. Quang báo cáo Q1 (prosody), Vỹ báo cáo V1/V3 (10 phút).
3. **Chốt 2–3 ablation trong 7 ứng viên** ở `PLAN.md` §6.0 (15 phút).
4. Giao task tuần 2 theo bảng dưới (10 phút).

### Task tuần 2 (31/10–8/11), đề xuất, chốt tại M2

| Mã | Người | Việc | Phụ thuộc | Hạn |
|---|---|---|---|---|
| Q4 | Quang | Ablation #1: ExHuBERT + nhánh cao độ, 4 biến thể × 5 fold (Kaggle) | Q1, chốt M2 | 5/11 |
| V4 | Vỹ | Thêm tuỳ chọn lưu model vào script 17 (hiện chỉ lưu dự đoán), train model cuối cho app | — | 2/11 |
| V5 | Vỹ | App v2 dùng ExHuBERT fine-tune | V4 | 6/11 |
| V6 | Vỹ | Ablation #6: fine-tune wav2vec2-base-vi 5 fold (dùng lại script 17, đổi model) | chốt M2 | 6/11 |
| N4 | Nhân | Ablation #2: căn chỉnh không cần nhãn trên embedding ExHuBERT (CPU) | chốt M2 | 6/11 |
| N5 | Nhân | Phần 0, 5 của báo cáo; khung báo cáo | — | 8/11 |

**Quota Kaggle GPU:** hiunhanhu và brbrbrwww còn khoảng 24 giờ mỗi tài khoản trong tuần này; nhantrnh, nhantthh, thnhnhntrng đã hết. Mỗi lần chạy 5 fold fine-tune ExHuBERT mất khoảng 4 giờ GPU.

---

## 1. Sản phẩm bàn giao

| Mã | Sản phẩm | Đặc tả | Chịu trách nhiệm | Hạn |
|---|---|---|---|---|
| D1 | Báo cáo | Theo dàn ý mục 6, ước tính 20–25 trang | Nhân (biên tập), mỗi người viết phần của mình | Bản đủ 12/11; bản nộp 15/11 |
| D2a | Code chạy lại được | Repo `main` chạy theo `README.md` trên máy mới; script có tham số dòng lệnh | Vỹ | 10/11 |
| D2b | Kết quả thí nghiệm | Mọi số trong báo cáo có file CSV tương ứng trong `code/results/`, theo protocol mục 5 | Quang | 10/11 |
| D3 | Web app | App v2 chạy local + deploy Hugging Face Spaces; video demo ≤ 3 phút | Vỹ | 13/11 |
| D4 | Slide | 12–15 slide | Nhân + cả nhóm | 14/11 |

---

## 2. Mốc kiểm tra

| Mốc | Thời điểm | Nghiệm thu khi đạt đủ |
|---|---|---|
| **M0: Khởi động** | T2 26/10, 21:00 | 3 máy chạy được app; mỗi người đã đọc xong ≥ 2 bài được giao |
| **M1: Tổng kết đọc** | T3 27/10, 21:00 | 11/11 bài đã đọc toàn văn và đối chiếu; mỗi người trình bày bài của mình; **thống nhất danh sách khoảng trống** |
| **M2: Chọn hướng** | T6 30/10, 21:00 | Embedding ≥ 6 backbone; bảng benchmark v1; kết quả có/không prosody; app v2 chạy local → **chốt đề xuất chính** |
| **M3: Nền tảng xong** | CN 1/11, 21:00 | Bảng so sánh 11 bài; nháp Phần 1; bảng benchmark có khoảng tin cậy; app v2 có trên HF Spaces |
| **M4: Chốt số liệu** | CN 8/11, 21:00 | Mọi bảng kết quả cuối cùng nằm trong `code/results/`; nháp đủ mọi phần. **Sau 10/11 không chạy thí nghiệm mới** |
| **M5: Bản hoàn chỉnh** | T5 12/11, 21:00 | Báo cáo đủ, đã review chéo 1 vòng; hình và bảng xong |
| **M6: Nộp** | CN 15/11 | 13–14/11 dùng để sửa và dự phòng; nộp trước 23:59 |

---

## 3. Giai đoạn đọc (26–27/10)

### 3.1 Phân bài

PDF tải theo link trong [literature/reading_list.md](literature/reading_list.md). Tóm tắt sẵn có trong `literature/summaries/`.

| Người | Bài đọc toàn văn | Vì sao giao bài này |
|---|---|---|
| **Nhân** | 01 EmoBox · 05 Charting 15 Years · 08 SER Evals | Benchmark và cách đánh giá: nền cho Phần 1 và protocol của nhóm |
| **Vỹ** | 02 Vesper · 03 ExHuBERT · 07 CARE · 10 Emotion-LLaMA | Các backbone sẽ trích embedding và đưa vào app |
| **Quang** | 04 C²SER · 06 SECap · 09 EmotionThinker · 11 AffectGPT | Audio LLM và prosody: nền cho đề xuất cải tiến |

### 3.2 Việc phải làm với mỗi bài (task R)

Áp dụng cho từng bài được giao, ~2–2,5 giờ/bài.

1. **Đọc toàn văn PDF.** Không chỉ đọc bản tóm tắt.
2. **Đối chiếu bản tóm tắt** `literature/summaries/<số>_*.md`:
   - Kiểm tra mọi con số ở mục 3 và mọi trích dẫn trang với PDF; sửa trực tiếp chỗ sai.
   - Xử lý từng mục trong mục 8 "Ghi chú độ tin cậy": ghi kết luận sau khi xem PDF.
3. **Thêm mục cuối file:**
   ```
   ## 9. Ghi chú của người đọc
   - Người đọc / ngày / số chỗ đã sửa:
   - 3 điểm quan trọng nhất (theo mình):
   - 2 câu hỏi hoặc chỗ chưa hiểu (mang ra họp M1):
   - Ý nào áp dụng được cho ViSEC, cụ thể làm thế nào:
   - Đồng ý / không đồng ý với khoảng trống G1–G7 trong gaps_and_contributions.md, vì sao:
   ```
4. **Chuẩn bị trình bày 4 phút** tại M1 (nói theo bản tóm tắt, không cần slide).

**Nghiệm thu mỗi bài:** file tóm tắt có mục 9 điền đủ; mục 8 không còn mục bỏ ngỏ; commit trên nhánh `<tên>/R-<số>`.

### 3.3 Lịch theo ngày

#### Thứ Hai 26/10

| Ai | Việc | Hạn | Ước lượng |
|---|---|---|---|
| Cả nhóm | **T0:** clone repo, cài môi trường theo `README.md`; trong `code/` chạy `scripts/00_download_visec.py`, `scripts/01_extract_wavs.py`, rồi `python app.py` và thử `examples/ghep_neutral_angry_neutral_spk2.wav`. Gửi ảnh chụp màn hình vào nhóm | 12:00 | 1 giờ |
| Cả nhóm | Đọc [gaps_and_contributions.md](literature/gaps_and_contributions.md), [reading_list.md](literature/reading_list.md), và mục 1 + mục 7 của **cả 11** bản tóm tắt để nắm bức tranh chung | 15:00 | 1,5 giờ |
| Nhân | Task R cho 01 EmoBox, 05 Charting 15 Years | 21:00 | 4 giờ |
| Vỹ | Task R cho 02 Vesper, 07 CARE | 21:00 | 4 giờ |
| Quang | Task R cho 04 C²SER, 09 EmotionThinker | 21:00 | 4 giờ |

#### Thứ Ba 27/10

| Ai | Việc | Hạn | Ước lượng |
|---|---|---|---|
| Nhân | Task R cho 08 SER Evals; chuẩn bị chương trình họp M1 và bản nháp cập nhật `gaps_and_contributions.md` từ mục 9 của mọi người | 19:00 | 3 giờ |
| Vỹ | Task R cho 03 ExHuBERT, 10 Emotion-LLaMA | 19:00 | 4,5 giờ |
| Quang | Task R cho 06 SECap, 11 AffectGPT | 19:00 | 4,5 giờ |
| Cả nhóm | **Họp M1** (xem dưới) | 21:00 | 1,5 giờ |

**Họp M1: Tổng kết đọc (T3 27/10, 21:00, 90 phút)**
1. Mỗi người trình bày bài của mình, 4 phút/bài (45 phút): bài toán, giải pháp, kết quả chính, điểm yếu.
2. Giải đáp các câu hỏi trong mục 9 (15 phút).
3. Rà lại khoảng trống G1–G7: giữ, sửa, bỏ hay thêm (15 phút).
4. Xếp ưu tiên các hướng đóng góp C1–C4 cho giai đoạn kỹ thuật (15 phút).

**Đầu ra:** Nhân cập nhật `literature/gaps_and_contributions.md` theo kết luận họp, trước 12:00 ngày 28/10.

---

## 4. Giai đoạn kỹ thuật (28–30/10, đến mốc M2)

Định dạng mỗi task: **Mã · Người làm · Hạn · Ước lượng · Phụ thuộc**. Có thể điều chỉnh theo kết luận họp M1.

#### V1 · Vỹ · 29/10 12:00 · 6 giờ · M1
- **Mục tiêu:** script trích embedding mọi tầng, dùng chung cho mọi backbone. Đây là đường găng: Quang cần script này để chạy benchmark.
- **Đầu ra:** `code/scripts/08_extract_backbone_layers.py --model <id> [--limit N] [--device cpu|cuda]` → `data/embeddings/<tên_model>_layers.npz`:

  | Khóa | Kiểu / shape | Ghi chú |
  |---|---|---|
  | `layers` | float32 `[5280, L, D]` | trung bình theo thời gian của từng tầng transformer |
  | `emotion`, `speaker_id`, `gender`, `accent` | | từ `data/manifest.csv`, cùng thứ tự |
  | `model_id` | | |

- **Quy ước:** audio 16 kHz mono; mỗi câu encode riêng; model HF dùng `output_hidden_states=True`; emotion2vec dùng hook như `05_extract_layer_embeddings.py`; chạy tiếp được nếu bị ngắt.
- **Nghiệm thu:**
  - `--model iic/emotion2vec_plus_base --limit 3` khớp `emotion2vec_base_layers.npz` (sai lệch < 1e-4).
  - Chạy được trên Colab (hướng dẫn trong docstring).

#### Q1 · Quang · 29/10 12:00 · 4 giờ · M1
- **Mục tiêu:** trích đặc trưng prosody theo câu.
- **Đầu ra:** `code/scripts/09_extract_prosody.py` → `data/prosody/prosody_features.csv`, mỗi dòng 1 câu:

  | Nhóm | Cột | Cách tính |
  |---|---|---|
  | Định danh | `idx, speaker_id, emotion` | |
  | Cao độ | `f0_mean_st, f0_std_st, f0_range_st, f0_slope_st, voiced_ratio` | `librosa.pyin` (65–700 Hz), semitone so với median F0 của người nói |
  | Năng lượng | `rms_mean_db, rms_std_db` | |
  | Thời lượng | `duration_s, pause_ratio` | |
  | Chất giọng | `jitter_local, shimmer_local, hnr_db` | `praat-parselmouth` |
  | Bộ chuẩn | eGeMAPS (88 chiều) | `opensmile` (`FeatureSet.eGeMAPSv02`, `FeatureLevel.Functionals`), lưu riêng `data/prosody/egemaps.csv` |

- **Chuẩn hóa:** z-score từng cột theo `speaker_id`, lưu thêm bản `_spknorm`.
- **Nghiệm thu:**
  - Chạy trên đủ 5.280 câu; không có NaN ngoài câu không có đoạn hữu thanh (ghi số câu).
  - Trung vị `f0_std_st` của angry lớn hơn neutral.

#### N1 · Nhân · 29/10 21:00 · 4 giờ · M1
- **Mục tiêu:** bảng so sánh 11 bài.
- **Đầu ra:** `literature/comparison_table.md`, một dòng mỗi bài, các cột cố định:

  `# | Bài | Venue/hạng | Bài toán | Phương pháp chính | Backbone audio | Dataset (ngôn ngữ) | Protocol (tách người nói?) | Metric | Kết quả chính (số + trang) | Ưu điểm | Nhược điểm | Có code/checkpoint | Liên quan đồ án`

- **Nghiệm thu:** đủ 11 dòng; số liệu chỉ lấy từ bản tóm tắt đã đối chiếu.

#### V2 · Vỹ · 30/10 12:00 · 5 giờ · V1
- **Mục tiêu:** embedding ≥ 6 backbone cho benchmark (model lớn chạy trên Colab).
- **Model:**

  | Model ID | Vai trò |
  |---|---|
  | `iic/emotion2vec_plus_large` | SSL cảm xúc, bản lớn |
  | `ASLP-lab/Emotion2Vec-S` | SSL cảm xúc cải tiến (C²SER); load theo README repo `zxzhao0/C2SER` |
  | `microsoft/wavlm-base-plus` | SSL tiếng Anh |
  | `openai/whisper-small` (chỉ encoder) | ASR đa ngữ |
  | `facebook/wav2vec2-base` | So sánh theo ngôn ngữ: tiếng Anh |
  | `nguyenvulebinh/wav2vec2-base-vi` | So sánh theo ngôn ngữ: tiếng Việt |
  | `TencentGameMate/chinese-wav2vec2-base` | So sánh theo ngôn ngữ: tiếng Trung |
  | `amiriparian/ExHuBERT` | Foundation model cảm xúc (Colab) |

- **Đầu ra:** các file `*_layers.npz` trên Drive nhóm (không commit); thời gian trích ghi vào `code/results/extraction_log.csv`.
- **Nghiệm thu:** ≥ 6 file hợp lệ.

#### Q2 · Quang · 30/10 12:00 · 4 giờ · Q1
- **Mục tiêu:** câu trả lời đầu tiên cho câu hỏi "prosody có giúp không". Không cần chờ V1: dùng `emotion2vec_base_layers.npz` tự tạo bằng `05_extract_layer_embeddings.py`.
- **Cấu hình** (theo protocol mục 5):
  - E0: emotion2vec_base, trung bình 8 tầng
  - E1: chỉ prosody
  - E2: E0 nối E1 (z-score từng khối)
  - E3: E0 nối eGeMAPS
- **Đầu ra:** `code/scripts/10_prosody_fusion.py` → `code/results/c3_prosody_v1.csv`.
- **Nghiệm thu:** 4 cấu hình × 5 fold; UA trung bình ± độ lệch chuẩn; chênh lệch theo cặp E2–E0 trên từng fold.

#### V3 · Vỹ · 30/10 21:00 · 4 giờ · không phụ thuộc
- **Mục tiêu:** app v2 dùng đặc trưng trung bình 8 tầng (UA cao hơn tầng cuối ~3 điểm).
- **Các bước:**
  1. `app.py`: `encode_windows` trả về trung bình 8 tầng (hook như `05_…py`).
  2. `06_train_app_models.py`: train trên `emotion2vec_base_layers.npz` (trung bình 8 tầng), vẫn giữ riêng speaker 2 và 15.
  3. Thêm `code/tests/test_app_pipeline.py` (pytest): kiểm tra shape đầu ra của `emotion_timeline`, audio < 2 s, audio rỗng.
- **Nghiệm thu:**
  - File `ghep_neutral_angry_neutral_spk2.wav`: P(angry) trung bình đoạn 3,4–14 s ≥ 0,56; hai đoạn neutral ≤ 0,35.
  - File 18 s xử lý ≤ 15 s trên laptop; `pytest` pass; pull request kèm ảnh đồ thị trước/sau.

#### Q3 · Quang · 30/10 21:00 · 5 giờ · V2
- **Mục tiêu:** bảng benchmark v1.
- **Các bước:** chạy protocol mục 5 cho mọi backbone × 3 cách dùng tầng:
  - L1: tầng cuối
  - L2: trung bình mọi tầng
  - L3: tổng có trọng số học được (softmax trên L trọng số, PyTorch trên embedding đã cache, 3 seed)
- **Đầu ra:** `code/scripts/11_benchmark_backbones.py` → `code/results/c1_backbones_v1.csv` + `code/results/c1_summary_v1.md` (UA ± độ lệch chuẩn, khoảng tin cậy bootstrap 95%).
- **Nghiệm thu:** ≥ 6 backbone × 3 cách dùng tầng; có cột kết quả khi bỏ speaker 0.

#### N2 · Nhân · 30/10 21:00 · 4 giờ · N1
- **Mục tiêu:** nháp Phần 1.1, bức tranh SER 2024–2026.
- **Nội dung:** dùng số liệu trong `literature/screened_2024_2026.csv`: bảng 13 chủ đề × năm, 3 xu hướng tăng, 3 hướng ít được quan tâm.
- **Đầu ra:** `report/01_related_work.md`, ~2 trang; mọi số liệu có nguồn (CSV hoặc PDF).

#### M2 · Cả nhóm · 30/10 21:00 · 45 phút
1. Quang trình bày benchmark v1 và kết quả prosody (15 phút)
2. Vỹ demo app v2, tình trạng pipeline (5 phút)
3. Nhân báo cáo bảng so sánh và nháp Phần 1 (5 phút)
4. Chốt đề xuất chính (10 phút); Nhân quyết định nếu nhóm không thống nhất
5. Giao task tuần 2, thêm vào file này cùng định dạng (10 phút)

---

## 5. Lộ trình tuần 1–3

| Giai đoạn | Nhân | Vỹ | Quang |
|---|---|---|---|
| **Đọc** (26–27/10) | 3 bài + tổng hợp khoảng trống | 4 bài | 4 bài |
| **Kỹ thuật** (28/10–1/11) | Bảng so sánh; Phần 1.1–1.3 | Pipeline embedding; app v2 → HF Spaces; viết Phần 2 | Prosody; benchmark v1 → bản có khoảng tin cậy |
| **Đề xuất** (2/11–8/11) | Phần 0, 5; khung báo cáo | App v3 (con trỏ phát audio đồng bộ đồ thị, ghi âm trực tiếp); hỗ trợ chạy Colab; viết Phần 3b | Đề xuất đầy đủ (nếu go) + so sánh encoder theo ngôn ngữ + chuyển giao (RAVDESS/CREMA-D nếu chưa có IEMOCAP); viết Phần 3a, 4 |
| **Hoàn thiện** (9/11–15/11) | Ghép báo cáo, review chéo, slide, nộp | Video demo; kiểm tra repo chạy lại được trên máy sạch | Kiểm tra mọi số trong báo cáo khớp CSV; hình kết quả |

---

## 6. Protocol thí nghiệm (bắt buộc cho mọi kết quả đưa vào báo cáo)

| Hạng mục | Quy định |
|---|---|
| Chia dữ liệu | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, `groups = speaker_id`; dùng chung cho mọi thí nghiệm |
| Classifier mặc định | `StandardScaler` → `LogisticRegression(class_weight="balanced", max_iter=3000)`, C ∈ {0,01; 0,1; 1}, chọn bằng 3-fold nội bộ trên tập train, **không chọn trên test** |
| Metric | UA (balanced accuracy, metric chính), WA, F1 macro; trung bình ± độ lệch chuẩn qua 5 fold |
| Khoảng tin cậy | Bootstrap 1.000 lần, lấy mẫu theo người nói trên dự đoán gộp 5 fold |
| Phân tích bắt buộc | Có và không có speaker 0; theo giới tính; theo vùng miền |
| So sánh 2 cấu hình | Chênh lệch theo cặp trên cùng fold + số fold thắng; không claim "tốt hơn" khi khoảng tin cậy chồng nhau |

**Schema file kết quả** (`code/results/*.csv`), mỗi dòng ứng với một (cấu hình, fold):
`experiment, config, backbone, layer_mode, features, classifier, seed, fold, n_test, UA, WA, F1, UA_no_spk0, script, git_commit, date`

---

## 7. Dàn ý báo cáo

| Phần | Nội dung | Rubric | Người viết | Ước tính trang |
|---|---|---|---|---|
| 0 | Mở đầu: bài toán, đóng góp | — | Nhân | 1 |
| 1.1 | Bức tranh SER 2024–2026 (196 bài, 13 chủ đề) | 30% | Nhân | 2 |
| 1.2 | Phân tích 5 + 1 bài theo template + bảng so sánh (**đã có bản nộp**: `literature/report_part1_papers.md`) | 30% | Nhân | 6–7 |
| 1.3 | Bối cảnh trong nước, dataset tiếng Việt | 30% | Nhân | 1 |
| 2 | Chạy demo: emotion2vec và các backbone trên ViSEC | 20% | Vỹ | 2 |
| 3a | Ablation: backbone × tầng × classifier × prosody | 30% | Quang | 3 |
| 3b | Web app: thiết kế, pipeline, ca thành công/thất bại | 30% | Vỹ | 2 |
| 4 | Đề xuất cải tiến + phân tích | 20% | Quang | 3 |
| 5 | Thảo luận, giới hạn (speaker 0 chiếm 42%, cỡ dữ liệu), hướng phát triển | — | Nhân | 1 |

---

## 8. Quy trình làm việc

**Trách nhiệm của lead (Nhân):**
- Chủ trì họp hằng ngày và họp mốc; cập nhật bảng tiến độ mục 9 sau mỗi buổi.
- Duyệt và merge pull request vào `main`; giữ `main` luôn chạy được.
- Theo dõi bảng rủi ro; task trễ quá 24 giờ thì chia lại việc ngay trong ngày.
- Chịu trách nhiệm bản nộp cuối cùng (D1–D4), nộp trước 23:59 ngày 15/11.

**Quy ước chung:**
- Họp hằng ngày 21:00–21:15 (trừ ngày có họp mốc), mỗi người 3 câu: đã xong gì (kèm link), hôm sau làm gì, đang bị chặn bởi việc gì.
- Git: nhánh theo mã task (`nhan/R-05`, `vy/V1-extract-layers`, `quang/Q2-prosody-fusion`…). Pull request vào `main`, có ít nhất 1 người review: Nhân review Vỹ, Vỹ review Quang, Quang review Nhân. **Nhân là người merge.** Commit message bằng tiếng Anh.
- Không commit `data/`, `papers/`, `.venv/`, checkpoint model lớn; file `.npz` chia sẻ qua Drive nhóm.
- Mọi con số trong báo cáo phải truy được về một file trong `code/results/` hoặc trang cụ thể trong PDF gốc.
- Người làm đánh dấu ✅ vào mục 9 khi task đạt nghiệm thu.

---

## 9. Theo dõi tiến độ

| Mã | Người | Hạn | Trạng thái | Link kết quả |
|---|---|---|---|---|
| T0 | Cả nhóm | 26/10 12:00 | ⬜ | |
| R-01, R-05 | Nhân | 26/10 21:00 | ⬜ | |
| R-02, R-07 | Vỹ | 26/10 21:00 | ⬜ | |
| R-04, R-09 | Quang | 26/10 21:00 | ⬜ | |
| R-08 | Nhân | 27/10 19:00 | ⬜ | |
| R-03, R-10 | Vỹ | 27/10 19:00 | ⬜ | |
| R-06, R-11 | Quang | 27/10 19:00 | ⬜ | |
| M1 | Cả nhóm | 27/10 21:00 | ⬜ | |
| V1 | Vỹ | 29/10 12:00 | ⬜ | |
| Q1 | Quang | 29/10 12:00 | ⬜ | |
| N1 | Nhân | 29/10 21:00 | ✅ thay bằng bản nộp Phần 1 (bảng so sánh chung 5 bài) | [report_part1_papers.md](literature/report_part1_papers.md) |
| V2 | Vỹ | 30/10 12:00 | ⬜ | |
| Q2 | Quang | 30/10 12:00 | ⬜ | |
| V3 | Vỹ | 30/10 21:00 | ⬜ | |
| Q3 | Quang | 30/10 21:00 | ⬜ | |
| N2 | Nhân | 30/10 21:00 | ✅ thay bằng bản nộp Phần 1 | [report_part1_papers.md](literature/report_part1_papers.md) |
| ExHuBERT | Nhân | 29/10 | ✅ zero-shot, hiệu chỉnh, probe, fine-tune (2 cách chia) | [EXHUBERT.md](code/EXHUBERT.md) |
| Danh sách đọc 5 + 1 | Nhân | 29/10 | ✅ | [top5_methods.md](literature/top5_methods.md) |
| N3 | Nhân | 30/10 18:00 | ⬜ | |
| E1 | Nhân | 30/10 18:00 | ✅ 29/10: lệch arousal do độ dài câu > người nói/bộ dữ liệu > ngôn ngữ thanh điệu (+10 điểm so với tiếng Anh) | [EXHUBERT.md §5e](code/EXHUBERT.md) |
| M2 | Cả nhóm | 30/10 21:00 | ⬜ | |

---

## 10. Rủi ro

| Rủi ro | Dấu hiệu nhận biết | Người theo dõi | Phương án |
|---|---|---|---|
| Đọc chậm, chưa xong trước M1 | Chưa có mục 9 lúc 19:00 ngày 27/10 | Nhân | Trình bày theo bản tóm tắt; đọc nốt trong sáng 28/10, lùi V1/Q1 nửa ngày |
| V1 trễ, chặn benchmark của Quang | V1 chưa đạt nghiệm thu lúc 12:00 ngày 29/10 | Nhân | Quang bắt đầu Q3 với embedding đã có (emotion2vec_base); Vỹ ưu tiên V1 hơn V3 |
| Trích embedding quá chậm | 1 model base > 1 giờ trên CPU | Vỹ | Chuyển sang Colab, lưu `.npz` lên Drive nhóm |
| Chưa có IEMOCAP / MSP-Podcast khi cần (tuần 2) | Chưa có dữ liệu đến 4/11 | Nhân | Phần chuyển giao dùng RAVDESS + CREMA-D; IEMOCAP/MSP-Podcast ghi vào hướng phát triển |
| Prosody không giúp | E2 không thắng E0 ở ≥ 4/5 fold | Quang | Báo cáo trung thực như một phát hiện; đề xuất chính chuyển sang trọng số tầng học được (L3) + so sánh encoder theo ngôn ngữ |
| Chênh lệch giữa các model không có ý nghĩa thống kê | Khoảng tin cậy chồng nhau | Quang | Không claim thắng; nhấn mạnh phân tích (tầng, người nói, vùng miền) |
| Thành viên trễ task quá 1 ngày | Mục 9 chưa ✅ quá hạn 24 giờ | Nhân | Chia lại việc trong ngày; ưu tiên đường găng (V1 → V2 → Q3) |
