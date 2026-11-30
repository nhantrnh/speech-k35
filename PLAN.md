# Kế hoạch đồ án cuối kỳ: Nhận diện cảm xúc tiếng nói (SER) tiếng Việt

## 0. Tổng quan

- **Đề tài:** Speech Emotion Recognition cho tiếng Việt, dataset chính ViSEC.
- **Định hướng (cập nhật 29/10/2026):** giải pháp chọn để phân tích sâu là **ExHuBERT**. Đã chạy đủ chuỗi zero-shot → hiệu chỉnh → linear probe theo tầng → fine-tune, trên cả hai cách chia (theo người nói, theo câu). Phần bài báo đã chốt 5 + 1 bài và có bản nộp. Việc tiếp theo: chốt 2–3 ablation (§6.0), chạy, rồi đưa model tốt nhất vào app.
- **Định hướng cũ (25/10/2026):** sau khi tìm có hệ thống và đọc 11 bài, khoảng trống chung là chưa có đánh giá nào trên tiếng Việt, model hiện đại nắm kém prosody, và cách đánh giá còn lỏng. Đồ án đi theo 4 hướng C1–C4 trong [literature/gaps_and_contributions.md](literature/gaps_and_contributions.md). App minh họa bằng đường cao độ giọng tô màu theo cảm xúc.

- **Chiến lược: làm cả hai hướng.** Hướng nghiên cứu (ablation study) để có nội dung viết thành paper; hướng ứng dụng (web app) để demo, dễ lấy điểm. Hai hướng dùng chung một pipeline (emotion2vec + classifier trên ViSEC), nên model tốt nhất từ phần nghiên cứu được đưa thẳng vào app.

### Rubric chính thức và cách đáp ứng

| Phần | Tỷ trọng | Rubric | Mình làm gì | Mục |
|---|---|---|---|---|
| 1 | 30% | Thế giới và trong nước đang giải quyết thế nào. **≥5 bài Q1/Q2 hoặc hội nghị A/A\*, trong 3–5 năm gần đây**; đọc, tóm tắt, phân tích ưu/nhược điểm | ✅ **Đã chốt 5 + 1 bài** theo quy tắc, đọc toàn văn, có bản nộp [literature/report_part1_papers.md](literature/report_part1_papers.md) (§1.1) + bối cảnh trong nước (§1.2) | §1, §2 |
| 2 | 20% | Chạy demo (được lấy code trên mạng) | ✅ emotion2vec trên ViSEC (UA 52,9) và **ExHuBERT trên ViSEC** (zero-shot 38,7 → fine-tune 59,5) | §4, §4b |
| 3a | 30% | Hướng nghiên cứu: ablation study | ✅ 7 ablation có số: tầng emotion2vec, 4 cách dùng ExHuBERT, chia theo người nói/câu, E1, nhánh cao độ, ngôn ngữ pretrain, ghép model (report Phần 3a) | §4b, §6 |
| 3b | | Hướng ứng dụng: web/app chạy được | ✅ App v2 (ExHuBERT fine-tune) + tab thời gian thực: ghi âm/upload → đường cảm xúc theo thời gian (report Phần 3b) | §5 |
| 4 | 20% | Chọn 1 giải pháp, phân tích chuyên sâu, đề xuất cải tiến, hoặc hoàn chỉnh app | ✅ **ExHuBERT** là giải pháp phân tích sâu: phân tích lỗi, ghép với wav2vec2-vi đạt UA 0,622, điểm yếu phần đệm đã kiểm chứng + code sửa (report Phần 4) | §4b, §6, §5 |

## 1. Related work

Lưu ý về hạng: theo CORE2023, **ICASSP chỉ hạng B**, Interspeech hạng A ([CORE portal](https://portal.core.edu.au/conf-ranks/2042)). Vì rubric ghi "hội nghị A/A\*", bài ICASSP không tính vào 5 bài bắt buộc mà đưa vào phần bối cảnh trong nước.

### 1.1 Danh sách bài đọc

**Chốt ngày 29/10/2026: 5 + 1 bài**, chọn theo quy tắc viết sẵn ([literature/top5_methods.md](literature/top5_methods.md)):

| # | Bài | Venue | Hướng |
|---|---|---|---|
| 1 | ExHuBERT | Interspeech 2024 (A) | Model tự học biểu diễn (SSL) |
| 2 | EmotionThinker | ICLR 2026 (A\*) | Audio LLM |
| 3 | Emo-DNA | ACM MM 2023 (A\*) | Chuyển giữa bộ dữ liệu |
| 4 | PCM | Interspeech 2025 (A) | Cao độ / ngữ điệu |
| 5 | SAILER | Interspeech 2025 (A) | Âm học + nội dung (hạng 2/93 đội, Interspeech 2025 Challenge) |
| + | emotion2vec | Findings of ACL 2024 | Bổ sung: model nền mặc định của SER |

- **Bản nộp Phần 1:** [literature/report_part1_papers.md](literature/report_part1_papers.md)
- **Phân tích chéo:** [literature/analysis_top5.md](literature/analysis_top5.md)

Phần dưới là danh sách 11 bài ban đầu, giữ để tham khảo.

#### Danh sách 11 bài ban đầu (25/10)

Quy trình: tìm có hệ thống (ISCA Archive + OpenAlex, 33 venue) → sàng tiêu đề còn 196 bài SER lấy âm thanh làm trung tâm (2024–2026) → chọn bài A\*/A/Q1 có PDF + code, bổ sung A\* từ NeurIPS/ICML/ICLR.

- **Danh sách + link tóm tắt:** [literature/reading_list.md](literature/reading_list.md) (4 bài A\*: SECap, EmotionThinker, Emotion-LLaMA, AffectGPT)
- **Tóm tắt từng bài theo template của thầy:** `literature/summaries/01…11`
- **Khoảng trống + hướng đóng góp:** [literature/gaps_and_contributions.md](literature/gaps_and_contributions.md)
- **Dataset (IEMOCAP, MSP-Podcast, tiếng Việt):** [literature/datasets.md](literature/datasets.md)

Danh sách 5 bài cũ (WavLM, NAACL 2024 thanh điệu, Applied Acoustics 2023…) đã bỏ vì được chọn theo ý tưởng có sẵn.

### 1.2 Bối cảnh trong nước (rubric hỏi "trong nước")

| Công trình | Venue | Ghi chú |
|---|---|---|
| A Robust Pitch-Fusion Model for SER in Tonal Languages (ViSEC) | ICASSP 2024 (B) | Nguồn của dataset ViSEC; chỉ cần trích dẫn, **không bắt buộc đọc full-text**. Ý tưởng F0 thô của họ được tái hiện trong A1. Code: [thanhpv2102/ViSEC](https://github.com/thanhpv2102/ViSEC) |
| VLSP 2025 ASR/SER shared task | VLSP 2025 (ACL Anthology) | [overview](https://aclanthology.org/2025.vlsp-1.1); một đội dùng emotion2vec_plus_large đạt 79,5% (2 lớp) |
| Human-Guided Reasoning with LLMs for Vietnamese SER | arXiv 2604.01711 | Dataset 2.764 mẫu, 3 lớp |
| EmoDim (ĐH Bách khoa Hà Nội, ĐH Thuỷ lợi) | Information Sciences 2025 (Q1) | 77,40 UA trên ViSEC; **không có bản mở toàn văn**, code thiếu script train |
| ViP-VL | arXiv 2026 | Model SSL tiếng Việt, 74,45 UA trên ViSEC |

**Mọi kết quả ViSEC đã công bố đều chia theo câu** (cùng người nói ở cả train và test). Nhóm đo được chênh lệch khoảng 10 điểm so với chia theo người nói (§4b).

**Dự phòng:** Beyond Classification (IJCNLP-AACL 2025); arXiv 2501.08696 (pitch + wav2vec2, có đánh giá trên ViSEC).

## 2. Template đọc paper (theo hướng dẫn của thầy)

Mỗi paper 1–2 trang:
1. **Tóm tắt:** bài toán → research gap → solution
2. **Deep dive:** research gap và solution chi tiết
3. **Kết quả:** data, metric, benchmark; cái nào work, cái nào không, vì sao
4. **Ưu / nhược điểm** (rubric yêu cầu)
5. **Take-away:** học được gì cho đồ án
6. **Future work**

Cuối phần related work: **một bảng so sánh tổng** (phương pháp, dataset, ngôn ngữ, metric, kết quả, ưu, nhược) → dẫn sang khoảng trống của đồ án.

Thứ tự đọc: Charting 15 Years (bức tranh tổng + cách so sánh cho đúng) → EmoBox (protocol) → Vesper → SECap/EmotionThinker → Emotion-LLaMA/AffectGPT. Đọc bài 5 trước vì nó cho cái nhìn toàn cảnh 15 năm và tiêu chuẩn để đánh giá các bài còn lại.

## 3. Dataset

| Dataset | Link | Trạng thái | Dùng để |
|---|---|---|---|
| **ViSEC** | [Dennis290/ViSEC](https://huggingface.co/datasets/Dennis290/ViSEC) · mirror [Vinh727/HusTep_ViSEC](https://huggingface.co/datasets/Vinh727/HusTep_ViSEC) | ✅ Đã tải (`data/visec/`), CC-BY-4.0. 5.280 câu, 147 người nói, 3,18 giờ, 4 lớp (neutral 1507, angry 1466, happy 1228, sad 1079), giọng Nam 3618 / Bắc 1336 / Trung 326 | Train + test chính |
| SentiV | [ducdatit2002/sentiv](https://huggingface.co/ducdatit2002/sentiv) | 🟡 Phải bấm "Request access", CC-BY-NC-4.0 | Test chéo dataset |
| VLSP 2025 ASR/SER | [vlsp.org.vn/vlsp2025](https://vlsp.org.vn/vlsp2025) · [overview paper](https://aclanthology.org/2025.vlsp-1.1) | 🟡 Phải đăng ký, 2 lớp | Đọc paper để lấy số liệu so sánh |

Việc cần làm: sao lưu ViSEC lên Google Drive cá nhân (repo gốc `hustep-lab/ViSEC` và link Drive gốc đều đã mất).

Phương án nếu không có SentiV: train trên giọng Nam, test trên giọng Bắc/Trung của ViSEC để có thí nghiệm domain shift.

**⚠️ Đặc điểm dữ liệu phải ghi trong báo cáo:** `speaker_id = 0` chiếm **2.217 câu (42%)**, toàn nữ, toàn giọng Nam (trung vị các người nói khác chỉ 10 câu). Có thể là một người rất nhiều câu hoặc nhiều người bị gộp; chưa xác minh được. Hệ quả:
- ViSEC lệch về nữ (70%) và giọng Nam (69%) phần lớn là do speaker 0.
- **58% câu angry** đến từ speaker 0 → model học "angry" chủ yếu qua một giọng.
- Khi chia 5-fold theo người nói, **một fold có tập test chỉ gồm speaker 0** (2.217 câu, 1 người). Phải báo cáo kết quả có và không có speaker 0.

## 4. Chạy demo (Phần 2, 20%) — đã có baseline

Thư mục `code/scripts/` (dữ liệu, wav, embedding nằm ở `data/`, không đưa lên git):
- `00_download_visec.py`: tải ViSEC từ HF mirror về `data/visec/`
- `01_extract_wavs.py`: giải nén audio từ parquet
- `02_extract_embeddings.py`: trích embedding emotion2vec+base (768 chiều)
- `03_train_linear_probe.py`: một lần chia theo người nói (117 train / 30 test)
- `04_cv_eval.py`: **5-fold chia theo người nói** (StratifiedGroupKFold), WA/UA/F1, tách theo giới/vùng
- `05_extract_layer_embeddings.py`, `07_layerwise_probe.py`: ablation A3
- `06_train_app_models.py`: model cho app (bỏ speaker 2 và 15 ra để làm ví dụ)

| Model (5-fold theo người nói, trung bình ± độ lệch chuẩn) | WA | UA | F1 macro |
|---|---|---|---|
| Đoán luôn lớp đông nhất (4 lớp) | 28,5 | 25,0 | — |
| emotion2vec+base tầng cuối + linear probe (4 lớp) | 48,94 ± 4,85 | 48,90 ± 4,99 | 48,33 ± 5,38 |
| **trung bình 8 tầng** + linear probe, class-balanced (4 lớp) | **52,33 ± 3,74** | **52,94 ± 4,23** | **52,16 ± 4,72** |
| angry / không-angry, class-balanced, C=0,1 (nhị phân; đoán toàn "không angry" được WA 72,2) | 78,62 ± 4,67 | 73,83 ± 2,43 | 71,77 ± 2,09 |

Lần chia đơn trước đó (49,25%) nằm trong khoảng ±5 → **một lần chia không đủ tin cậy**, phải báo cáo theo 5-fold. Lỗi nhiều nhất: happy → neutral.

Còn lại:
- [ ] Chạy repo Pitch-fusion trên ViSEC, cùng cách chia theo người nói (cần GPU, Colab T4)
- [ ] Bảng so sánh: baseline của mình vs số trong paper

## 4b. ExHuBERT trên ViSEC (giải pháp phân tích sâu), cập nhật 29/10/2026

Chi tiết, cách chạy và bảng đầy đủ: [code/EXHUBERT.md](code/EXHUBERT.md). Mọi số dưới đây là 5 fold chia theo người nói, trừ dòng ghi khác.

| Cách dùng ExHuBERT | UA 4 lớp | Arousal UA | Giận / không giận UA |
|---|---|---|---|
| Zero-shot (ánh xạ 6 ô → 4 lớp) | 38,7 | 57,9 | 69,6 |
| Hiệu chỉnh không cần nhãn (trừ độ lệch) | 42,4 | 61,4 | 74,6 |
| Linear probe, tầng tốt nhất (cặp 11) | 54,9 | 71,8 | 77,8 |
| **Fine-tune 24 tầng mở rộng** | **59,5 ± 5,8** | 73,9 | 80,4 |
| Fine-tune, **chia theo câu** (như các bài đã công bố) | 69,4 ± 2,6 | | |

Phát hiện chính:
- **Zero-shot đoán 61% câu là giận**: model đánh giá quá cao mức kích động của giọng tiếng Việt.
- **Fine-tune thắng emotion2vec ở cả 5/5 fold** (+6,6 UA).
- **Chia theo câu cao hơn chia theo người nói khoảng 10 điểm.** Mọi kết quả ViSEC đã công bố (61,7–77,4) đều chia theo câu.

## 5. Hướng ứng dụng: Web app (Phần 3b + hoàn chỉnh ở Phần 4)

### Chức năng
Người dùng ghi âm hoặc upload một đoạn giọng nói → app vẽ đường theo thời gian thể hiện cảm xúc.

### Nguyên tắc
Không thêm dao động giả khi model báo angry. Đường vẽ là **cao độ giọng (F0) thật**; giọng giận vốn có cao độ dao động mạnh nên đường tự nhấp nhô. Màu của đường do model cảm xúc quyết định.

### Giao diện

```
┌───────────────────────────────────────────────────────────┐
│ [🎙 Ghi âm]  [📁 Upload]          Cảm xúc tổng: ANGRY 72%   │
├───────────────────────────────────────────────────────────┤
│ Panel 1 – Một đường chung: cao độ giọng, tô màu theo cảm xúc │
│ Hz                       ╱╲╱╲  ╱╲╱╲╱╲                        │
│      ────────────────── ╱    ╲╱       ╲────────────          │
│      (xám: neutral)      (đỏ: angry)                         │
├───────────────────────────────────────────────────────────┤
│ Panel 2 – Mỗi cảm xúc một đường xác suất (0–1)              │
│ Chọn: [x] angry  [x] neutral  [ ] happy  [ ] sad            │
│ 1.0      ___                                                │
│     ____/   \______  angry                                  │
│     ‾‾‾‾\___/‾‾‾‾‾‾  neutral                                │
│      0s     2s     4s     6s                                │
└───────────────────────────────────────────────────────────┘
```

- Panel 1: một đường chung cho mọi cảm xúc (trực quan).
- Panel 2: mỗi cảm xúc một đường, chọn nhiều cảm xúc cùng lúc (giải thích bằng số liệu).
- Hai panel chung trục thời gian, hover hiện giá trị.

### Pipeline

1. Audio → resample 16 kHz mono
2. Cửa sổ trượt **2 s, bước 0,25 s** (khớp độ dài câu trung bình ViSEC ≈ 2,2 s)
3. **Mỗi cửa sổ được encode riêng** bằng emotion2vec (gom batch 16 cửa sổ) → embedding cấp câu
4. Classifier đã train trên ViSEC → xác suất mỗi cảm xúc theo thời gian → làm mượt 3 cửa sổ
5. Cao độ: `librosa.pyin` (65–700 Hz)
6. Vẽ bằng Plotly

**Đã sửa so với thiết kế ban đầu:** ý tưởng "chạy emotion2vec một lần trên cả file rồi lấy trung bình frame theo cửa sổ" nhanh hơn ~10 lần nhưng **sai**: mỗi frame thấy ngữ cảnh cả file và bước layer-norm chuẩn hóa trên cả file, khác lúc train. Trên file ghép neutral → angry → neutral của speaker 2, P(angry) ở đoạn giận chỉ 0,21; encode từng cửa sổ thì lên 0,57 (hai đoạn neutral 0,31 và 0,15). Điểm này nên đưa vào báo cáo như một bài học thiết kế.

### Kỹ thuật
- Gradio (có sẵn ghi âm/upload), Plotly (bật/tắt đường qua legend), chạy local hoặc deploy HF Spaces
- CPU đủ dùng: file 18 s xử lý trong khoảng 5–13 s

### Các bước
- [x] **v1** (`code/app.py`): chế độ angry / không-angry + chế độ 4 lớp (thử nghiệm), 2 panel, chọn nhiều đường, đã test qua API ở cả hai chế độ. Chạy: `source .venv/bin/activate && cd code && python app.py` → http://127.0.0.1:7860
- [ ] v2: model 4 lớp tốt nhất từ §6 (hiện tại nên đổi sang trung bình 8 tầng)
- [ ] v3 (tùy chọn): con trỏ phát audio chạy đồng bộ với đồ thị (wavesurfer.js), xử lý real-time

Ví dụ có sẵn trong `code/examples/` (ghép từ ViSEC, hai người nói này không có trong dữ liệu train của app):
- `ghep_neutral_angry_neutral_spk2.wav`: **ca thành công**, đoạn 8–11,5 s chuyển đỏ, F0 vọt lên ~500 Hz
- `ghep_neutral_angry_neutral_spk15_that_bai.wav`: **ca thất bại**, recall angry của người nói này chỉ 17% (trung vị các người nói khác 62,5%). Dùng cho mục "cái nào không work, vì sao".

### Giới hạn cần ghi trong báo cáo
- Ví dụ thành công được **chọn** từ người nói mà model nhận tốt; phải nói rõ khi demo.
- Ranh giới cảm xúc bị trễ/mờ khoảng ±1 s do cửa sổ 2 s và làm mượt.
- Model 4 lớp mới đạt UA ~53% → đường xác suất 4 lớp còn nhiễu.

## 6. Hướng nghiên cứu: phân tích chuyên sâu, ablation, đề xuất (Phần 3a + Phần 4)

### 6.0 Ứng viên ablation (29/10/2026, **chờ chốt 2–3 thí nghiệm tại M2**)

Rút từ phân tích 5 bài ([literature/analysis_top5.md](literature/analysis_top5.md) mục 4). Mọi thí nghiệm: 5 fold theo người nói, UA kèm khoảng tin cậy.

| # | Thí nghiệm | Kiểm chứng bài nào | Chi phí |
|---|---|---|---|
| 1 | ExHuBERT + nhánh cao độ (không / tuyến tính / CNN; có / không chuẩn hoá theo người nói) | PCM; câu hỏi thanh điệu | ~15 giờ GPU |
| 2 | Căn chỉnh không cần nhãn (MMD + nhãn giả) trên embedding ExHuBERT, so với trừ độ lệch | Emo-DNA | CPU |
| 3 | Whisper-large-v3 cảm xúc: zero-shot và fine-tune phần đầu ra | SAILER; mâu thuẫn về Whisper | ~5 giờ GPU |
| 4 | Thêm nhánh văn bản (PhoWhisper → PhoBERT) | SAILER | ~6 giờ GPU |
| 5 | EmotionThinker 4-bit zero-shot trên một phần ViSEC | EmotionThinker | ~2 giờ GPU, rủi ro |
| 6 | wav2vec2-base-vi (pretrain tiếng Việt) so với ExHuBERT | PCM (lệch ngôn ngữ); baseline của bài gốc ViSEC | ~3–4 giờ GPU |
| 7 | ExHuBERT zero-shot trên VIVOS (giọng đọc trung tính) | Giả thuyết thanh điệu D2 | ~15 phút GPU |

**#7 đã chạy (E1, 29/10):** ngôn ngữ thanh điệu làm tăng tỷ lệ bị xem là kích động khoảng 10 điểm so với tiếng Anh (cùng câu, cùng độ dài). *(Kết luận ban đầu, đã sửa ở báo cáo 3a.4: chênh lệch giữa ngôn ngữ chỉ có ở đoạn 3 giây, gần 0 khi nghe nguyên câu, và ngôn ngữ còn lẫn với người đọc, nên chưa phải bằng chứng về thanh điệu.)* Độ dài câu và khác biệt người nói/bộ dữ liệu ảnh hưởng mạnh hơn ([code/EXHUBERT.md](code/EXHUBERT.md) §5e). Hướng thanh điệu giữ lại với kỳ vọng vừa phải; #1 bắt buộc có biến thể chuẩn hoá theo người nói.

**#1 và #6 đã chạy (01/11)** ([code/EXHUBERT.md](code/EXHUBERT.md) §5f):
- **#1, nhánh cao độ:** không cải thiện có ý nghĩa thống kê. Hai biến thể chuẩn hoá theo câu bằng baseline 0,595; biến thể chuẩn hoá theo người nói 0,603 [−0,005; +0,023].
- **#6, ngôn ngữ pretrain:** wav2vec2 tiếng Việt hơn tiếng Anh +0,032 [+0,008; +0,062], thắng 5/5 fold. Ghép ExHuBERT + wav2vec2-vi đạt **0,622**, tốt nhất.

**Dừng chạy GPU** (quyết định 01/11): đủ kết quả cho báo cáo. #2 (căn chỉnh không cần nhãn, CPU) chỉ làm nếu còn thời gian.

**Quota Kaggle GPU:** tài khoản C và tài khoản D còn khoảng 24 giờ mỗi tài khoản trong tuần này; tài khoản G, tài khoản E, tài khoản F đã hết.


**Cập nhật 25/10/2026:** khoảng trống và hướng đóng góp giờ rút ra từ 11 bài đã đọc, xem [literature/gaps_and_contributions.md](literature/gaps_and_contributions.md) (C1 benchmark tiếng Việt, C2 encoder cùng ngôn ngữ, C3 prosody tách thanh điệu, C4 chuyển giao từ IEMOCAP/MSP-Podcast). Phần bên dưới là phân tích cũ, giữ lại để tham khảo; các kết quả đã chạy ở §6.4b vẫn dùng được.


### 6.1 Các công trình đã làm (không được claim là mới)

| Đã có người làm | Ai làm |
|---|---|
| Kết hợp pitch với SSL (wav2vec2) cho ngôn ngữ thanh điệu, trên ViSEC | Pitch-fusion, ICASSP 2024 |
| Pitch + MFCC + wav2vec2, fusion bằng attention, có đánh giá trên ViSEC | arXiv 2501.08696 (chưa rõ venue) |
| emotion2vec cho SER tiếng Việt | Đội Cake by VPBank, VLSP 2025: emotion2vec_plus_large, 79,5% (2 lớp) |

→ Ý tưởng "emotion2vec + pitch" đơn thuần **không đủ tính mới**, chỉ dùng làm một bước trong thí nghiệm.

### 6.2 Giới hạn của các paper (lấy từ phần Conclusion/Limitation)

| Paper | Giới hạn / future work tác giả tự nêu | Khoảng trống cho mình |
|---|---|---|
| emotion2vec | Future work chỉ là scaling (thêm data, thêm tham số). Đánh giá 10 ngôn ngữ, **không có tiếng Việt**, không phân tích riêng ngôn ngữ thanh điệu. | Chưa biết emotion2vec mã hóa thanh điệu và cảm xúc ra sao với tiếng Việt |
| EmoBox | "Do khối lượng công việc lớn, **chỉ đánh giá feature tầng cuối**" của model pretrained. 14 ngôn ngữ, không có tiếng Việt. | Phân tích theo từng tầng (layer-wise) cho tiếng Việt |
| Learning More with Less | Ít ngôn ngữ; **thiên lệch giới tính** (Urdu: model CL tụt trên giọng nữ 74% → 41%); embedding còn nhạy với đặc trưng người nói | ViSEC lệch mạnh: nữ 70%, giọng Nam 69%, giọng Trung chỉ 6% → chưa ai phân tích độ công bằng theo giới/vùng miền |
| EmotionThinker | Speech LLM **cảm nhận ngữ điệu (prosody) kém**, trong khi ngữ điệu là tín hiệu then chốt | Xác nhận tầm quan trọng của prosody, nhưng giải pháp của họ cần GPU lớn |
| Pitch-fusion, 2501.08696 | Đưa F0 thô vào model | Trong tiếng Việt, **F0 mang cả thanh điệu từ vựng lẫn ngữ điệu cảm xúc**, F0 thô trộn lẫn hai thứ này |

Nghiên cứu ngữ âm học (chủ yếu tiếng Quan Thoại) cho thấy thanh điệu từ vựng **giới hạn khoảng F0 dành cho cảm xúc**, người nói bù lại bằng cường độ và trường độ ([PLOS ONE 2023](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0283635)). Lần tìm kiếm này **chưa thấy** paper SER nào tách thanh điệu khỏi F0 cảm xúc; cần tìm kỹ thêm trước khi claim.

### 6.3 Các hướng đề xuất (xếp theo tính mới / độ khả thi)

| # | Hướng | Xuất phát từ giới hạn | Tính mới | Khả thi | Cần GPU |
|---|---|---|---|---|---|
| **A** | **Đặc trưng ngữ điệu đã khử thanh điệu (tone-normalized prosody):** chuẩn hóa F0 **và chất giọng** theo người nói và theo thanh điệu của từng âm tiết, kèm cường độ và trường độ → kết hợp với emotion2vec (chi tiết §6.5) | Pitch-fusion dùng F0 thô; ngữ âm học | Cao | Trung bình. Bản đơn giản: chuẩn hóa F0 theo người nói + đặc trưng năng lượng/trường độ. Bản đầy đủ: cần ASR (PhoWhisper) để biết thanh điệu từng âm tiết. | Không (bản đơn giản) |
| **B** | **Phân tích theo tầng cho tiếng Việt:** tầng nào của emotion2vec chứa nhiều thông tin cảm xúc nhất; nếu có nhãn thanh điệu (từ ASR ở hướng A) thì dò cả thanh điệu trên cùng model để xem hai loại thông tin nằm ở tầng nào | EmoBox chỉ dùng tầng cuối; NAACL 2024 mới dò thanh điệu, chưa dò cảm xúc | Trung bình (đóng góp dạng phân tích) | Cao, chỉ cần trích feature các tầng | Không |
| **C** | **Độ công bằng theo giới tính và vùng miền:** đo kết quả riêng cho nam/nữ, Bắc/Trung/Nam; thử cân bằng dữ liệu hoặc huấn luyện đối kháng để model bớt phụ thuộc giọng vùng | Thiên lệch giới tính của Learning More with Less | Trung bình | Cao | Không |
| D | Contrastive/BYOL fine-tune emotion2vec cho tiếng Việt | Future work của Learning More with Less | Thấp (áp dụng lại) | Trung bình | Có |
| E | Giải thích dự đoán bằng prosody (đóng góp của pitch/năng lượng vào từng dự đoán, hiển thị trong app) | EmotionThinker: LLM yếu về prosody, giải pháp đắt | Thấp–trung bình | Cao, gắn với app | Không |

**Đề xuất chọn:** **A làm đóng góp chính, B + C làm phân tích bổ trợ.** Cả ba đều chạy trên CPU với embedding đã có, và kể chung một câu chuyện: *trong tiếng Việt, F0 bị thanh điệu chiếm dụng → cần tách ngữ điệu cảm xúc ra khỏi thanh điệu; tầng nào của model giữ thông tin gì; và model có công bằng giữa các vùng miền không.*

### 6.4 Ablation study (Phần 3a)

Mọi thí nghiệm dùng chung cách chia theo người nói. Nên chạy **5 lần chia ngẫu nhiên khác nhau** (GroupKFold theo người nói) và báo cáo trung bình ± độ lệch chuẩn, vì tập test chỉ có 30 người nói, một lần chia dễ bị may rủi.

| Nhóm | Câu hỏi ablation | Các cấu hình so sánh |
|---|---|---|
| **A1. Đặc trưng** | Mỗi nguồn thông tin đóng góp bao nhiêu? | emotion2vec · prosody riêng · emotion2vec + F0 thô · **emotion2vec + prosody đã khử thanh điệu** |
| **A2. Thành phần prosody** | Trong prosody, phần nào quan trọng? | bỏ lần lượt: F0 / năng lượng / trường độ / chuẩn hóa theo người nói |
| **A3. Tầng** | Tầng nào chứa thông tin cảm xúc với tiếng Việt? | linear probe trên từng tầng · trung bình có trọng số các tầng |
| **A4. Cách fusion** | Ghép thế nào tốt nhất? | nối vector · gated fusion · late fusion (trung bình xác suất) |
| **A5. Backbone** | Model lớn hơn có giúp không? | emotion2vec+base · emotion2vec+large · WavLM-base+ |
| **A6. Dữ liệu** | Model có công bằng, có tổng quát không? | kết quả theo nam/nữ, Bắc/Trung/Nam · train giọng Nam → test giọng Bắc/Trung · (nếu có) test chéo SentiV |

Thước đo: accuracy (WA), **UA (trung bình recall các lớp, chuẩn của SER)**, F1 macro, confusion matrix.

Phép so sánh then chốt: **emotion2vec + prosody đã khử thanh điệu phải tốt hơn emotion2vec + F0 thô.** Nếu không hơn, vẫn báo cáo trung thực; đó cũng là một phát hiện.

### 6.4b Kết quả đã có (25/10/2026)

**A3, tầng** (`results/layerwise_probe.csv`, 4 lớp, class-balanced, C=0,1):

| Đặc trưng | UA |
|---|---|
| block 1 | 51,62 ± 4,67 |
| block 2–5 | 49,04 – 50,20 |
| block 6 | 51,27 ± 4,91 |
| block 7 | 51,79 ± 5,28 |
| block 8 (tầng cuối, như EmoBox) | 50,17 ± 5,39 |
| **trung bình 8 tầng** | **52,94 ± 4,23** |

- Chênh lệch giữa từng tầng nhỏ hơn độ lệch chuẩn → chưa kết luận được tầng nào tốt nhất.
- **Trung bình các tầng tốt hơn tầng cuối ở 15/15 fold** (3 cách chia × 5 fold), +3,2 UA, paired t-test p = 0,0001 (các fold không độc lập hoàn toàn, p thật sẽ kém lạc quan hơn). Trả lời trực tiếp giới hạn "chỉ dùng tầng cuối" của EmoBox.
- Block 1 (tầng thấp, gần tín hiệu âm học) ngang block 7 → gợi ý thông tin âm học cấp thấp (có thể gồm prosody) quan trọng với tiếng Việt. Chỉ là gợi ý, cần A1 để kiểm chứng.

**A6, công bằng** (4 lớp, tầng cuối, gộp dự đoán 5 fold):
- Nữ UA 46,53 / nam 45,94; Bắc 50,10 / Nam 46,31 / Trung 52,12 (Trung chỉ 326 câu) → chênh lệch giới/vùng nhỏ.
- Speaker 0 UA 46,07 so với các người nói còn lại 51,24.
- Đánh trọng số mẫu theo người nói (1/√n): 4 lớp không đổi, nhị phân +1,5 UA → **không giải quyết được** sự lấn át của speaker 0.
- Recall angry theo từng người nói rất phân tán: trung vị 62,5%, speaker 15 (nam, Nam) chỉ 17%.

### 6.5 Kiểm tra tính mới (đã tìm 25/10/2026)

**Đã tìm:** ~15 lượt web search (tiếng Anh + tiếng Việt), arXiv API (5 truy vấn, đều 0 kết quả liên quan), ISCA Archive qua search. Semantic Scholar bị chặn (HTTP 429), Google Scholar không truy cập được bằng công cụ.

**Kết luận:** chưa tìm thấy công trình nào **tách thanh điệu từ vựng khỏi F0/prosody trước khi kết hợp với embedding SSL** để nhận dạng cảm xúc, cho tiếng Việt hay bất kỳ ngôn ngữ thanh điệu nào.

| Công trình gần nhất | Làm gì | Khác mình ở đâu |
|---|---|---|
| Kao & Lee, Interspeech 2006 | SER tiếng Quan Thoại với đặc trưng cấp frame/âm tiết/từ; thanh 4 là chỉ báo cảm xúc mạnh nhất | **Đã dùng thông tin thanh điệu cho SER** → không được claim "lần đầu dùng thanh điệu". Nhưng là đặc trưng thủ công, không SSL, không khử thanh điệu |
| Pitch-fusion, ICASSP 2024 | F0 thô + wav2vec2, có ViSEC | Không tách thanh điệu |
| arXiv 2501.08696 | F0 + MFCC + wav2vec2, attention fusion | Không tách thanh điệu |
| Teacher-to-Teacher (tiếng Thái), IEEE SMC 2024 | Ghép 2 model wav2vec cho ngôn ngữ thanh điệu | Không dùng F0 tường minh |
| Zervas, Speech Prosody 2006 | Tham số mô hình Fujisaki (tách F0 thành thành phần câu + nhấn) cho SER | Tiếng Hy Lạp, không thanh điệu |
| Shen et al., **NAACL 2024** ([2024.naacl-long.239](https://aclanthology.org/2024.naacl-long.239)) | Dò thanh điệu theo từng tầng của model SSL, trên tiếng Quan Thoại và **tiếng Việt** | Về thanh điệu, không về cảm xúc. **Phát hiện: thanh điệu tiếng Việt dựa nhiều vào chất giọng (phonation, voice quality), không chỉ đường F0** |
| BKEmo (JCC 2018, GMM) | SER tiếng Việt; F0 tăng độ chính xác đáng kể; độc lập người nói 66,99% | Đặc trưng thủ công, không khử thanh điệu |

**Điều chỉnh đề xuất A theo phát hiện của NAACL 2024:** chỉ khử thanh điệu trên F0 là **chưa đủ** với tiếng Việt, vì thanh ngã, thanh nặng còn được đánh dấu bằng giọng cót két (creaky voice), mà chất giọng cũng là tín hiệu cảm xúc. Vì vậy đặc trưng prosody cần gồm cả **chất giọng (jitter, shimmer, HNR, H1–H2)**, cũng được chuẩn hóa theo thanh điệu.

**Cách làm A (bản đầy đủ):**
1. ViSEC không có transcript → chạy ASR tiếng Việt (ví dụ PhoWhisper) lấy chữ có dấu + mốc thời gian từng âm tiết
2. Dấu thanh → nhãn thanh điệu của từng âm tiết (6 thanh)
3. Trên tập train: tính đường F0 và chất giọng trung bình của từng thanh (đã chuẩn hóa theo người nói)
4. Đặc trưng = giá trị đo được − giá trị kỳ vọng của thanh đó → phần dư là ngữ điệu cảm xúc
5. Phương án thay thế không cần ASR: tách F0 bằng mô hình Fujisaki (thành phần câu ≈ ngữ điệu, thành phần thanh ≈ thanh điệu)

Rủi ro: lỗi ASR, lỗi căn thời gian trên câu ngắn ~2 s. Cần kiểm tra thủ công một mẫu nhỏ.

**Cách viết claim an toàn:** *"Theo hiểu biết của chúng tôi, chưa có công trình nào tách tường minh thanh điệu từ vựng khỏi đặc trưng ngữ điệu (F0 và chất giọng) trước khi kết hợp với biểu diễn SSL cho SER tiếng Việt."* Không viết "lần đầu tiên dùng thanh điệu cho SER" (Kao & Lee 2006 đã làm).

**Việc còn lại:** tự tìm thêm trên Google Scholar với các từ khóa: `"speech emotion recognition" "lexical tone"`, `"tone normalization" emotion`, `"tonal language" "emotion recognition" pitch`, `Fujisaki emotion recognition Mandarin`, `nhận dạng cảm xúc tiếng Việt thanh điệu`.

### 6.6 Hướng tới viết paper

- Câu chuyện: *"Lexical tone vs. emotional intonation: tone-aware prosody features for SER in Vietnamese"*, gồm đề xuất (A1) + phân tích (A3, A6).
- Venue thực tế cho lần đầu: **VLSP workshop** (ACL Anthology) hoặc hội nghị trong nước như RIVF, KSE; nếu kết quả mạnh thì nhắm Interspeech hoặc ICASSP.
- Trước khi viết: tìm kỹ trên Google Scholar và ISCA Archive để chắc chưa ai tách thanh điệu khỏi F0 cảm xúc trong SER.

### 6.7 Hướng phát triển (đưa vào Phần 5 của báo cáo)

- **App nhiều người nói bằng FastDiar** ([GitHub](https://github.com/microsoft/fastdiar), [paper](https://arxiv.org/pdf/2610.02941), Microsoft 10/2026, MIT).
  - **FastDiar là gì:** phân tách người nói theo thời gian thực (streaming diarization), trễ 960 ms, model 2,4–10,4M tham số, chạy được trên CPU, có checkpoint và demo Gradio.
  - **Ứng dụng:** tách hội thoại theo người nói, rồi chạy nhận cảm xúc cho từng người. Ví dụ "người A giận lúc 5–8 giây, người B bình thường". Hợp với tab thời gian thực của app.
  - **Lợi ích phụ:** cụm người nói của FastDiar có thể dùng để **chuẩn hoá cao độ theo người nói khi chạy app**. Chỉ cần nếu biến thể "chuẩn hoá theo người nói" thắng trong ablation #1.
  - **Rủi ro khi tích hợp:** FastDiar ghim `torch==2.13` (project dùng 2.14.1) và cần FFmpeg, nên phải cài trong môi trường ảo riêng.
  - **Trạng thái:** chưa làm. Mới chỉ đọc README, chưa đọc paper.

## 7. Thứ tự thực hiện

**Hạn nộp 15/11/2026.** Phân công 3 người, lộ trình 3 tuần và kế hoạch chi tiết 3 ngày đầu (26–28/10): [TASKS.md](TASKS.md).

Đã xong trước 26/10: tìm tài liệu có hệ thống + 11 bản tóm tắt + khoảng trống; 5-fold theo người nói; A3 (tầng), A6 (công bằng); app v1.

Đã xong 26–29/10:
- ExHuBERT trên ViSEC: zero-shot, hiệu chỉnh, phân tích theo tầng, fine-tune trên cả hai cách chia (§4b).
- Tìm tài liệu lại ở nhiều nguồn; chốt 5 + 1 bài theo quy tắc; phân tích chéo; bản nộp Phần 1.

Đã xong 30/10–1/11:
- Ablation #1 (nhánh cao độ) và #6 (ngôn ngữ pretrain), ghép model đạt **UA 0,622** ([code/EXHUBERT.md](code/EXHUBERT.md) §5f). Dừng chạy GPU cho đồ án.
- App v2 (ExHuBERT) và tab thời gian thực.
- Phân tích lỗi; phát hiện điểm yếu về phần đệm, đã kiểm chứng trên CPU; viết code sửa kèm test ([code/scripts/pooled_models.py](code/scripts/pooled_models.py)).
- **Bản nháp báo cáo đủ các phần:**
  - nguồn: [report/report.md](report/report.md);
  - bản ghép có Phần 1: `report/report_full.{md,docx,pdf}`, tạo bằng `report/build/build_report.py`.
- **Slide 13 trang:** [report/slides.pdf](report/slides.pdf).
- Proposal paper: [paper/PROPOSAL.md](paper/PROPOSAL.md).

Còn lại đến 15/11 (không cần GPU): nhóm đọc và sửa báo cáo, slide; kiểm tra biểu đồ trong slide bằng PowerPoint; ảnh chụp app cho slide 9; video demo; chia sẻ model app qua Drive; nộp bài. Chi tiết: [TASKS.md](TASKS.md) mục 0.
