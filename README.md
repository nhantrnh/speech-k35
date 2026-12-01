# Nhận dạng cảm xúc tiếng nói tiếng Việt (SER)

Đồ án cuối kỳ môn Xử lý tiếng nói. Dataset: [ViSEC](https://huggingface.co/datasets/Dennis290/ViSEC) (CC-BY-4.0). Model: [ExHuBERT](https://huggingface.co/amiriparian/ExHuBERT) (giải pháp phân tích chính), [emotion2vec+base](https://github.com/ddlBoJack/emotion2vec) (baseline, đang dùng trong app).

**Bản nộp đồ án:** báo cáo [report/report_full.pdf](report/report_full.pdf) (nguồn: [report/report.md](report/report.md) và [literature/report_part1_papers.md](literature/report_part1_papers.md)), slide [report/slides.pdf](report/slides.pdf). Bản đầu nộp 15/11/2026 (tag `submitted-2026-11-15`); bản sửa 30/11/2026 (tag `report-2026-11-30`, danh sách thay đổi ở Phụ lục A của báo cáo, kế hoạch sửa [report/FIX_PLAN.md](report/FIX_PLAN.md)). Câu hỏi vấn đáp: [report/QA_van_dap.md](report/QA_van_dap.md).

**Dựng lại bản nộp** (template LaTeX của nhóm, giống đồ án môn LLM): báo cáo `python report/build/build_report.py` (pandoc → LaTeX → xelatex, cần MacTeX/TeX Live); slide `cd report/build/latex && xelatex slides.tex` (2 lần) rồi chép `slides.pdf` sang `report/`. Hình: `python report/build/make_figures.py` (TikZ/pgfplots → PDF cho LaTeX, PNG cho GitHub/.docx). Sơ đồ phương pháp: `FIGURE_RENDERER=<figure_renderer.py của skill figure-spec, repo iam-Dylan/research-skills> python report/build/make_diagrams.py` (spec JSON trong `report/build/diagrams/` → SVG → PDF qua Chrome headless → PNG). `report/build/build_slides.js`, `make_charts.py`, `make_report_figures.py` và `report/build/charts/` là bản cũ, không còn dùng.

**Cho giảng viên:** repo công khai từ 30/11/2026. Bản báo cáo này ứng với tag `report-2026-11-30`; script và file kết quả của từng mục được liệt kê ở Phụ lục C của báo cáo. File model v2 của app (`exhubert_finetuned.pt`, 674 MB) không có trong git và không có trong zip: nhóm gửi riêng (link Drive), đặt vào `code/models/` rồi chạy app như mục "Chạy" (chi tiết ở đoạn "App chỉ cần..." bên dưới).

**Bắt đầu một session mới (người hoặc Claude): đọc [paper/HANDOFF.md](paper/HANDOFF.md) trước.** File này giữ trạng thái hiện tại của đồ án và paper, quy tắc làm việc, môi trường Kaggle và việc tiếp theo.

Kế hoạch: [PLAN.md](PLAN.md). Phân công: [TASKS.md](TASKS.md). Tổng hợp tiến độ: [PROGRESS.md](PROGRESS.md). Chi tiết thí nghiệm ExHuBERT: [code/EXHUBERT.md](code/EXHUBERT.md). Paper (sau đồ án): bản nháp [paper/draft.md](paper/draft.md), kế hoạch và nhật ký [paper/PROPOSAL.md](paper/PROPOSAL.md), mở rộng nhiều bộ dữ liệu và protocol THAI-SER chốt trước [paper/PLAN_C.md](paper/PLAN_C.md).

## Cấu trúc

```
├── PLAN.md                 kế hoạch + kết quả
├── TASKS.md                phân công nhóm + lộ trình đến hạn nộp 15/11
├── report/                 báo cáo, slide (PDF) và script dựng (report/build/)
├── paper/                  paper sau đồ án: HANDOFF.md (đọc trước), draft.md, PROPOSAL.md, PLAN_C.md, PILOT_AB.md
├── literature/             tìm tài liệu, 5 + 1 bài chính, tóm tắt, phân tích, bản nộp Phần 1, dataset
├── code/
│   ├── app.py              web app (Gradio): đường cảm xúc theo thời gian, mặc định emotion2vec
│   ├── scripts/            pipeline dữ liệu và thí nghiệm (chạy theo thứ tự số; mục lục ở scripts/README.md)
│   ├── examples/           audio mẫu cho app (ghép từ ViSEC)
│   ├── models/             classifier đã train cho app (exhubert_finetuned.pt không có trong git)
│   └── results/            kết quả thí nghiệm (CSV)
├── data/                   không có trong git, tạo bằng các script 00–05
└── papers/                 PDF các bài (không có trong git; link trong literature/reading_list.md)
```

## Cài đặt

Python 3.11 (`.venv` hiện tại của nhóm: 3.11.18; máy cũ của nhóm dùng 3.14.4). Mọi thư viện trong `code/requirements.txt` đều đã ghim phiên bản.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

Lần chạy đầu tiên cần mạng: app và script 02 tự tải emotion2vec+base (~1,1 GB) từ ModelScope. Các lần sau dùng bản đã có trong cache.

## Chạy

```bash
cd code
python scripts/00_download_visec.py           # tải ViSEC (~370 MB)
python scripts/01_extract_wavs.py             # giải nén wav + manifest
python scripts/02_extract_embeddings.py       # embedding emotion2vec (CPU, ~20–30 phút)
python scripts/04_cv_eval.py                  # 5-fold chia theo người nói, WA/UA/F1
python scripts/05_extract_layer_embeddings.py # embedding từng tầng (ablation A3)
python scripts/07_layerwise_probe.py          # ablation A3
python scripts/06_train_app_models.py         # classifier v1 cho app (cần embedding của script 02)
python scripts/12_exhubert_zeroshot.py        # thử ExHuBERT zero-shot, xem EXHUBERT.md
python scripts/13_exhubert_calibration.py     # hiệu chỉnh đầu ra ExHuBERT cho tiếng Việt
python scripts/14_extract_exhubert_layers.py  # embedding từng tầng ExHuBERT (GPU)
python scripts/15_exhubert_layer_probe.py     # linear probe theo tầng
python scripts/16_make_folds.py               # ghi file chia fold (theo người nói + theo câu)
python scripts/17_finetune_exhubert.py        # fine-tune ExHuBERT, 5 fold (GPU)
FINAL=1 EPOCHS=3 python scripts/17_finetune_exhubert.py  # model v2 cho app -> models/exhubert_finetuned.pt (GPU)
python scripts/18_exhubert_neutral_reference.py # E1: giọng đọc trung tính VIVOS/FLEURS (GPU)
python scripts/19_finetune_wav2vec2.py        # fine-tune wav2vec2-base vi/en (GPU; BACKBONE=vi|en)
python scripts/20_compare_finetune.py         # so sánh theo cặp, KTC bootstrap theo người nói
python scripts/21_ensemble.py                 # ghép ExHuBERT + wav2vec2-vi (trung bình xác suất, UA 0,622)
python scripts/diagnose_preds.py ...          # ECE, tương quan val–test, theo lớp/độ dài (lệnh đầy đủ trong docstring)
python scripts/22_padding_cosine.py           # ảnh hưởng của phần đệm lên biểu diễn (CPU)
python scripts/23_app_padding.py              # app: đệm hay không đệm câu ngắn (CPU, cần .pt)
python scripts/measure_short_ua.py            # như trên, so với cách đệm lúc train (CPU, cần .pt)
python scripts/24_app_recordings.py "happy=/đường/dẫn/75.mp3" ...  # app: chấm ghi âm thật (CPU, cần .pt; file ghi âm không có trong repo)
python scripts/test_pooling.py                # 17 test CPU cho cách gộp frame có mask
python scripts/34_report_recheck.py           # tính lại mọi số của Phần 4 báo cáo -> results/report_recheck.md (CPU)
python scripts/51_report_calibration_v1.py    # hiệu chỉnh nhiệt độ (4.6), v1 trên 304 câu (3b.6) -> results/report_calibration_v1.md (CPU, cần embedding của script 02)
python app.py                                 # mở http://127.0.0.1:7860
```

Hướng dẫn chạy ExHuBERT (máy cá nhân hoặc Kaggle): [code/EXHUBERT.md](code/EXHUBERT.md).

- **Script cần GPU** (thực tế chạy trên Kaggle T4): 12, 14, 17, 18, 19. Các script còn lại trong danh sách trên chạy được trên CPU. Script 17 và 19 nên chạy **mỗi fold một tiến trình** (`FOLDS=0`, `FOLDS=1`, …), chạy liền 5 fold trong một tiến trình dễ hết bộ nhớ GPU.
- **Tạo lại model v2 của app:** `FINAL=1 EPOCHS=3 python scripts/17_finetune_exhubert.py` train trên mọi người nói trừ speaker 2 và 15, giữ epoch cuối, ghi trọng số các phần đã train (fp16) vào `code/models/exhubert_finetuned.pt` (đổi chỗ ghi bằng `SAVE`). File tự train sẽ khác MD5 của bản trên Drive.
- Script 25 trở đi phục vụ paper ([paper/](paper/)), không cần cho đồ án, trừ 34 và 51 (số liệu của báo cáo); xem mục "Paper" ở dưới.
- **Biến môi trường của script 17/19:** `FOLDS` (mặc định 0,1,2,3,4), `SPLIT=speaker|utt`, `EPOCHS`, `BATCH`, `LR`, `POOL=mean|masked_mean|attn`, `PITCH=none|linear|cnn` và `PITCH_NORM=utt|spk` (chỉ script 17), `FINAL=1` (train model cho app, bỏ speaker 2 và 15), `SAVE_FOLDS` (lưu trọng số từng fold), `KEEP=best|last` (giữ epoch có UA validation cao nhất, hoặc epoch cuối theo protocol của paper), `SEED` (mặc định 42), `LIMIT` (chạy thử nhỏ). Mô tả đầy đủ ở docstring đầu mỗi script.

App chỉ cần `code/models/` và `code/examples/` (đã có trong repo), không cần chạy các script trước. Chế độ v2 cần thêm `code/models/exhubert_finetuned.pt` (674 MB, không có trong git). Link Drive của file được gửi trong nhóm chat; giảng viên nhận link riêng từ nhóm. Có ba cách lấy file: tải tay rồi đặt vào `code/models/`; chạy `EXHUBERT_DRIVE_ID=<id trong link> python app.py`, khi đó app tự tải ở lần đầu và kiểm tra MD5; hoặc tự train lại (script 17, ở trên). **Thiếu file thì app vẫn chạy, chỉ có hai chế độ v1** (4 cảm xúc và angry / không angry); ba chế độ dùng v2 (v2, v2 hiệu chỉnh độ tin cậy, ghép v1 + v2) bị ẩn.

- **App mặc định chế độ v1 (emotion2vec).** Lý do ở mục 3b.2 và 3b.6 của báo cáo: trên ghi âm thật của nhóm, v2 sai và rất tự tin. Đây là dấu hiệu yếu: chỉ 2 câu có nhãn, và một câu v1 gần như hoà. Trên 304 câu ViSEC của hai người nói app chưa thấy, chế độ ghép v1 + v2 có UA cao nhất (0,660, so với v1 0,540 và v2 0,616; script 51 mục 2b), nhưng chưa được đo trên ghi âm thật nên chưa làm mặc định.
- **Mạng ở lần chạy đầu:** app luôn tải emotion2vec+base từ ModelScope (mục Cài đặt). **Lần đầu chọn v2, app còn tải ExHuBERT gốc (khoảng 2,7 GB) và feature extractor `facebook/hubert-base-ls960` từ HuggingFace,** nên cần mạng. Trước buổi demo, chạy thử v2 một lần để tải sẵn.
- `EXHUBERT_DOWNLOAD=0` tắt việc tự tải file `.pt` từ Drive. File `.pt` đặt tay vào `code/models/` thì không được kiểm tra MD5.
- File upload dài hơn 2 phút chỉ được phân tích 2 phút đầu.
- Đoạn không có tiếng nói (im lặng, tiếng ồn nhỏ hơn −42 dBFS) không được chấm; nếu cả file như vậy, app báo "Không phát hiện tiếng nói" thay vì trả một cảm xúc.
- **Micro cần `localhost` hoặc HTTPS.** Trình duyệt chỉ cho dùng micro trên trang an toàn. Mở app từ máy khác qua `http://<IP LAN>:7860` thì ghi âm và tab thời gian thực không chạy. Cách xử lý: dùng trên chính máy chạy app; hoặc sửa dòng cuối `app.py` thành `demo.launch(share=True)` để Gradio tạo link HTTPS tạm thời; hoặc chạy với chứng chỉ (`demo.launch(server_name="0.0.0.0", ssl_certfile=..., ssl_keyfile=...)`). Tải file lên thì không cần HTTPS.

## Paper (sau đồ án)

Trạng thái, quy tắc làm việc và việc tiếp theo: [paper/HANDOFF.md](paper/HANDOFF.md). Mọi script fine-tune chạy trên Kaggle (GPU T4); script phân tích chạy trên CPU.

| Script | Việc | Kết quả |
|---|---|---|
| 25–33 | ViSEC: gộp frame có mask, nhiều seed, ghép đặc trưng, phân tích lỗi, Hình 1, thử stacking/router | `step5_*.csv`, `pilot_ab_pairs.csv`, `fusion_*` |
| 34 | Tính lại số cho bản sửa báo cáo đồ án | `report_recheck.md` |
| 35 | Đối chứng ghép cùng encoder khi validation rút theo seed; sửa phần đệm theo độ dài câu | `matched_control.md` |
| 46 | Gộp file dự đoán seed 3, 4 (mỗi kernel một fold), có kiểm chặt | `*_seed3_preds.csv`, `*_seed4_preds.csv` |
| 29 (`SEEDS=42,1,2,3,4`) | So sánh qua 5 seed (không ghi đè bản 3 seed) | `step5_seed_*_s42-1-2-3-4.csv` |
| 47 | Δ đã chốt trước trong PLAN_C (5 seed) | `delta_5seeds.md` |
| 49 | So bản ghép với bản ghép cùng cỡ (kết quả chính của Draft 7) | `ensemble_vs_ensemble.md` |
| 50 | Mọi số còn lại trong draft (Eq. 4, đếm "một seed", số với wav2vec2-en…) | `paper_numbers.md` |
| 40 | THAI-SER: chọn câu theo protocol, 5 fold theo session + 8 fold của bài gốc | `folds_thaiser.csv` |
| 41 | THAI-SER: tải cột `mic_con` từ Hugging Face, ghi wav 16 kHz + manifest (chạy trong kernel) | `data_thaiser/` (gitignore) |
| 42 | THAI-SER: probe embedding đóng băng, kiểm pipeline | `thaiser_probe_summary.csv` |
| 43 | THAI-SER: kiểm lộ nội dung (câu kịch bản, tình huống, vai) | `thaiser_leakage.md` |
| 44 | THAI-SER: fold tách session, và tách thêm tình huống cho phần ứng tác | `folds_thaiser_cross.csv` |
| 45 | THAI-SER: gộp 5 file fold, có kiểm cấu hình, md5 file fold và commit | `*_thaiser_cross_last_nohold_preds.csv` |
| 48 | THAI-SER: kết quả theo seed, kịch bản/ứng tác, độ đồng thuận, baseline thời lượng | `thaiser_results.md` |

**Tạo kernel Kaggle:** `python code/kaggle/make_kernel.py <outdir> <user/slug> '<jobs json>' ['<options json>']`. Kernel nhúng code đã commit (từ chối khi `code/` có thay đổi chưa commit) và báo lỗi nếu một job thất bại. Options: `ref` (commit), `prep` (bước chuẩn bị dữ liệu, ví dụ `["41_thaiser_prepare.py"]` thay cho tải ViSEC), `files` (file nhúng thêm, ví dụ hai file fold THAI-SER), `sources` (kernel cùng tài khoản để mount checkpoint).

**Biến môi trường thêm của script 17/19 cho paper:** `DATASET=visec|thaiser`, `SPLIT=cross` (chỉ THAI-SER), `HOLDOUT=seed|none` (`none`: không tách validation, chỉ với `KEEP=last`), `KEEP=last`. Với THAI-SER bắt buộc khai `EPOCHS` và `POOL`. File kết quả ghi cấu hình (`cfg`), md5 file fold và commit.

## Kết quả (5-fold chia theo người nói)

UA trung bình ± độ lệch chuẩn theo fold. Bảng so sánh theo cặp có khoảng tin cậy: [code/results/finetune_comparison.csv](code/results/finetune_comparison.csv) và báo cáo mục 3a.

| Hệ thống | UA (4 lớp) |
|---|---|
| emotion2vec+base, tầng cuối (C = 0,1, cân bằng lớp) | 50,17 ± 5,39 |
| emotion2vec+base, trung bình 8 tầng | 52,94 ± 4,23 |
| ExHuBERT zero-shot (ánh xạ 6 ô → 4 lớp) | 38,7 |
| ExHuBERT, linear probe (trung bình các tầng) | 54,5 |
| ExHuBERT fine-tune | 59,5 ± 5,8 |
| wav2vec2-base tiếng Anh, fine-tune | 56,8 ± 5,5 |
| wav2vec2-base tiếng Việt, fine-tune | 59,9 ± 3,8 |
| ExHuBERT + nhánh cao độ (tốt nhất trong 3 biến thể) | 60,3 ± 5,0 |
| **Ghép ExHuBERT + wav2vec2 tiếng Việt** (trung bình xác suất) | **62,2 ± 5,0** |
| ExHuBERT fine-tune, **chia theo câu** (như các bài đã công bố) | 69,4 ± 2,6 |

Bảng trên là 1 seed. Với 5 seed và so công bằng giữa hai bản ghép cùng cỡ, bản ghép ExHuBERT + wav2vec2-vi chỉ hơn bản ghép 2 seed của riêng wav2vec2-vi +0,004 [−0,004; +0,021] UA gộp ([ensemble_vs_ensemble.md](code/results/ensemble_vs_ensemble.md)); xem mục 4.5 của báo cáo và [paper/draft.md](paper/draft.md).

Bài toán nhị phân angry / không angry (chế độ phụ của app): script 04 cho UA 69,4 ± 6,2 (C = 1, không cân bằng lớp; [cv_predictions.csv](code/results/cv_predictions.csv)).

Chi tiết và cách chạy: [code/EXHUBERT.md](code/EXHUBERT.md).
