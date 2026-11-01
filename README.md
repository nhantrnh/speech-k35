# Nhận dạng cảm xúc tiếng nói tiếng Việt (SER)

Đồ án cuối kỳ môn Xử lý tiếng nói. Dataset: [ViSEC](https://huggingface.co/datasets/Dennis290/ViSEC) (CC-BY-4.0). Model: [ExHuBERT](https://huggingface.co/amiriparian/ExHuBERT) (giải pháp phân tích chính), [emotion2vec+base](https://github.com/ddlBoJack/emotion2vec) (baseline, đang dùng trong app).

Kế hoạch và kết quả: [PLAN.md](PLAN.md). Phân công: [TASKS.md](TASKS.md). Phần bài báo (bản nộp): [literature/report_part1_papers.md](literature/report_part1_papers.md). Kết quả ExHuBERT: [code/EXHUBERT.md](code/EXHUBERT.md).

## Cấu trúc

```
├── PLAN.md                 kế hoạch + kết quả
├── TASKS.md                phân công nhóm + lộ trình đến hạn nộp 15/11
├── literature/             tìm tài liệu, 5 + 1 bài chính, tóm tắt, phân tích, bản nộp Phần 1, dataset
├── code/
│   ├── app.py              web app (Gradio): đường cảm xúc theo thời gian
│   ├── scripts/            pipeline dữ liệu và thí nghiệm (chạy theo thứ tự số)
│   ├── examples/           audio mẫu cho app (ghép từ ViSEC)
│   ├── models/             classifier đã train cho app
│   └── results/            kết quả thí nghiệm (CSV)
├── data/                   không có trong git, tạo bằng các script 00–05
└── papers/                 PDF các bài (không có trong git; link trong literature/reading_list.md)
```

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

Lần chạy đầu tiên sẽ tự tải emotion2vec+base (~1,1 GB) từ ModelScope.

## Chạy

```bash
cd code
python scripts/00_download_visec.py           # tải ViSEC (~370 MB)
python scripts/01_extract_wavs.py             # giải nén wav + manifest
python scripts/02_extract_embeddings.py       # embedding emotion2vec (CPU, ~20–30 phút)
python scripts/04_cv_eval.py                  # 5-fold chia theo người nói, WA/UA/F1
python scripts/05_extract_layer_embeddings.py # embedding từng tầng (ablation A3)
python scripts/07_layerwise_probe.py          # ablation A3
python scripts/06_train_app_models.py         # classifier cho app
python scripts/12_exhubert_zeroshot.py        # thử ExHuBERT zero-shot, xem EXHUBERT.md
python scripts/13_exhubert_calibration.py     # hiệu chỉnh đầu ra ExHuBERT cho tiếng Việt
python scripts/14_extract_exhubert_layers.py  # embedding từng tầng ExHuBERT (GPU)
python scripts/15_exhubert_layer_probe.py     # linear probe theo tầng
python scripts/16_make_folds.py               # ghi file chia fold (theo người nói + theo câu)
python scripts/17_finetune_exhubert.py        # fine-tune ExHuBERT (GPU; SPLIT=utt để chia theo câu)
python app.py                                 # mở http://127.0.0.1:7860
```

Hướng dẫn chạy ExHuBERT (máy cá nhân hoặc Kaggle): [code/EXHUBERT.md](code/EXHUBERT.md).

App chỉ cần `code/models/` và `code/examples/` (đã có trong repo), không cần chạy các script trước. Chế độ v2 cần thêm `code/models/exhubert_finetuned.pt` (674 MB, không có trong git). Link Drive của file được gửi trong nhóm chat. Có hai cách lấy file: tải tay rồi đặt vào `code/models/`, hoặc chạy `EXHUBERT_DRIVE_ID=<id trong link> python app.py`, khi đó app tự tải ở lần đầu và kiểm tra MD5. Thiếu file thì app vẫn chạy với chế độ v1.

## Kết quả hiện tại (5-fold chia theo người nói)

| Đặc trưng | UA (4 lớp) |
|---|---|
| emotion2vec+base, tầng cuối | 50,17 ± 5,39 |
| emotion2vec+base, trung bình 8 tầng | 52,94 ± 4,23 |
| angry / không-angry (nhị phân, tầng cuối) | 73,83 ± 2,43 |
| ExHuBERT zero-shot (ánh xạ 6 ô → 4 lớp) | 38,7 |
| ExHuBERT, linear probe trên tầng tốt nhất | 54,9 |
| **ExHuBERT fine-tune** | **59,5 ± 5,8** |
| ExHuBERT fine-tune, **chia theo câu** (như các bài đã công bố) | 69,4 ± 2,6 |

Chi tiết và cách chạy: [code/EXHUBERT.md](code/EXHUBERT.md).
