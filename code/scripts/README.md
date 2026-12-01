# Mục lục script

Chạy từ thư mục `code/`, ví dụ `python scripts/04_cv_eval.py`. Mỗi script ghi cách gọi, biến môi trường và file kết quả ở docstring đầu file. GPU: nhóm chạy trên Kaggle T4.

## Dữ liệu

| Script | Việc | Máy |
|---|---|---|
| 00_download_visec.py | Tải ViSEC | CPU |
| 01_extract_wavs.py | Giải nén wav, tạo manifest | CPU |
| 02_extract_embeddings.py | Embedding emotion2vec+base cho mọi câu | CPU |
| 16_make_folds.py | Chia 5 fold theo người nói và theo câu (dùng chung cho mọi thí nghiệm) | CPU |
| 46_merge_visec_folds.py | Gộp dự đoán từng fold chạy riêng trên Kaggle thành một file | CPU |

## Phần 2: demo

| Script | Việc | Mục báo cáo |
|---|---|---|
| 03_train_linear_probe.py, 04_cv_eval.py | emotion2vec + LogisticRegression, 5 fold | 2.1 |
| 05_extract_layer_embeddings.py, 07_layerwise_probe.py | So các tầng emotion2vec | 2.1, 3a.1 |
| 12_exhubert_zeroshot.py | ExHuBERT zero-shot (GPU) | 2.2 |
| 13_exhubert_calibration.py | Trừ độ lệch trung bình của đầu ra, không dùng nhãn | 2.2, 3a.2 |
| 14_extract_exhubert_layers.py, 15_exhubert_layer_probe.py | Embedding ExHuBERT theo tầng + LogisticRegression (GPU, CPU) | 2.2 |
| 17_finetune_exhubert.py | Fine-tune ExHuBERT; thêm nhánh cao độ khi đặt `PITCH` (GPU) | 2.2, 3a.3, 3a.5 |

## Phần 3a: ablation

| Script | Việc | Mục báo cáo |
|---|---|---|
| 18_exhubert_neutral_reference.py | Thí nghiệm giọng đọc trung tính VIVOS, FLEURS (GPU) | 3a.4 |
| 19_finetune_wav2vec2.py | Fine-tune wav2vec2-base tiếng Việt / tiếng Anh (GPU) | 3a.6 |
| 20_compare_finetune.py | So theo cặp, KTC bootstrap theo người nói | 3a.3–3a.6 |
| 21_ensemble.py | Ghép ExHuBERT + wav2vec2 bằng trung bình xác suất | 3a.7 |

## Phần 3b: web app

| Script | Việc | Mục báo cáo |
|---|---|---|
| ../app.py | Web app | 3b |
| 06_train_app_models.py | Classifier v1 của app | 3b.2 |
| 23_app_padding.py, measure_short_ua.py | Câu ngắn: đệm hay không đệm (cần model v2) | 3b.6 |
| 24_app_recordings.py | Chấm ghi âm thật bằng các chế độ của app | 3b.6 |

## Phần 4: phân tích sâu và cải tiến

| Script | Việc | Mục báo cáo |
|---|---|---|
| diagnose_preds.py, diagnose_pairs.py | Ma trận nhầm lẫn, ECE, theo lớp, độ dài, người nói | 4.1, 4.2 |
| 22_padding_cosine.py | Ảnh hưởng của phần đệm lên biểu diễn | 4.3 |
| 25_step3_compare.py | Sửa phần đệm, bản ghép (seed 42) | 4.5 |
| 26_extract_fold_features.py, 27_fusion.py, 28_step4_compare.py | Ghép đặc trưng (B4) | 4.5 |
| 29_seeds_compare.py, 30_step4_seeds.py | Các so sánh trên với 3 seed | 4.5 |
| 31_error_analysis.py | Phân tích lỗi của bản ghép | 4.1, 4.5 |
| 33_pilot_ab.py | Trung bình có trọng số, stacking, router, chuẩn hoá theo người nói | 4.5 |
| 35_matched_control.py | Đối chứng ghép khác seed | 4.5 |
| 47_delta.py | Đối chứng chốt trước Δ, 5 seed | 4.5 |
| 49_ensemble_vs_ensemble.py | So hai bản ghép cùng cỡ, 5 seed | 4.5 |
| 51_report_calibration_v1.py | Hiệu chỉnh nhiệt độ; các chế độ app trên 304 câu | 4.6, 3b.6 |
| 34_report_recheck.py | Tính lại mọi số của Phần 4 | 4 |

## Thư viện dùng chung

| File | Nội dung |
|---|---|
| exhubert_common.py | Nạp ExHuBERT (đã sửa để chạy với transformers mới) |
| finetune_common.py | Vòng train, chia fold, chọn validation theo seed, lưu dự đoán |
| pooled_models.py | Gộp frame bỏ phần đệm (B1, B2) |

## Ký hiệu hệ thống ở mục 4.5

| Mã | Hệ thống |
|---|---|
| B0, B1 | ExHuBERT, gộp frame có đệm / bỏ phần đệm |
| B0', B2 | wav2vec2-vi, gộp frame có đệm / bỏ phần đệm |
| B3 | Bản ghép B1 + B2 (trung bình xác suất) |
| B4 | Ghép đặc trưng hai encoder + MLP |
| H-vi, H-ex | Đầu MLP trên một encoder, train giống B4 |
