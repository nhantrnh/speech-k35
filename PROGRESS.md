# Cập nhật tiến độ: 30/11/2026

**Đồ án:** nộp lần đầu 15/11/2026 (tag `submitted-2026-11-15`). **Bản sửa 30/11/2026** (tag `report-2026-11-30`): báo cáo [report/report_full.pdf](report/report_full.pdf), slide [report/slides.pdf](report/slides.pdf), câu hỏi vấn đáp [report/QA_van_dap.md](report/QA_van_dap.md). Bản sửa xử lý các lỗi tìm được khi chấm thử bản 15/11 (kế hoạch và danh sách lỗi: [report/FIX_PLAN.md](report/FIX_PLAN.md); thay đổi: Phụ lục A của báo cáo). Điểm quan trọng nhất: bản ghép ExHuBERT + wav2vec2-vi hơn model đơn, nhưng so với bản ghép 2 seed của chính wav2vec2-vi thì chưa phân biệt được (mục 4.5). Còn thiếu: MSSV ở trang đầu.

**Paper (sau đồ án):** trạng thái, thí nghiệm và việc tiếp theo ở [paper/HANDOFF.md](paper/HANDOFF.md); bản nháp [paper/draft.md](paper/draft.md) (Draft 7).

Phần dưới là bản tổng hợp ngày 01/11, giữ lại để tra cứu. Model tốt nhất: **UA 0,622**, ghép ExHuBERT với wav2vec2-vi, chia 5 fold theo người nói. App hiện mặc định chế độ v1 (emotion2vec), xem báo cáo 3b.6.

Mọi thứ dưới đây đã có trên `main` từ commit `1940a31`. Mỗi mục ghi file để kiểm tra lại.

## 1. Trạng thái theo rubric

| Phần rubric | Trọng số | Trạng thái | Xem ở |
|---|---|---|---|
| 5 bài báo (thế giới + trong nước) | 30% | Xong bản nộp Phần 1 | [literature/report_part1_papers.md](literature/report_part1_papers.md) |
| Demo | 20% | App v2 chạy được, có tab thời gian thực. Chưa quay video | [code/app.py](code/app.py) |
| Ablation + web app | 30% | Có số cho 6 thí nghiệm, app xong | [code/EXHUBERT.md](code/EXHUBERT.md) §5d–5f |
| Phân tích sâu + cải tiến | 20% | Có số, chưa viết thành báo cáo | như trên, và [PLAN.md](PLAN.md) §6 |

## 2. Phần 1: 5 bài báo

- **Danh sách:** ExHuBERT, EmotionThinker, Emo-DNA, PCM, SAILER, và emotion2vec là bài thứ 6.
- **Cách chọn:**
  - Tìm 2.309 bài từ 4 nguồn, cộng thêm các bài lần theo trích dẫn.
  - Chọn theo quy tắc chấm điểm có ghi rõ, không chọn theo cảm tính.
  - Có bảng các bài bị loại, kèm lý do.
- **Trong nước:** các bài trên ViSEC (Thanh et al. ICASSP 2024, Wang et al., ViP-VL, EmoDim) và danh sách dataset tiếng Việt.

| Nội dung | File |
|---|---|
| Bản nộp Phần 1 (đủ mục rubric) | [literature/report_part1_papers.md](literature/report_part1_papers.md) |
| Vì sao chọn 5 bài này, SOTA, so sánh EmotionThinker với SECap | [literature/top5_methods.md](literature/top5_methods.md) |
| Phân tích độ mạnh bằng chứng từng bài | [literature/analysis_top5.md](literature/analysis_top5.md) |
| Tóm tắt chi tiết | [literature/summaries/](literature/summaries/) (03, 09, 12–15) |
| Dataset tiếng Việt | [literature/datasets.md](literature/datasets.md) |
| Script tìm và chấm điểm bài | [literature/scripts/07_lit_search.py](literature/scripts/07_lit_search.py), [08_score_directions.py](literature/scripts/08_score_directions.py) |

## 3. Kết quả thí nghiệm

### Protocol chung

- **Chia dữ liệu:** 5 fold chia theo người nói. Một người nói không xuất hiện ở cả train và test.
- **File fold:** cố định ở [code/results/folds_visec.csv](code/results/folds_visec.csv). Mọi model dùng chung file này.
- **Chỉ số:** UA (balanced accuracy).
- **Cách so hai model:**
  - so theo cặp trên từng fold, và đếm số fold thắng;
  - khoảng tin cậy 95% tính bằng bootstrap theo người nói (1.000 lần).

### Từ zero-shot đến fine-tune (ExHuBERT)

| Bước | UA | File kết quả |
|---|---|---|
| Zero-shot | 0,387 | `exhubert_zeroshot.csv` |
| Hiệu chỉnh đầu ra cho tiếng Việt | 0,424 | `exhubert_calibration.csv` |
| Linear probe trên embedding | 0,549 | `exhubert_layer_probe.csv` |
| **Fine-tune** | **0,595 ± 0,058** (thắng emotion2vec cả 5/5 fold) | `exhubert_finetune_preds.csv` |

Các file nằm trong [code/results/](code/results/). Mô tả từng bước ở [code/EXHUBERT.md](code/EXHUBERT.md) §5–5d.

### Chia theo câu và so với các bài đã công bố

- Các bài đã công bố trên ViSEC chia dữ liệu **theo câu**, nên cùng một người nói có mặt ở cả train và test.
- Chạy lại ExHuBERT theo cách chia đó thì UA tăng từ 0,595 lên **0,694**. Riêng cách chia đã cộng thêm khoảng 10 điểm.
- Kết quả: `exhubert_finetune_utt_preds.csv`. Bảng so với các bài ở [code/EXHUBERT.md](code/EXHUBERT.md) §5d.

### E1: giọng đọc trung tính có bị đoán là kích động không

- **Cách làm:** chạy ExHuBERT zero-shot trên hai bộ giọng đọc trung tính:
  - VIVOS;
  - FLEURS, cùng 149 câu đọc bằng tiếng Việt, tiếng Anh và tiếng Quan Thoại.
- **Kết quả:** bị đoán là kích động nhiều nhất khi:
  - câu ngắn (nguyên câu 2–4%, cắt còn 3 giây 13–27%);
  - đổi người nói hoặc bộ dữ liệu (VIVOS 57%, FLEURS-vi 24%).
- **Thanh điệu** chỉ đẩy lên khoảng 10–13 điểm so với tiếng Anh.
- File: `exhubert_neutral_reference.csv`. Chi tiết ở [code/EXHUBERT.md](code/EXHUBERT.md) §5e.

### Ablation (so với ExHuBERT fine-tune, cùng fold)

| Hệ thống | UA | Chênh lệch UA gộp [KTC 95%] | Fold thắng |
|---|---|---|---|
| ExHuBERT fine-tune (mốc) | 0,595 | — | — |
| + nhánh cao độ, linear, chuẩn hoá theo câu | 0,595 | −0,003 [−0,013; +0,010] | 3/5 |
| + nhánh cao độ, CNN, chuẩn hoá theo câu | 0,595 | −0,002 [−0,016; +0,013] | 2/5 |
| + nhánh cao độ, CNN, chuẩn hoá theo người nói | 0,603 | +0,005 [−0,005; +0,023] | 4/5 |
| wav2vec2-base tiếng Anh | 0,568 | −0,026 [−0,046; −0,009] | 0/5 |
| wav2vec2-base tiếng Việt | 0,599 | +0,004 | 3/5 |
| **Ghép ExHuBERT + wav2vec2-vi** | **0,622** | **+0,032 [+0,012; +0,043]** | **5/5** |

**Kết luận:**
- **Nhánh cao độ:** chỉ biến thể chuẩn hoá theo người nói nhích lên, và chưa có ý nghĩa thống kê.
- **Pretrain tiếng Việt:** tốt hơn pretrain tiếng Anh rõ ràng, +0,032 và thắng 5/5 fold.
- **Ghép hai model:** là cải tiến duy nhất có ý nghĩa thống kê.
- **GPU:** đã dừng chạy thêm, vì các hướng còn lại khó cải thiện thêm.

| Nội dung | File |
|---|---|
| Kết quả và phân tích | [code/EXHUBERT.md](code/EXHUBERT.md) §5f |
| Bảng so sánh đầy đủ (recall từng lớp, vùng miền) | [code/results/finetune_comparison.csv](code/results/finetune_comparison.csv) |
| Script fine-tune | [17_finetune_exhubert.py](code/scripts/17_finetune_exhubert.py), [19_finetune_wav2vec2.py](code/scripts/19_finetune_wav2vec2.py), [finetune_common.py](code/scripts/finetune_common.py) |
| Script so sánh | [20_compare_finetune.py](code/scripts/20_compare_finetune.py) |

## 4. Demo: web app

[code/app.py](code/app.py) (Gradio) vẽ đường cảm xúc theo thời gian và đường cao độ. App có hai tab:

- **Phân tích file / ghi âm:** tải file lên hoặc ghi âm trực tiếp.
- **Thời gian thực:** nói vào micro, kết quả cập nhật liên tục. Cả hai chế độ cập nhật mỗi 1 giây.

App có hai model:

| Model | Cách chạy | Cửa sổ / bước | Cần file |
|---|---|---|---|
| v2: ExHuBERT fine-tune | trên toàn bộ người nói, trừ speaker 2 và 15 | 3 s / 1 s | `code/models/exhubert_finetuned.pt` (673 MB, **không có trong git**, Nhân gửi qua Drive) |
| v1: emotion2vec + LogisticRegression (mặc định) | phân loại trên embedding | 2 s / 0,25 s | có sẵn trong repo |

- **Hai câu mẫu** ở [code/examples/](code/examples/): ghép neutral → angry → neutral của speaker 2 và speaker 15.
- **Model nào bắt được đoạn angry:**
  - v2 bắt được cả hai câu.
  - v1 bỏ sót câu của speaker 15.
- **Hướng phát triển:** nhận dạng nhiều người nói bằng FastDiar, ghi ở [PLAN.md](PLAN.md) §6.7.

## 5. Cách kiểm thử lại

```bash
git pull
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt

# 1. App (cần model v2 từ Drive ở code/models/; không có thì chọn chế độ v1)
cd code && python app.py                  # http://127.0.0.1:7860
#    → thử 2 câu mẫu; tab "Thời gian thực" để nói vào micro

# 2. Tính lại bảng ablation từ các file dự đoán (CPU, vài phút, không cần GPU)
python scripts/20_compare_finetune.py                          # so với ExHuBERT
python scripts/20_compare_finetune.py w2v2_en_finetune_preds.csv   # so vi với en
```

- **Kết quả mong đợi:** số in ra khớp bảng ở mục 3. Nếu lệch, báo lại trong nhóm.
- **Chạy lại fine-tune:** chỉ làm khi thật cần, vì mỗi lần mất khoảng 4 giờ GPU Kaggle cho 5 fold. Cách chạy ghi ở [code/EXHUBERT.md](code/EXHUBERT.md) §4 và §5d.
- **Dữ liệu ViSEC:** không có trong git. Tải bằng `scripts/00_download_visec.py` rồi `01_extract_wavs.py`.

## 6. Việc còn lại

| Việc | Người | Hạn |
|---|---|---|
| Phần 0, 1, 5 báo cáo (5 gồm hạn chế + hướng phát triển); ghép báo cáo | Nhân | 12/11 |
| Phần 2 (demo) + 3b (app) báo cáo; video demo ≤ 3 phút | Vỹ | 12/11 (video 13/11) |
| Phần 3a (ablation) + 4 (phân tích sâu, cải tiến) báo cáo | Quang | 12/11 |
| Slide 12–15 trang | Nhân + cả nhóm | 14/11 |
| Gửi `exhubert_finetuned.pt` qua Drive cho nhóm | Nhân | sớm nhất |
| Cập nhật trạng thái task của mình ở [TASKS.md](TASKS.md) | Vỹ, Quang | 03/11 |

Phân công theo [TASKS.md](TASKS.md). Nếu cần đổi, nhắn trong nhóm.
