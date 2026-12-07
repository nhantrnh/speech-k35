# Bàn giao giữa các session (29/11/2026, 02:30)

Đọc file này trước tiên khi mở session mới. Nó tóm tắt mọi thứ đã làm, trạng thái hiện tại, quy tắc làm việc và việc tiếp theo. Chi tiết nằm ở các file được dẫn link.

## Trạng thái nhanh (29/11, 02:30)

| Mảng | Trạng thái |
|---|---|
| Đồ án môn | **Đã nộp 15/11.** Chờ vấn đáp. Còn treo: video demo, repo private (§1a) |
| Paper: thí nghiệm ViSEC | 3 seed xong và đã phân tích; seed 3, 4 đang chạy trên Kaggle (4/12 kernel xong); wav2vec2-en seed 1, 2 xong |
| Paper: THAI-SER | **Xong 3 seed (42, 1, 2) ngày 06/12**; D_TH = +0,001 [−0,004; +0,007] → không phân biệt được (script 52); số đã điền vào draft. Xem đoạn "THAI-SER seed 1, 2 xong" ở §8 |
| Paper: bản nháp | [draft.md](draft.md) bản 4, đủ các mục, chờ số THAI-SER và 5 seed; đã qua 2 review ngoài + `advisor-review` |
| Chưa commit | draft.md, OUTLINE.md, HANDOFF.md, `finetune_common.py` (DATASET), `40_thaiser_folds.py`, `folds_thaiser.csv`, 2 file dự đoán wav2vec2-en seed 1, 2 |
| Người dùng cần làm | xin JTES / MSP-Podcast, gửi PDF Wu et al. 2023, xác nhận hạn Interspeech (§10) |

## 1. Bối cảnh

- **Môn học:** Xử lý tiếng nói, cao học HCMUS (HP3). Đề tài: nhận dạng cảm xúc tiếng nói (SER) tiếng Việt trên ViSEC. Nhóm 3 người: Nhân (người dùng, trưởng nhóm), Vỹ, Quang.
- **Đồ án môn: đã nộp 15/11/2026.** Bản nộp: [report/report_full.pdf](../report/report_full.pdf), [report/slides.pdf](../report/slides.pdf). Câu hỏi vấn đáp: [report/QA_van_dap.md](../report/QA_van_dap.md). Lưu ý khi vấn đáp: hai ý trong báo cáo đã bị kết quả sau này sửa: (1) "+0,032" là so với model yếu hơn, so với model mạnh hơn chỉ khoảng +0,014; (2) sửa phần đệm không làm UA tăng nhất quán.
- **Việc đang làm: viết paper** sau đồ án, nhắm **Interspeech 2027** (regular paper 4 trang nội dung, 2 cột, + tối đa 2 trang tài liệu tham khảo; template LaTeX chính thức kèm .bib; double-blind; bắt buộc mục *Generative AI Use Disclosure* trước References; Acknowledgments chỉ ở bản camera-ready). Hạn nộp **9/2/2027** (cập nhật bài đến 16/2), báo kết quả **2/6/2027**; hội nghị 29/8–2/9/2027, São Paulo. Các ngày lấy từ trang tổng hợp và một bản review dẫn trang chính thức; nên đối chiếu lại trên interspeech2027.org.

### 1a. Đồ án môn: đề bài, yêu cầu nộp, thành phần, trạng thái

**Đề bài:** chọn một bài toán xử lý tiếng nói; nhóm chọn **SER tiếng Việt trên ViSEC** (5.280 câu, 147 người nói, 4 cảm xúc, CC-BY-4.0, HF `Dennis290/ViSEC`). Hạn nộp CN 15/11/2026, 23:59.

**Rubric chính thức và thành phần đã nộp:**

| Phần | Trọng số | Yêu cầu | Nhóm đã làm | Ở đâu |
|---|---|---|---|---|
| 1 | 30% | ≥ 5 bài Q1/Q2 hoặc hội nghị A/A*, 3–5 năm gần đây, cả thế giới và trong nước; đọc, tóm tắt, phân tích ưu/nhược | 5 + 1 bài (ExHuBERT, emotion2vec, EmotionThinker, PCM, SAILER…) theo template của thầy (bài toán → khoảng trống → giải pháp → kết quả → take-away → hướng tiếp), bảng so sánh chung, phần trong nước (ViSEC, VLSP 2025). ICASSP là hạng B nên chỉ ở phần trong nước | [literature/report_part1_papers.md](../literature/report_part1_papers.md), Phần 1 báo cáo |
| 2 | 20% | Chạy demo (được dùng code có sẵn) | emotion2vec + LogisticRegression (UA 0,529), ExHuBERT trên ViSEC (zero-shot 0,387 → fine-tune 0,595) | Phần 2 báo cáo |
| 3 | 30% | Hướng nghiên cứu (ablation) **hoặc** ứng dụng (web/app chạy được) | **Cả hai.** 3a: 7 ablation (tầng emotion2vec, 4 cách dùng ExHuBERT, chia theo người nói/câu, E1, nhánh cao độ, ngôn ngữ pretrain, ghép model). 3b: app Gradio [code/app.py](../code/app.py) (ghi âm/upload → đường cảm xúc theo thời gian, tab thời gian thực; chế độ v2 dùng ExHuBERT fine-tune, file `code/models/exhubert_finetuned.pt` 674 MB không có trong git) | Phần 3a, 3b báo cáo |
| 4 | 20% | Phân tích sâu một giải pháp + đề xuất cải tiến (hoặc hoàn thiện app) | ExHuBERT: phân tích lỗi (ma trận nhầm lẫn, độ dài câu, người nói, calibration), nguyên nhân, kiểm chứng lỗi phần đệm (cosine), cải tiến: ghép với wav2vec2-vi (UA 0,622), đề xuất gộp frame đúng | Phần 4 báo cáo |

**Sản phẩm đã nộp:** báo cáo [report/report_full.pdf](../report/report_full.pdf) (24 trang; nguồn `report/report.md` + `literature/report_part1_papers.md`), slide [report/slides.pdf](../report/slides.pdf) (13 slide, có ghi chú người trình bày), code trong repo. Phân công: Nhân (Phần 0, 1, 5, ghép báo cáo), Vỹ (Phần 2, 3b, app), Quang (Phần 3a, 4). Kế hoạch và phân công gốc: [PLAN.md](../PLAN.md), [TASKS.md](../TASKS.md); tổng hợp: [PROGRESS.md](../PROGRESS.md).

**Trạng thái sau khi nộp:**
- Đã nộp đủ; chờ **vấn đáp** (chuẩn bị: [report/QA_van_dap.md](../report/QA_van_dap.md); nhớ hai ý đã bị sửa ở trên).
- Chưa làm: **video demo ≤ 3 phút (F3)**; **repo vẫn private (N5)** nên link trong báo cáo không mở được (cần người dùng chọn: public / thêm thầy làm collaborator / gửi zip); danh mục tài liệu chung cuối bài (N4, Q7/V8); ghi chú transductive ở 3a.5 (Q4, đã có trong QA câu 8); thảo luận Phần 5 (N6); kiểm tra fold 0 trong script 04, 07 (Q9).

## 2. Quy tắc làm việc (bắt buộc)

- **Chưa commit khi người dùng chưa duyệt.** Sửa xong để ở working tree, báo người dùng; chỉ commit sau "ok". Commit message tiếng Anh, đứng tên `nhantrnh` (repo cá nhân, đã đặt sẵn qua includeIf), **không** thêm co-author hay dòng "generated by Claude".
- Trước `gh` trên repo này: `gh auth switch --user nhantrnh` (git push tự dùng đúng token). Repo: `github.com/nhantrnh/speech-k35` (**private**; mở public hay thêm collaborator chỉ khi người dùng đồng ý rõ).
- **Không chạy nặng trên máy local** ("đừng chạy local lag máy t"): GPU trên Kaggle; trên máy chỉ phân tích CPU nhẹ.
- **Kaggle:** mỗi đợt chỉ 1–2 tài khoản (mỗi tài khoản tối đa 2 kernel GPU cùng lúc, khoảng 30 giờ/tuần). Đang dùng tài khoản A và tài khoản B. **Không** dùng tài khoản C, tài khoản D. **Không in key ra.**
- Trước khi tốn GPU: đọc lại code, chạy thử nhỏ, phân tích lỗi; người dùng duyệt rồi mới chạy.
- Mọi kết luận theo quy tắc chốt trước (PROPOSAL §3.6): "A hơn B" chỉ khi dương ở mọi seed trên mọi góc nhìn (toàn bộ, bỏ speaker 0, fold 0/2/3/4); KTC bootstrap theo người nói chỉ để mô tả. Phân tích hậu kiểm phải ghi rõ là hậu kiểm.
- Trả lời người dùng bằng tiếng Việt; paper viết tiếng Anh. Trước khi nộp, nhóm phải tự viết lại bản nháp theo giọng của mình.

## 3. Môi trường (máy mới từ 28/11, user `nhant-sn`)

| Thứ | Ở đâu |
|---|---|
| Repo | `/Users/nhant-sn/Downloads/MS_HCMUS/Study/HP3/Speech/CK` |
| Python | `.venv` (Python 3.11, torch 2.14.1, pandas, sklearn, matplotlib, librosa, pyarrow, huggingface_hub) |
| Kaggle CLI | `~/.cache/speech-k35/kgenv/bin/kaggle` (CLI 2.2.5) |
| Thông tin đăng nhập Kaggle | `~/.cache/speech-k35/kg/<tài khoản>/kaggle.json` (dựng từ thư mục key cá nhân, không nằm trong repo) |
| Hàng đợi kernel đợt 6 | `~/.cache/speech-k35/k9/`: `watch.sh` (nohup, tối đa 2 kernel/tài khoản), `state/`, `watch.log`, kết quả tải về ở `out/<kernel>/` |
| Đặc trưng npz (gitignore) | `code/results/features/` (35 file: seed 42, 1, 2) |
| Tạo kernel | `python3 code/kaggle/make_kernel.py <outdir> <user/slug> '<jobs json>' ['<options json>']` (nhúng code từ HEAD đã commit) |
| Skill review paper | đã cài vào `~/.claude-salesnow/skills/` (`advisor-review`, `kill-argument`, `research-paper-writing`, `repo-freshness`, `pyspark-expert`); dùng được từ session mới, ví dụ `/advisor-review paper/draft.md` |

Lưu ý: thư mục scratchpad trong `/private/tmp` bị xoá khi đổi máy/khởi động lại; đừng để công cụ quan trọng chỉ ở đó.

## 4. Câu chuyện của paper (hiện tại)

**Tên tạm:** *Combining an Emotion-Oriented Encoder with wav2vec 2.0 for Speech Emotion Recognition: Small, Consistent Gains That a Single Seed Can Hide.*

**Không đề xuất phương pháp mới.** Ba đóng góp:
1. Ghép ExHuBERT (encoder hướng cảm xúc) với wav2vec 2.0 base hơn encoder mạnh hơn một cách nhất quán; mức tăng tương tự với bản tiếng Việt và tiếng Anh; ensemble hai lần chạy của **cùng** encoder không tăng (đối chứng mới).
2. Trung bình xác suất là đủ; ghép đặc trưng, stacking, router, chuẩn hoá theo người nói không hơn.
3. Độ lệch do seed cùng cỡ hiệu ứng; seed pilot (42) cho 3 kết luận không đứng vững khi thêm seed, và KTC bootstrap của một seed không lộ ra điều đó.

**Hai bộ dữ liệu:** ViSEC (tiếng Việt, hồi cứu: một số quyết định đưa ra sau khi thấy seed 42 và fold 1) và **THAI-SER** (tiếng Thái, xác nhận: protocol chốt trước khi chạy).

## 5. Kết quả chính đến nay (ViSEC, 3 seed: 42, 1, 2)

| | Seed 42 / 1 / 2 | Trung bình |
|---|---|---|
| ExHuBERT (`masked_mean`) | 0,581 / 0,571 / 0,577 | 0,576 |
| wav2vec2-base-vi (không đệm) | 0,611 / 0,588 / 0,577 | 0,592 |
| wav2vec2-base tiếng Anh | 0,551 / 0,543 / 0,537 | 0,544 |
| Trung bình xác suất ExHuBERT + vi | 0,614 / 0,604 / 0,599 | **0,606** |
| Ghép − model tốt hơn (partner vi) | +0,003 / +0,016 / +0,022 | **+0,014**, nhất quán |
| Ghép − model tốt hơn (partner en) | +0,012 / +0,012 / +0,012 | **+0,012**, nhất quán |
| Ensemble cùng encoder (6 cặp seed) − model tốt hơn | −0,013 … +0,008 | **+0,000** |
| Ghép đặc trưng (concat + MLP) − ghép xác suất cùng checkpoint | −0,001 / +0,006 / −0,016 | −0,004 |
| Ghép đặc trưng − đầu một encoder train y hệt | +0,007 / +0,014 / +0,014 | +0,012, nhất quán |
| Stacking / router / trung bình có trọng số − trung bình xác suất | | ≤ +0,004, không nhất quán |
| Chuẩn hoá theo người nói − trung bình xác suất | −0,072 / −0,070 / −0,070 | −0,071 |
| Sửa phần đệm (wav2vec2-vi) | +0,018 / +0,005 / −0,011 | +0,004, không nhất quán |

**Cập nhật 29/11 (từ việc sửa báo cáo đồ án, xem report/FIX_PLAN.md):** đối chứng ghép cùng encoder **không** đồng nhất +0,000: ExHuBERT/wav2vec2-vi (6 cặp) +0,000, nhưng wav2vec2-en (3 cặp: 42+1, 42+2, 1+2) +0,015 / +0,006 / +0,014, ngang B3-en − B1 (+0,012). Đóng góp 1 của paper chỉ đứng cho cặp ExHuBERT + vi; cặp + en chưa tách được khỏi hiệu ứng ghép seed. Ngoài ra B2 − B1 qua 3 seed = +0,030 / +0,018 / +0,000 (beats=True trong step5_seed_pairs.csv), nên câu "wav2vec2-vi ngang ExHuBERT" chỉ đúng ở 1 seed. Bảng đầy đủ: code/results/report_recheck.md.

Chi tiết: [PROPOSAL.md](PROPOSAL.md) §5.3–5.7, [PILOT_AB.md](PILOT_AB.md). Phân tích lỗi: hai encoder bất đồng 34% câu (hai seed cùng encoder: 19%); ghép sửa đúng khoảng 400–440 câu, làm sai 320–375; lợi ích rải đều trên nhiều người nói, không nằm ở speaker 0.

**Ký hiệu hệ thống** (dùng trong script, PROPOSAL, tên file kết quả):

| Ký hiệu | Nghĩa | File dự đoán (`code/results/`, thêm `_seed<s>` nếu seed ≠ 42) |
|---|---|---|
| B0 | ExHuBERT, gộp frame cũ (đệm), 4 epoch | `exhubert_finetune_last_preds.csv` |
| B1 | ExHuBERT, `masked_mean`, 4 epoch | `exhubert_finetune_pool_masked_mean_last_preds.csv` |
| B0' | wav2vec2-base-vi, đệm, 9 epoch | `w2v2_vi_finetune_last_preds.csv` |
| B2 | wav2vec2-base-vi, không đệm (`masked_mean`), 9 epoch | `w2v2_vi_finetune_pool_masked_mean_last_preds.csv` |
| EN | wav2vec2-base tiếng Anh, không đệm, 9 epoch | `w2v2_en_finetune_pool_masked_mean_last_preds.csv` |
| B2' / B3 / B3-en | trung bình xác suất B0+B0' / B1+B2 / B1+EN | tính trong script 29, 33 |
| B1r, B2r, B3r | như B1, B2, B3 nhưng tính lại từ checkpoint fp16 đã lưu | `fusion_recomputed_<X>[_seed<s>]_preds.csv` |
| H-ex, H-vi, H-en | đầu MLP train trên embedding đóng băng của một encoder | `fusion_train_<X>...`, `fusion_val_<X>...` |
| B4, B4-en | concat embedding ExHuBERT + vi (hoặc en) + MLP | như trên |
| A1, A2, A3; *-sn | trung bình có trọng số, stacking, router; chuẩn hoá theo người nói | script 33 |

## 6. Các file paper

| File | Vai trò | Trạng thái |
|---|---|---|
| [draft.md](draft.md) | **Bản nháp paper** (tiếng Anh, khung 4 trang, đủ các mục) | Bản 4, chưa commit; chỗ **[TH]** chờ số THAI-SER; số ViSEC sẽ đổi sang 5 seed |
| [OUTLINE.md](OUTLINE.md) | Dàn ý, câu chữ được phép dùng, bảng/hình dự kiến | Bản 2 (ViSEC + THAI-SER), chưa commit |
| [PROPOSAL.md](PROPOSAL.md) | Kế hoạch gốc + nhật ký kết quả bước 1–5 | Đã commit; chưa gộp PILOT_AB và PLAN_C |
| [PILOT_AB.md](PILOT_AB.md) | Thử ghép thông minh hơn, chuẩn hoá người nói, đối chứng ensemble cùng encoder | Đã commit |
| [PLAN_C.md](PLAN_C.md) | Mở rộng nhiều bộ dữ liệu: danh sách EmoSet++, ứng viên, protocol THAI-SER, **quy tắc báo cáo đối chứng cùng encoder (chốt trước)** | Đã commit |
| [related_work_notes.md](related_work_notes.md) | Ghi chú đọc Wang 2022, PARROT, Atmaja & Sasou | Đã commit; còn thiếu Wu et al. 2023 |
| [figures/fig1_seed_differences.png](figures/fig1_seed_differences.png) | Hình 1 (ViSEC) | Đã commit; cần thêm THAI-SER |

Hai bản review bên ngoài (28–29/11) và một lượt `advisor-review` đã được áp vào draft 4. Các vấn đề còn lại cần dữ liệu: **Δ = mức tăng khác encoder − mức tăng cùng encoder, kèm KTC bootstrap** (khi đủ 5 seed), và số THAI-SER.

## 7. Scripts chính (`code/scripts/`)

| Script | Việc |
|---|---|
| `finetune_common.py`, `17_finetune_exhubert.py`, `19_finetune_wav2vec2.py` | Fine-tune 5 fold. Env: `POOL`, `EPOCHS`, `KEEP=last`, `SEED`, `SAVE_FOLDS`, `BACKBONE=vi|en`, **`DATASET=visec|thaiser`** (mới, chưa commit; mặc định visec, tên file cũ không đổi) |
| `25`, `29_seeds_compare.py` | So sánh các hệ thống qua seed (bootstrap, quy tắc 3.6) |
| `26_extract_fold_features.py`, `27_fusion.py`, `30_step4_seeds.py` | Trích đặc trưng trên GPU, ghép đặc trưng (CPU), so sánh qua seed |
| `31_error_analysis.py`, `32_figure_seeds.py`, `33_pilot_ab.py` | Phân tích lỗi, Hình 1, thử A/B |
| `40_thaiser_folds.py` | Chọn câu THAI-SER theo protocol, tạo `code/results/folds_thaiser.csv` (8.375 câu, 160 diễn viên, 80 session; 5 fold theo session + 8 fold của paper gốc). **Chưa commit** |

## 8. GPU đang chạy (đợt 6, khởi động 28/11 17:00)

12 kernel, code ở commit `1460850`:
- **Xong (mã 0):** `speech-k35-s6-en-seed1` (tài khoản A), `-en-seed2` (tài khoản B): wav2vec2-en seed 1, 2; file dự đoán đã chép vào `code/results/` (chưa commit). `speech-k35-s6-seed3-f0`, `-seed4-f0`.
- **Đang chạy / chờ:** `seed3-f1..f4` (tài khoản A), `seed4-f1..f4` (tài khoản B); mỗi kernel chạy B1, B2, B0, B0' cho 1 fold. Dự kiến xong khoảng tối 29/11.
- **Kiểm tra:** `tail ~/.cache/speech-k35/k9/watch.log`; `ps aux | grep watch.sh`. Nếu watcher chết: chạy lại `nohup bash ~/.cache/speech-k35/k9/watch.sh &` (trạng thái giữ trong `state/`).
- **Job của một kernel seed** (để dựng lại y hệt; `k` = fold, `s` = seed; một kernel một fold vì ExHuBERT không giải phóng hết bộ nhớ GPU giữa các fold):
  ```python
  b = {'FOLDS': k, 'KEEP': 'last', 'SEED': s}; sv = '/kaggle/working/results'
  jobs = [
   {'script': '17_finetune_exhubert.py', 'env': {**b, 'POOL': 'masked_mean', 'EPOCHS': '4', 'SAVE_FOLDS': sv}},
   {'script': '19_finetune_wav2vec2.py', 'env': {**b, 'BACKBONE': 'vi', 'POOL': 'masked_mean', 'EPOCHS': '9', 'SAVE_FOLDS': sv}},
   {'script': '17_finetune_exhubert.py', 'env': {**b, 'POOL': 'mean', 'EPOCHS': '4'}},
   {'script': '19_finetune_wav2vec2.py', 'env': {**b, 'BACKBONE': 'vi', 'POOL': 'mean', 'EPOCHS': '9'}}]
  # python3 code/kaggle/make_kernel.py <outdir> <acct>/speech-k35-s6-seed<s>-f<k> "<jobs json>"
  # KAGGLE_CONFIG_DIR=~/.cache/speech-k35/kg/<acct> ~/.cache/speech-k35/kgenv/bin/kaggle kernels push -p <outdir> --accelerator NvidiaTeslaT4
  ```
  Trích đặc trưng (script 26) phải chạy trên **cùng tài khoản** với kernel chứa checkpoint (`kernel_sources` chỉ mount được kernel private cùng tài khoản); options `{"sources": [...5 kernel fold...], "extra": [file dự đoán B1, B2 của seed đó]}`. Không nhúng file `*_preds.csv` mà job fine-tune sẽ ghi (run_cv sẽ "chạy tiếp" từ file đó). Output trong thư mục con cần `--file-pattern` khi tải.
- **Sau khi xong:** chép `out/*/results/*_preds.csv` vào `code/results/`; trích đặc trưng seed 3, 4 (script 26, `RUN_SEED`, `ENCODERS=exhubert,vi`) và B4-en seed 1, 2 nếu cần; chạy lại 29, 30, 31, 32 với 5 seed; tính Δ theo quy tắc trong PLAN_C. Ghi nhận: log fold 0 của seed 3, 4 có in UA (đã khai trong PLAN_C).


**THAI-SER, kiểm pipeline (đã duyệt 29/11):** code ở commit `ad4a79a` (41_thaiser_prepare, 42_thaiser_probe; PLAN_C đã chốt HOLDOUT=none và cặp chính ExHuBERT + wav2vec2-base). Kernel `speech-k35-th-probe` dựng sẵn ở `~/.cache/speech-k35/k10/th_probe_<acct>/`; `k10/th_waiter.sh` (nohup) đẩy đúng một lần lên tài khoản trống chỗ trước, theo dõi rồi tải output về `k10/out/th_probe/`; log `k10/th_waiter.log`. Tiêu chí: UA probe ≥ 0,50 (w2v2_en, exhubert), xáo nhãn 0,25 ± 0,03. Đạt thì lập kế hoạch fine-tune (khoảng 50 giờ GPU) gửi người dùng duyệt. Lưu ý: push có thể báo "Maximum batch GPU session" mà vẫn tạo kernel (seed3-f3, 29/11); state của watcher k9 cho s3f3 đã sửa tay thành running.


**THAI-SER fine-tune (duyệt 29/11, commit `4059514`):** cách chia `SPLIT=cross` (tách session; phần ứng tác tách thêm tình huống; xem PLAN_C "Cách chia, chốt 29/11"), HOLDOUT=none, KEEP=last, ExHuBERT masked_mean 4 epoch + wav2vec2-base (en) không đệm 9 epoch. 15 kernel đã dựng sẵn ở `~/.cache/speech-k35/k11/th_s<seed>_f<k>/` (mỗi kernel 1 fold, cả 2 encoder, 1,9–3,1 giờ T4). Đang chạy **chỉ seed 42** qua `k11/watch.sh` (log `k11/watch.log`, output từng kernel ở `k11/out/<tên>/`); seed 1, 2 chờ quota tuần sau và lần duyệt mới. Gộp 5 fold bằng `code/scripts/45_merge_folds.py`. Điểm dừng PLAN_C: UA của B1/B2 dưới 0,576 thì dừng tìm lỗi trước khi chạy seed tiếp. Phát hiện quan trọng: phần kịch bản THAI-SER chỉ 3 câu thoại đọc với mọi cảm xúc (không lộ nội dung); phần ứng tác lộ theo vai/tình huống (code/results/thaiser_leakage.md).


**ViSEC 5 seed xong (29/11 12:00):** seed 3, 4 gộp bằng `46_merge_visec_folds.py` (kiểm chặt). `SEEDS=42,1,2,3,4 python code/scripts/29_seeds_compare.py` ghi `step5_seed_*_s42-1-2-3-4.csv` (file 3 seed không đổi). B3 − B2 (ghép − model đơn tốt hơn) = +0,003 / +0,016 / +0,022 / +0,011 / +0,011, TB +0,013 ± 0,007, dương mọi seed mọi góc nhìn. B2 − B1 TB +0,020 (wav2vec2-vi hơn ExHuBERT). **Δ chính theo PLAN_C** (`47_delta.py` → `delta_5seeds.md`): +0,010 [+0,004; +0,024] toàn bộ, +0,016 bỏ spk 0, +0,012 fold 0234 → "khác encoder bổ sung hơn ensemble cùng encoder" cho cặp ExHuBERT + vi. Hậu kiểm ghép khác seed: +0,012 [+0,005; +0,025]. Với wav2vec2-en (3 seed) Δ gần 0 ở toàn bộ dữ liệu: giới hạn kết luận ở cặp + vi. Chưa trích đặc trưng seed 3, 4 (script 26) cho B4.


**THAI-SER seed 42 xong (29/11 16:31):** gộp bằng 45 (đủ kiểm), phân tích bằng `48_thaiser_results.py` → `code/results/thaiser_results.md`. UA gộp: B1 0,923, EN 0,918, B3-en 0,927; g_cross = +0,005 [−0,001; +0,009] (kịch bản 0,945/0,943, ứng tác 0,832/0,812). Điểm dừng đạt. UA rất cao vì phần kịch bản là giọng diễn đồng thuận cao (UA tăng theo độ đồng thuận 0,889 → 0,980); baseline thời lượng 0,379; không thấy rò rỉ. Hệ quả: hiệu ứng trần, mức tăng khi ghép bị nén. Δ cần seed 1, 2 (10 kernel đã dựng ở k11/th_s1_*, th_s2_*), chờ quota tuần sau và người dùng duyệt.


**Phát hiện sau review Draft 5 (29/11, hậu kiểm; [ensemble_vs_ensemble.md](../code/results/ensemble_vs_ensemble.md)):** Δ chốt trước so mỗi bản ghép với **model tốt hơn trong cặp**. Với hai lần chạy cùng encoder, model tốt hơn là lần chạy may mắn hơn (wav2vec2-vi: E[max] − TB = +0,009), nên g_same bị kéo xuống và Δ bị phóng đại. So thẳng bản ghép với bản ghép cùng cỡ (2 model): (ExHuBERT + vi) − (2 seed vi) = +0,0035 [−0,004; +0,021] toàn bộ, +0,010 [−0,001; +0,022] bỏ speaker 0; ghép 2 seed vi − 1 seed vi = +0,009 [+0,007; +0,012]. Phần lớn mức tăng của ghép khác encoder là mức tăng của ghép nói chung. Δ chốt trước vẫn báo đúng như đã chốt, nhưng không còn là bằng chứng chính cho tính bổ sung.


**Paper, trạng thái 30/11:** câu chuyện đổi thành bài phương pháp/kết quả âm (người dùng chọn 29/11). **Draft 7** (`paper/draft.md`): kết quả chính là phép so bản ghép cùng cỡ D = (ExHuBERT⊕vi) − (vi⊕vi) = +0,003 [−0,004; +0,021] → không phân biệt được; mốc "model tốt hơn" bị lệch (Eq. 4: Δ = D + b_B − ½[g_same(A) − g_same(B)], Δ chốt trước +0,010). Mọi số có nguồn ở `code/scripts/50_paper_numbers.py` → `code/results/paper_numbers.md` (và 47, 49). "Một seed không đủ": 11/35 (theo dấu), 10/35 (theo KTC), seed 42 không nổi bật. Đã qua review: advisor-review (4/10 ở Draft 5), soát số liệu, và 3 skill của iam-Dylan/research-skills (paper-claim-audit, experiment-audit, kill-argument + citation-audit) trên Draft 6. Còn: [TH] chờ THAI-SER seed 1, 2 (phép so cùng cỡ cho THAI-SER đã chốt trong PLAN_C, commit 78aed2c); TODO trích dẫn [13], best-of-n bias, Wu [6], xác minh [3] [4] [10]; vẽ lại Hình 1; OUTLINE.md lạc hậu; chuyển LaTeX.


**THAI-SER seed 1, 2 xong (06/12):** 10 kernel `speech-k35-th-s{1,2}-f*` chạy 05/12 00:49 → 13:51 (hàng đợi `~/.cache/speech-k35/k11/watch_s12.sh`). Lưu ý: 03:13 ngày 05/12 cả hai tài khoản báo hết quota tuần cũ; quota mới reset 07:00 sáng thứ Bảy (giờ VN), watcher tự đẩy tiếp. Gộp bằng 45 (đủ kiểm), 48 chạy lại cho 3 seed, **52_thaiser_equal_size.py** tính phép so cùng cỡ đúng như PLAN_C chốt 29/11 → `code/results/thaiser_equal_size.md`. Kết quả (toàn bộ, 4.735 câu, 160 người nói): A 0,925 ± 0,004, EN 0,920 ± 0,004, A⊕EN 0,928 ± 0,001, A⊕A 0,927, EN⊕EN 0,921; M = ExHuBERT; **D_TH = +0,001 [−0,004; +0,007] → không phân biệt được**; A⊕A − A +0,002 [+0,000; +0,004]; cross − EN⊕EN +0,007 [+0,002; +0,011]; g_cross từng seed +0,005/+0,006/−0,000; Δ (quy tắc cũ) +0,004 [−0,000; +0,008] → không đạt. Draft: đã thay mọi chỗ [TH] (Bảng 1, §4.6, Abstract, Limitations, Conclusion).

**Sang máy khác (30/11):** `~/.cache/speech-k35/` (Kaggle CLI, key, kernel dựng sẵn k9/k10/k11, watcher) KHÔNG nằm trong git và key không được đưa lên. Trên máy mới: cài kaggle CLI, dựng `kg/<acct>/kaggle.json` từ file key của người dùng (không in key), rồi dựng lại 10 kernel THAI-SER seed 1, 2 bằng `code/kaggle/make_kernel.py` với `ref` = commit `4059514` (lệnh dựng: vòng lặp trong hội thoại 29/11; job = 17_finetune_exhubert (EPOCHS 4) + 19_finetune_wav2vec2 (BACKBONE en, EPOCHS 9), env DATASET=thaiser SPLIT=cross HOLDOUT=none KEEP=last POOL=masked_mean SEED=s FOLDS=k; options prep [41_thaiser_prepare.py], files [folds_thaiser.csv, folds_thaiser_cross.csv]); hàng đợi theo mẫu `k11/watch.sh` (kiểm kernel đã tồn tại trước khi push). Kết quả seed 42 và mọi file preds đã ở code/results/. Embedding THAI-SER (thaiser_emb_*.npz, ~100 MB) bị gitignore; tải lại từ output kernel `tài khoản B/speech-k35-th-probe` nếu cần chạy lại 43.

## 9. Việc tiếp theo (theo thứ tự)

1. **Chờ người dùng duyệt commit:** draft.md (bản 4), OUTLINE.md (bản 2), `finetune_common.py` (DATASET), `40_thaiser_folds.py` + `folds_thaiser.csv`, 2 file dự đoán wav2vec2-en seed 1, 2.
2. **THAI-SER, bước 2 (kiểm tra pipeline):** viết `41_thaiser_prepare.py` (trên Kaggle: đọc parquet `airesearch/thai-ser` @ `382232b5d45cbca5da82efe841e66e2b213713ae`, chỉ cột `mic_con` + metadata, lọc theo `folds_thaiser.csv`, ghi wav 16 kHz vào `data_thaiser/` + `manifest.csv` có cột `session_id`, `accent` giả) và `42_thaiser_probe.py` (probe tuyến tính trên embedding đóng băng của wav2vec2-base và ExHuBERT theo 8 fold của paper: UA ≥ 0,50; xáo nhãn: 0,25 ± 0,03; xuất 10 câu/lớp để nghe thử). `make_kernel.py` hiện luôn chạy `00_download_visec.py` + `01_extract_wavs.py`; cần thêm tuỳ chọn bước chuẩn bị riêng cho THAI-SER. Chạy khi GPU rảnh.
3. **THAI-SER thật:** ExHuBERT `masked_mean` (4 epoch) + wav2vec2-base tiếng Anh không đệm (9 epoch), `DATASET=thaiser`, 3 seed (khoảng 50 giờ GPU). Mốc paper gốc: CNN-LSTM UA 0,626.
4. **ViSEC 5 seed:** cập nhật bảng, Hình 1, Δ, rồi điền vào draft.
5. Gộp PILOT_AB và PLAN_C vào PROPOSAL thành bản nháp 7 (nếu người dùng muốn một file chính).
6. Chuyển draft sang template LaTeX Interspeech 2027 + .bib khi có template.

## 10. Việc người dùng cần làm

- **Xin JTES** (tiếng Nhật, 100 người nói, 4 lớp như ViSEC; encoder `rinna/japanese-wav2vec2-base`): email nhóm tác giả ở Đại học Tohoku (Nose, Ito). Thư mẫu tiếng Anh đã soạn trong hội thoại 29/11. Hoặc **MSP-Podcast** (cần trường ký giấy phép học thuật). Cần ít nhất 2 bộ sạch (ngoài EmoSet++) để hướng mở rộng vững; hiện mới có THAI-SER.
- **Gửi PDF** Wu et al., "Investigation of ensemble of self-supervised models for speech emotion recognition", APSIPA ASC 2023, tr. 988–995 (IEEE Xplore qua thư viện trường), bỏ vào `literature/`.
- **Xác nhận** hạn và yêu cầu Interspeech 2027 trên trang chính thức.
- **Bổ sung trích dẫn đầy đủ:** bài gốc ViSEC (ICASSP 2024), Wang et al. (arXiv 2211.08237), cách trích `nguyenvulebinh/wav2vec2-base-vi`.
- Nhóm tự viết lại draft và mục Generative AI Use Disclosure trước khi nộp.
- Còn treo từ đồ án: repo private (link trong báo cáo không mở được), video demo F3.

## 11. Bối cảnh khác cần nhớ

- ExHuBERT đã fine-tune trên 37 bộ (EmoSet++), gồm CREMA-D, RAVDESS, TESS, SAVEE, IEMOCAP, MELD, ESD, EMO-DB, CASIA, CVE, MES…: **không dùng các bộ này** để đánh giá. Danh sách đủ trong PLAN_C.
- THAI-SER không có encoder wav2vec2-base tiếng Thái, nên dùng bản tiếng Anh; paper không kết luận gì về pretrain tiếng Thái.
- Bootstrap theo người nói: 1.000 lần, `rng seed 0`, ghép cặp; không lần lấy mẫu nào thiếu lớp.
- Chạy lại script 27 trên máy mới cho B4 seed 42 lệch 1/5.280 dự đoán so với file đã commit (do phần cứng/thư viện); B1r/B2r/B3r trùng khít.
