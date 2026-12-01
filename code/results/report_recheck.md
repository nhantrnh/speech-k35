# Tính lại số liệu cho bản sửa báo cáo (danh sách sửa của nhóm, mục A, B)

Sinh bởi [34_report_recheck.py](../scripts/34_report_recheck.py) (CPU, không nạp model). Chạy lại: `.venv/bin/python code/scripts/34_report_recheck.py`. Mọi file nguồn nằm trong `code/results/`.

**Quy ước** (như báo cáo 0.3): 5 fold theo người nói ([folds_visec.csv](folds_visec.csv)); UA = trung bình recall 4 lớp; *chênh lệch* = chênh lệch UA gộp (mọi câu của 5 fold); KTC 95% = bootstrap theo người nói, 1.000 lần, ghép cặp, `np.random.default_rng(0)`, cùng thứ tự người nói với `make_boot_idx` của `diagnose_preds.py` (nên trùng `diagnose_*.txt`, `finetune_comparison.csv`); *fold thắng* = số fold có chênh lệch UA dương; *TB fold* = trung bình các chênh lệch theo fold. Hệ thống 1 seed (seed 42, gộp frame cũ): ExHuBERT = `exhubert_finetune_preds.csv`, wav2vec2-vi = `w2v2_vi_finetune_preds.csv`, wav2vec2-en = `w2v2_en_finetune_preds.csv`, bản ghép = `ensemble_exhubert_w2v2vi_preds.csv` (trung bình xác suất). Bản ghép với en tự tính bằng trung bình xác suất của ExHuBERT và wav2vec2-en.


## 0. Kiểm tra đầu vào và đối chiếu số cũ

- 5.280 câu, 147 người nói, 5 fold; fold 0 chỉ có speaker 0 (2.217 câu). Mọi file preds cùng idx / speaker_id / emotion / fold (script dừng nếu lệch).
- Bản ghép tự tính so với `ensemble_exhubert_w2v2vi_preds.csv`: dự đoán trùng hoàn toàn = True, xác suất lệch tối đa 1.1e-16.
- Đối chiếu bootstrap: bản ghép − ExHuBERT = +0,0321 [+0,0115; +0,0425] (diagnose_pairs_vi_en.txt: +0,0321 [+0,0115; +0,0425]).
- data/manifest.csv khớp exhubert_zeroshot.csv (độ dài) và cột gender/accent của file preds: có

| Hệ thống | UA TB fold ± SD (tính lại) | UA gộp (tính lại) | finetune_comparison.csv (TB fold / gộp) |
|---|---|---|---|
| ExHuBERT | 0,595 ± 0,058 | 0,576 | 0,595 / 0,576 |
| wav2vec2-vi | 0,599 ± 0,038 | 0,594 | 0,599 / 0,594 |
| wav2vec2-en | 0,568 ± 0,055 | 0,550 | 0,568 / 0,550 |
| bản ghép ExHuBERT + vi | 0,622 ± 0,050 | 0,608 | 0,622 / 0,608 |


## A1. Bản ghép so với cả hai model thành phần

Nguồn: `ensemble_exhubert_w2v2vi_preds.csv`, `exhubert_finetune_preds.csv`, `w2v2_vi_finetune_preds.csv`. Cột *bỏ spk 0* là chênh lệch UA gộp trên 3.063 câu của 146 người nói còn lại (không có KTC).

| So sánh | Chênh lệch UA gộp | KTC 95% | Chênh TB fold | Fold thắng | Theo fold (0 / 1 / 2 / 3 / 4) | Bỏ spk 0 |
|---|---|---|---|---|---|---|
| bản ghép ExHuBERT + vi − ExHuBERT | +0,032 | [+0,012; +0,043] | +0,027 | 5/5 | +0,033 / +0,009 / +0,002 / +0,042 / +0,047 | +0,025 |
| bản ghép ExHuBERT + vi − wav2vec2-vi | +0,014 | [−0,001; +0,041] | +0,022 | 4/5 | −0,014 / +0,043 / +0,024 / +0,021 / +0,037 | +0,031 |

| Recall (gộp 5 fold) | angry | happy | neutral | sad | Bỏ spk 0 (a / h / n / s) |
|---|---|---|---|---|---|
| ExHuBERT | 0,728 | 0,419 | 0,492 | 0,666 | 0,763 / 0,465 / 0,531 / 0,699 |
| wav2vec2-vi | 0,718 | 0,408 | 0,560 | 0,692 | 0,700 / 0,474 / 0,553 / 0,707 |
| bản ghép ExHuBERT + vi | 0,748 | 0,454 | 0,534 | 0,699 | 0,740 / 0,517 / 0,566 / 0,736 |
| bản ghép − ExHuBERT | +0,020 | +0,035 | +0,041 | +0,032 |  |
| bản ghép − wav2vec2-vi | +0,030 | +0,046 | −0,027 | +0,006 |  |

- So với wav2vec2-vi (model đơn mạnh hơn theo UA gộp), recall của bản ghép tăng ở angry, happy, sad, giảm ở neutral (sad chỉ +0,006). Câu 4.4 "bản ghép cải thiện đúng các lớp yếu: happy 41,9 → 45,4, neutral 49,2 → 53,4, sad 66,6 → 69,9" chỉ là so với ExHuBERT; so với wav2vec2-vi thì neutral giảm.

## A3. Chênh lệch theo từng fold của mọi so sánh ở 3a.5–3a.7

Fold thắng có chênh lệch dương nhưng < 0,005 được đánh dấu `*`. p là kiểm định dấu hai phía (nhị thức, n = 5, p0 = 0,5) cho số fold thắng: 5/5 → 0,0625; 4/5 → 0,375; 3/5 hoặc 2/5 → 1,0. Với 5 fold, kiểm định dấu không bao giờ cho p < 0,05.

| Mục | So sánh | Theo fold (0 / 1 / 2 / 3 / 4) | Fold thắng | Thắng < 0,005 | p dấu | Chênh UA gộp | KTC 95% | Chênh TB fold |
|---|---|---|---|---|---|---|---|---|
| 3a.5 | + cao độ tuyến tính, theo câu − ExHuBERT | +0,004* / +0,002* / −0,002 / +0,013 / −0,017 | 3/5 | 2 | 1,0000 | −0,003 | [−0,013; +0,010] | −0,000 |
| 3a.5 | + cao độ CNN, theo câu − ExHuBERT | +0,005* / −0,036 / −0,008 / −0,007 / +0,045 | 2/5 | 1 | 1,0000 | −0,002 | [−0,016; +0,013] | −0,000 |
| 3a.5 | + cao độ CNN, theo người nói − ExHuBERT | +0,003* / −0,010 / +0,001* / +0,005* / +0,042 | 4/5 | 3 | 0,3750 | +0,005 | [−0,005; +0,023] | +0,008 |
| 3a.6 | wav2vec2-en − ExHuBERT | −0,025 / −0,049 / −0,030 / −0,009 / −0,024 | 0/5 | 0 | 0,0625 | −0,026 | [−0,046; −0,009] | −0,027 |
| 3a.6 | wav2vec2-vi − ExHuBERT | +0,047 / −0,034 / −0,022 / +0,021 / +0,011 | 3/5 | 0 | 1,0000 | +0,018 | [−0,022; +0,036] | +0,004 |
| 3a.6 | wav2vec2-vi − wav2vec2-en | +0,072 / +0,015 / +0,007 / +0,030 / +0,034 | 5/5 | 0 | 0,0625 | +0,044 | [+0,008; +0,062] | +0,032 |
| 3a.7 | bản ghép ExHuBERT + vi − ExHuBERT | +0,033 / +0,009 / +0,002* / +0,042 / +0,047 | 5/5 | 1 | 0,0625 | +0,032 | [+0,012; +0,043] | +0,027 |
| 3a.7 (mới) | bản ghép ExHuBERT + vi − wav2vec2-vi | −0,014 / +0,043 / +0,024 / +0,021 / +0,037 | 4/5 | 0 | 0,3750 | +0,014 | [−0,001; +0,041] | +0,022 |
| 3a.7 | bản ghép ExHuBERT + en − ExHuBERT | −0,001 / +0,001* / −0,003 / +0,014 / +0,013 | 3/5 | 1 | 1,0000 | +0,007 | [−0,008; +0,021] | +0,005 |
| 3a.7 (mới) | bản ghép ExHuBERT + en − wav2vec2-en | +0,023 / +0,050 / +0,026 / +0,023 / +0,036 | 5/5 | 0 | 0,0625 | +0,033 | [+0,024; +0,043] | +0,032 |
| 3a.7 (mới) | bản ghép ExHuBERT + vi − bản ghép ExHuBERT + en | +0,034 / +0,008 / +0,005 / +0,027 / +0,035 | 5/5 | 0 | 0,0625 | +0,025 | [+0,007; +0,037] | +0,022 |

- Fold 0 là riêng speaker 0. Mọi KTC ở đây chỉ đo biến thiên giữa người nói của **một** lần train (1 seed).

## A4. wav2vec2-vi so với ExHuBERT và với wav2vec2-en

| So sánh | Chênh UA gộp | KTC 95% | Fold thắng | Chênh TB fold | Theo fold (0 / 1 / 2 / 3 / 4) | Bỏ spk 0 |
|---|---|---|---|---|---|---|
| wav2vec2-vi − ExHuBERT | +0,018 | [−0,022; +0,036] | 3/5 | +0,004 | +0,047 / −0,034 / −0,022 / +0,021 / +0,011 | −0,006 |
| wav2vec2-vi − wav2vec2-en | +0,044 | [+0,008; +0,062] | 5/5 | +0,032 | +0,072 / +0,015 / +0,007 / +0,030 / +0,034 | +0,021 |
| wav2vec2-en − ExHuBERT | −0,026 | [−0,046; −0,009] | 0/5 | −0,027 | −0,025 / −0,049 / −0,030 / −0,009 / −0,024 | −0,027 |

- Nguồn: `w2v2_vi_finetune_preds.csv`, `w2v2_en_finetune_preds.csv`, `exhubert_finetune_preds.csv`. Hai checkpoint wav2vec2 khác nhau cả ngôn ngữ lẫn lượng dữ liệu pretrain (13.000 giờ so với 960 giờ LibriSpeech) và quy trình pretrain, nên vi − en không tách được tác dụng của riêng ngôn ngữ.

## A5. Kích thước tập train theo fold, và phần chênh lệch theo câu/theo người nói do speaker 0

Tái lập cách tách validation của `run_cv` (`finetune_common.py`, script 17/19): ở mỗi fold đặt lại `np.random.default_rng(42)`, lấy `int(0,15 × số người nói)` người nói của phần train (thứ tự xuất hiện trong manifest) làm validation. Chia theo câu (`SPLIT=utt`, cột `fold_utt`): validation = 10% số câu mỗi lớp (`groupby(label).sample(frac=0.1, random_state=42)`; chỉ cần số lượng). Số validation tái lập ra 191–473 câu, 16–21 người nói, khớp EXHUBERT.md §5d.

| Fold (theo người nói) | Test | Train trước khi tách val | Val (người nói) | Train sau khi tách val | spk 0 rơi vào val? | Angry trong train (sau khi tách val) |
|---|---|---|---|---|---|---|
| 0 | 2.217 | 3.063 | 473 (21) | 2.590 | False | 496 |
| 1 | 763 | 4.517 | 295 (16) | 4.222 | False | 1.225 |
| 2 | 764 | 4.516 | 197 (16) | 4.319 | False | 1.293 |
| 3 | 772 | 4.508 | 209 (16) | 4.299 | False | 1.269 |
| 4 | 764 | 4.516 | 191 (16) | 4.325 | False | 1.264 |

| Fold (theo câu) | Test | Train trước khi tách val | Val (10%) | Train sau khi tách val | Angry trong train (trước khi tách val) |
|---|---|---|---|---|---|
| 0 | 1.056 | 4.224 | 422 | 3.802 | 1.172 |
| 1 | 1.056 | 4.224 | 422 | 3.802 | 1.173 |
| 2 | 1.056 | 4.224 | 422 | 3.802 | 1.173 |
| 3 | 1.056 | 4.224 | 421 | 3.803 | 1.173 |
| 4 | 1.056 | 4.224 | 421 | 3.803 | 1.173 |

- Fold 0 (test = speaker 0) train trên 3.063 câu trước khi tách val, có 611 câu angry trước và 496 câu angry sau khi tách val (cả bộ có 1.466 câu angry; speaker 0 giữ 58,3%).

| Cách chia | UA TB fold | UA gộp | UA bỏ spk 0 | UA riêng spk 0 |
|---|---|---|---|---|
| Theo người nói | 0,595 | 0,576 | 0,615 | 0,516 |
| Theo câu | 0,694 | 0,694 | 0,677 | 0,708 |
| Chênh lệch (câu − người nói) | +0,099 | +0,117 | +0,062 | +0,191 |

- Phần chênh lệch UA gộp do speaker 0, tính bằng (chênh gộp − chênh bỏ spk 0) / chênh gộp = (0,117 − 0,062) / 0,117 = **47%**. Đây là cận trên: 53% chênh lệch vẫn còn khi bỏ hẳn speaker 0. Nếu lấy mốc là chênh TB fold (0,099, như câu "khoảng 10 điểm" ở 3a.3) thì tỉ lệ là 37%, nhưng phép trừ này trộn hai cách tính khác nhau.
- Chênh lệch theo câu − theo người nói tính theo UA gộp là **+0,117** (không phải khoảng 10 điểm như TB fold +0,099). Báo cáo 0.3 quy ước dùng UA gộp.
- Biến gây nhiễu khi so hai cách chia: fold 0 theo người nói train trên khoảng 60% số câu so với các fold khác (bảng trên), và mất gần như toàn bộ câu angry của speaker 0; chia theo câu thì mọi fold train trên khoảng 3.800 câu. Vì vậy chênh lệch không chỉ do "đã nghe người nói" mà còn do lượng và thành phần dữ liệu train.
- Kiểm lại baseline "đoán cảm xúc phổ biến nhất của người nói trong train" (3a.3): theo câu UA gộp 0,453 (TB fold 0,453); theo người nói 0,189 (TB fold 0,250).

## A7. Chênh lệch ở Phần 2 và 3a: chênh TB fold và chênh UA gộp

"Không tính lại được" = file nguồn chỉ có UA theo fold (hoặc chỉ mean/std), không có dự đoán từng câu.

| Mục | So sánh | Báo cáo ghi | Chênh TB fold | Chênh UA gộp | Fold thắng |
|---|---|---|---|---|---|
| 2.1 / 3a.1 | emotion2vec: trung bình 8 tầng − tầng cuối | +2,8 | +2,77 điểm | không tính lại được (layerwise_probe.csv chỉ có mean/std) | — |
| 2.1 | (UA, không phải chênh) emotion2vec baseline C = 1, cv_predictions.csv | 48,90 ± 4,99 | 48,90 ± 4,99 | 46,99 (gộp) | — |
| 2.2 | (UA) ExHuBERT zero-shot | 0,387 | 0,387 | 0,379 (gộp) | — |
| 2.2 | (UA) ExHuBERT fine-tune | 0,595 ± 0,058 | 0,595 ± 0,058 | 0,576 (gộp) | — |
| 2.2 | fine-tune − emotion2vec trung bình 8 tầng | +6,6, 5/5 fold | +6,6 điểm | không tính lại được (emotion2vec 8 tầng không có dự đoán từng câu) | 5/5 chỉ có trong EXHUBERT.md §5d, không có file nguồn theo fold |
| EXHUBERT.md §5d | fine-tune − ExHuBERT embedding + LR (trung bình 25 tầng) | +4,9, 5/5 | +4,9 điểm | không tính lại được (exhubert_layer_probe.csv chỉ có UA theo fold) | 5/5 (+3,4 / +6,6 / +5,0 / +7,6 / +2,1) |
| 3a.2 | hiệu chỉnh (trừ độ lệch toàn cục) − zero-shot | 0,387 → 0,424 | +0,037 | không tính lại được (exhubert_calibration.csv chỉ có UA theo fold) | 5/5 |
| 3a.3 | chia theo câu − theo người nói | khoảng 10 điểm; 6,2 khi bỏ spk 0 | +0,099 | +0,117 (bỏ spk 0: +0,062) | — |
| 3a.5 | + cao độ tuyến tính, theo câu − ExHuBERT | xem A3 | −0,000 | −0,003 | 3/5 |
| 3a.5 | + cao độ CNN, theo câu − ExHuBERT | xem A3 | −0,000 | −0,002 | 2/5 |
| 3a.5 | + cao độ CNN, theo người nói − ExHuBERT | xem A3 | +0,008 | +0,005 | 4/5 |
| 3a.6 | wav2vec2-en − ExHuBERT | xem A3 | −0,027 | −0,026 | 0/5 |
| 3a.6 | wav2vec2-vi − ExHuBERT | xem A3 | +0,004 | +0,018 | 3/5 |
| 3a.6 | wav2vec2-vi − wav2vec2-en | xem A3 | +0,032 | +0,044 | 5/5 |
| 3a.7 | bản ghép ExHuBERT + vi − ExHuBERT | xem A3 | +0,027 | +0,032 | 5/5 |
| 3a.7 (mới) | bản ghép ExHuBERT + vi − wav2vec2-vi | xem A3 | +0,022 | +0,014 | 4/5 |
| 3a.7 | bản ghép ExHuBERT + en − ExHuBERT | xem A3 | +0,005 | +0,007 | 3/5 |
| 3a.7 (mới) | bản ghép ExHuBERT + en − wav2vec2-en | xem A3 | +0,032 | +0,033 | 5/5 |
| 3a.7 (mới) | bản ghép ExHuBERT + vi − bản ghép ExHuBERT + en | xem A3 | +0,022 | +0,025 | 5/5 |

- Cả bốn số của cột "UA 4 lớp" ở bảng 2.2 đều là **TB fold**: zero-shot 0,387 (gộp 0,379), hiệu chỉnh 0,424 (chỉ có theo fold), probe ExHuBERT trung bình 25 tầng 0,545 (chỉ có theo fold), fine-tune 0,595 (gộp 0,576). Zero-shot trong file hiệu chỉnh (cấu hình raw) 0,387 trùng exhubert_zeroshot.csv. Nên ghi rõ "TB fold" trong tiêu đề cột.
- Bảng 3a.5–3a.7 ghi cột UA là TB fold ± SD nhưng cột chênh lệch là UA gộp; ví dụ cao độ CNN theo người nói TB fold +0,008 nhưng UA gộp +0,005. Ghi cả hai hoặc nói rõ cột nào là gì.

## A8. E1: tỉ lệ bị đoán kích động theo ngôn ngữ, nguyên câu so với đoạn 3 giây

Nguồn: [exhubert_neutral_reference.csv](exhubert_neutral_reference.csv) (script 18; EXHUBERT.md §5e). *Bị đoán kích động* = P(arousal cao) = tổng 3 ô highA > 0,5. *P TB* = trung bình P(arousal cao). Cột "nguyên câu" là cả câu, đệm lên 3 giây nếu ngắn hơn; "3 giây" là đoạn 3 giây ở giữa.

| Tập | Số clip | Trung vị độ dài (s) | Kích động, nguyên câu | Kích động, 3 giây | P TB, nguyên câu | P TB, 3 giây |
|---|---|---|---|---|---|---|
| fleurs_en | 392 | 9,0 | 1,8% | 13,5% | 0,020 | 0,146 |
| fleurs_vi | 361 | 11,2 | 2,8% | 24,1% | 0,034 | 0,253 |
| fleurs_cmn | 400 | 10,2 | 4,0% | 27,3% | 0,038 | 0,277 |
| vivos | 760 | 3,5 | 51,6% | 57,0% | 0,520 | 0,569 |

So theo cặp trên **149 câu FLEURS có ở cả 3 ngôn ngữ** (mỗi câu lấy trung bình các bản đọc của ngôn ngữ đó; một câu có thể có nhiều người đọc). KTC 95%: bootstrap theo câu, 1.000 lần, `default_rng(0)`, cùng mẫu cho mọi dòng. EXHUBERT.md ghi +0,10 [+0,04; +0,15] cho vi − en ở đoạn 3 giây (P TB, bootstrap 2.000 lần nên KTC có thể lệch ở chữ số cuối).

| Điều kiện | Đại lượng | So sánh | Chênh lệch TB | KTC 95% | Số câu chênh dương |
|---|---|---|---|---|---|
| nguyên câu | tỉ lệ kích động | vi − en | +0,004 | [−0,015; +0,022] | 6% |
| nguyên câu | tỉ lệ kích động | cmn − en | +0,020 | [−0,004; +0,044] | 9% |
| nguyên câu | tỉ lệ kích động | vi − cmn | −0,016 | [−0,038; +0,008] | 5% |
| nguyên câu | P TB | vi − en | +0,009 | [−0,009; +0,025] | 58% |
| nguyên câu | P TB | cmn − en | +0,016 | [−0,007; +0,038] | 57% |
| nguyên câu | P TB | vi − cmn | −0,007 | [−0,027; +0,014] | 56% |
| 3 giây | tỉ lệ kích động | vi − en | +0,101 | [+0,037; +0,163] | 37% |
| 3 giây | tỉ lệ kích động | cmn − en | +0,134 | [+0,084; +0,189] | 42% |
| 3 giây | tỉ lệ kích động | vi − cmn | −0,034 | [−0,102; +0,037] | 29% |
| 3 giây | P TB | vi − en | +0,101 | [+0,047; +0,152] | 64% |
| 3 giây | P TB | cmn − en | +0,127 | [+0,079; +0,177] | 69% |
| 3 giây | P TB | vi − cmn | −0,027 | [−0,084; +0,033] | 52% |

| VIVOS (760 câu, 19 người đọc) | Giá trị | KTC 95% (bootstrap theo người đọc) |
|---|---|---|
| Kích động, nguyên câu | 51,6% | [39,9%; 64,1%] |
| Kích động, 3 giây | 57,0% | [45,5%; 68,0%] |
| 3 giây − nguyên câu (điểm %) | +5,4 | [+3,0; +7,9] |
| Số câu > 3 giây (chỉ những câu này bị cắt) | 514 / 760 |  |
| Kích động trên câu > 3 giây: nguyên câu / 3 giây | 43,2% / 51,2% |  |

- Cột *Số câu chênh dương* của dòng "tỉ lệ kích động" thấp vì phần lớn câu có chênh lệch đúng bằng 0 (cả hai ngôn ngữ đều không bị đoán kích động). Chênh lệch dương khi nghe nguyên câu cũng chủ yếu là các câu bị đoán kích động ở một ngôn ngữ.
- 3a.4 và 4.2 viết "cùng câu, cùng độ dài, tiếng Việt cao hơn tiếng Anh +0,10": số này chỉ có ở đoạn 3 giây. Khi nghe nguyên câu, vi − en gần bằng 0 và KTC chứa 0 ở cả hai đại lượng. VIVOS nguyên câu khác đoạn 3 giây; câu "VIVOS 57% so với FLEURS-vi 24%" là so ở đoạn 3 giây (nguyên câu: VIVOS 51,6%, FLEURS-vi 2,8%).

## A9. Ma trận nhầm lẫn của `cv_predictions.csv`

Cấu hình (script 04_cv_eval.py): embedding emotion2vec+base cấp câu (`granularity="utterance"`, script 02; đây là embedding tầng cuối), `StandardScaler` + `LogisticRegression(C=1.0, max_iter=3000)`, **không** cân bằng lớp, `StratifiedGroupKFold(5, shuffle=True, random_state=42)` (trùng fold của folds_visec.csv: True). Đây là baseline ban đầu (UA 48,90 ± 4,99 TB fold), không phải cấu hình C = 0,1 cân bằng lớp của bảng 2.1.

| Thật \ đoán (%) | angry | happy | neutral | sad | n |
|---|---|---|---|---|---|
| angry | 49,2 | 22,3 | 13,6 | 14,8 | 1.466 |
| happy | 15,1 | 42,9 | 30,4 | 11,6 | 1.228 |
| neutral | 12,0 | 25,4 | 47,0 | 15,5 | 1.507 |
| sad | 8,7 | 12,0 | 30,6 | 48,7 | 1.079 |

- Ba ô nhầm lẫn nhiều nhất (số câu): neutral → happy: 383; happy → neutral: 373; sad → neutral: 330.
- happy → neutral: 373 câu (30,4% câu happy); neutral → happy: 383 câu (25,4% câu neutral).

## B1. Phần 4.1: ma trận nhầm lẫn, lỗi nhầm mức kích động, giới tính và vùng miền

**ExHuBERT** (hàng = nhãn thật, %, gộp 5 fold):

| Thật \ đoán | angry | happy | neutral | sad |
|---|---|---|---|---|
| angry | 72,8 | 10,5 | 11,2 | 5,5 |
| happy | 19,2 | 41,9 | 30,5 | 8,5 |
| neutral | 18,6 | 16,2 | 49,2 | 15,9 |
| sad | 6,5 | 4,8 | 22,1 | 66,6 |

**bản ghép ExHuBERT + vi** (hàng = nhãn thật, %, gộp 5 fold):

| Thật \ đoán | angry | happy | neutral | sad |
|---|---|---|---|---|
| angry | 74,8 | 8,7 | 11,3 | 5,3 |
| happy | 15,4 | 45,4 | 30,9 | 8,4 |
| neutral | 15,2 | 16,9 | 53,4 | 14,5 |
| sad | 5,2 | 3,2 | 21,7 | 69,9 |

| Hệ thống | Tập câu | Số câu sai | Lỗi nhầm mức kích động | Kỳ vọng nếu sai đều 3 lớp | Kỳ vọng nếu sai theo tỉ lệ dự đoán của model |
|---|---|---|---|---|---|
| ExHuBERT | mọi người nói | 2.238 | 61,2% | 66,7% | 66,7% |
| ExHuBERT | bỏ spk 0 | 1.239 | 63,7% | 66,7% | 66,7% |
| wav2vec2-vi | mọi người nói | 2.136 | 62,1% | 66,7% | 67,1% |
| wav2vec2-vi | bỏ spk 0 | 1.243 | 63,7% | 66,7% | 67,6% |
| bản ghép ExHuBERT + vi | mọi người nói | 2.069 | 62,8% | 66,7% | 66,9% |
| bản ghép ExHuBERT + vi | bỏ spk 0 | 1.152 | 64,8% | 66,7% | 67,3% |

- Kích động cao = angry, happy; thấp = neutral, sad. Với mỗi nhãn thật, 2 trong 3 lớp sai khác mức kích động, nên sai ngẫu nhiên đều cho 2/3. Cột cuối là mức kỳ vọng khi lỗi phân bố theo tỉ lệ các lớp mà model đoán (bỏ lớp đúng). Tỉ lệ đo được (61–65%) **thấp hơn** cả hai mức kỳ vọng, nên câu "khoảng 61–63% lỗi là nhầm mức kích động" không cho thấy model yếu riêng ở trục kích động; lỗi hơi nghiêng về nhầm *cùng* mức kích động (happy ↔ angry, neutral ↔ sad).

| Nhóm | Giá trị | Câu / người nói | UA ExHuBERT | UA bản ghép | Bỏ spk 0: câu / người nói | UA ExHuBERT bỏ spk 0 | UA bản ghép bỏ spk 0 |
|---|---|---|---|---|---|---|---|
| Giới tính | female | 3.675 / 73 | 0,569 | 0,601 | 1.458 / 72 | 0,625 | 0,643 |
| Giới tính | male | 1.605 / 76 | 0,593 | 0,617 | 1.605 / 76 | 0,593 | 0,617 |
| Vùng miền | north | 1.336 / 57 | 0,609 | 0,633 | 1.336 / 57 | 0,609 | 0,633 |
| Vùng miền | mid | 326 / 22 | 0,619 | 0,604 | 326 / 22 | 0,619 | 0,604 |
| Vùng miền | south | 3.618 / 74 | 0,555 | 0,590 | 1.401 / 73 | 0,601 | 0,629 |

- Nhãn giới tính và vùng miền là nhãn theo câu (cột gender/accent của file preds = manifest). Người nói mang cả hai giới tính: [25, 63]; mang nhiều vùng miền: [15, 26, 28, 34, 38, 113]; nên số người nói ở các nhóm cộng lại lớn hơn 147. Speaker 0 = nữ, miền Nam, nên số "nữ" và "Nam" khi còn speaker 0 chủ yếu là speaker 0.
- Báo cáo 4.1 ghi "theo vùng miền (bản ghép): Bắc 0,63, Trung 0,60, Nam 0,59" và "nữ 0,60, nam 0,62" mà không ghi model; bảng trên cho cả hai model.

## B2. Phần 4.2: kiểm từng nguyên nhân

### (a) Speaker 0: recall từng lớp ở fold 0 (riêng speaker 0) và ở fold 1–4

| Hệ thống | Tập | angry | happy | neutral | sad | UA |
|---|---|---|---|---|---|---|
| ExHuBERT | fold 0 (spk 0) | 0,703 | 0,328 | 0,417 | 0,617 | 0,516 |
| ExHuBERT | fold 1–4 (gộp) | 0,763 | 0,465 | 0,531 | 0,699 | 0,615 |
| wav2vec2-vi | fold 0 (spk 0) | 0,730 | 0,280 | 0,573 | 0,671 | 0,563 |
| wav2vec2-vi | fold 1–4 (gộp) | 0,700 | 0,474 | 0,553 | 0,707 | 0,609 |

- Fold 0 có angry 855, happy 418, neutral 513, sad 431 câu. Train của fold 0 chỉ có 496 câu angry (sau khi tách val), so với khoảng 1.300 ở các fold khác.

### (b) ExHuBERT đã fine-tune có còn thiên về kích động cao không? (E1 là zero-shot)

| Hệ thống | Đoán kích động cao | Thật | Đoán, bỏ spk 0 | Thật, bỏ spk 0 | Câu neutral bị đoán kích động cao | Câu sad bị đoán kích động cao |
|---|---|---|---|---|---|---|
| ExHuBERT fine-tune | 49,6% | 51,0% | 45,6% | 46,4% | 34,8% | 11,3% |
| wav2vec2-vi | 46,3% | 51,0% | 43,7% | 46,4% | 29,8% | 8,4% |
| bản ghép | 48,2% | 51,0% | 44,0% | 46,4% | 32,1% | 8,4% |
| ExHuBERT zero-shot (pred4) | 81,7% | 51,0% | 76,2% | 46,4% | 72,1% | 72,7% |

- Nếu tỉ lệ đoán kích động cao của model đã fine-tune xấp xỉ tỉ lệ thật thì lệch kích động của E1 (zero-shot) không còn là nguyên nhân cho lỗi của model fine-tune.

### (c) UA theo độ dài câu

Độ dài: cột `duration` của `exhubert_zeroshot.csv` (= data/manifest.csv). Bin (lo, hi].

| Hệ thống | Độ dài | Số câu | Tỉ lệ spk 0 | UA | Số câu bỏ spk 0 | UA bỏ spk 0 |
|---|---|---|---|---|---|---|
| ExHuBERT | ≤ 1,5 s | 1.577 | 49% | 0,543 | 807 | 0,611 |
| ExHuBERT | 1,5–2 s | 1.330 | 39% | 0,596 | 806 | 0,611 |
| ExHuBERT | 2–3 s | 1.561 | 56% | 0,594 | 686 | 0,643 |
| ExHuBERT | 3–5 s | 681 | 7% | 0,575 | 633 | 0,586 |
| ExHuBERT | > 5 s | 131 | 0% | 0,559 | 131 | 0,559 |
| wav2vec2-vi | ≤ 1,5 s | 1.577 | 49% | 0,560 | 807 | 0,605 |
| wav2vec2-vi | 1,5–2 s | 1.330 | 39% | 0,584 | 806 | 0,580 |
| wav2vec2-vi | 2–3 s | 1.561 | 56% | 0,629 | 686 | 0,639 |
| wav2vec2-vi | 3–5 s | 681 | 7% | 0,618 | 633 | 0,619 |
| wav2vec2-vi | > 5 s | 131 | 0% | 0,546 | 131 | 0,546 |
| bản ghép ExHuBERT + vi | ≤ 1,5 s | 1.577 | 49% | 0,576 | 807 | 0,642 |
| bản ghép ExHuBERT + vi | 1,5–2 s | 1.330 | 39% | 0,615 | 806 | 0,613 |
| bản ghép ExHuBERT + vi | 2–3 s | 1.561 | 56% | 0,626 | 686 | 0,666 |
| bản ghép ExHuBERT + vi | 3–5 s | 681 | 7% | 0,625 | 633 | 0,636 |
| bản ghép ExHuBERT + vi | > 5 s | 131 | 0% | 0,583 | 131 | 0,583 |

Chênh UA nhóm ≤ 1,5 s − nhóm (1,5; 3] s, KTC 95% bootstrap theo người nói (1.000 lần, `default_rng(0)`; mỗi tập câu một lần rút, cùng mẫu cho các hệ thống):

| Tập câu | Hệ thống | UA(≤ 1,5 s) − UA(1,5–3 s) | KTC 95% |
|---|---|---|---|
| mọi người nói | ExHuBERT | −0,047 | [−0,076; +0,013] |
| mọi người nói | wav2vec2-vi | −0,044 | [−0,081; +0,030] |
| mọi người nói | bản ghép ExHuBERT + vi | −0,040 | [−0,076; +0,037] |
| bỏ spk 0 | ExHuBERT | −0,015 | [−0,060; +0,029] |
| bỏ spk 0 | wav2vec2-vi | −0,002 | [−0,055; +0,042] |
| bỏ spk 0 | bản ghép ExHuBERT + vi | +0,005 | [−0,043; +0,047] |

Phân bố lớp theo bin độ dài (%, mọi người nói): ≤ 1,5 s: angry 36, happy 23, neutral 19, sad 21; 1,5–2 s: angry 31, happy 22, neutral 22, sad 25; 2–3 s: angry 19, happy 18, neutral 45, sad 19; 3–5 s: angry 24, happy 33, neutral 28, sad 16; > 5 s: angry 17, happy 51, neutral 21, sad 11.

**Sửa phần đệm trên câu ngắn (3 seed, sau ngày nộp).** UA trên câu ≤ 1,5 s của B0/B1 (ExHuBERT đệm / `masked_mean`) và B0'/B2 (wav2vec2-vi đệm / không đệm), file `*_last[_seed<s>]_preds.csv`:

| Seed | B0 | B1 | B0' | B2 | B1 − B0 | B2 − B0' | B1 − B0 bỏ spk 0 | B2 − B0' bỏ spk 0 |
|---|---|---|---|---|---|---|---|---|
| 42 | 0,562 | 0,573 | 0,560 | 0,580 | +0,011 | +0,020 | +0,017 | +0,019 |
| 1 | 0,566 | 0,566 | 0,537 | 0,556 | −0,000 | +0,019 | +0,000 | +0,009 |
| 2 | 0,533 | 0,571 | 0,560 | 0,559 | +0,038 | −0,001 | +0,014 | +0,002 |


### (d) Chọn epoch: tương quan UA validation – UA test theo fold

| Hệ thống | UA val (fold 0–4) | UA test (fold 0–4) | Pearson r | p | Spearman | r bỏ fold 0 (n = 4) |
|---|---|---|---|---|---|---|
| ExHuBERT | 0,578 / 0,541 / 0,601 / 0,567 / 0,534 | 0,516 / 0,657 / 0,618 / 0,630 / 0,554 | −0,06 | 0,92 | −0,20 | +0,25 |
| wav2vec2-vi | 0,598 / 0,529 / 0,648 / 0,554 / 0,630 | 0,563 / 0,623 / 0,595 / 0,651 / 0,565 | −0,68 | 0,20 | −0,50 | −0,77 |
| wav2vec2-en | 0,578 / 0,556 / 0,608 / 0,561 / 0,524 | 0,491 / 0,608 / 0,588 / 0,621 / 0,531 | +0,12 | 0,84 | −0,10 | +0,49 |
| + cao độ tuyến tính, theo câu | 0,577 / 0,533 / 0,605 / 0,535 / 0,539 | 0,520 / 0,659 / 0,616 / 0,643 / 0,537 | −0,26 | 0,67 | −0,70 | −0,04 |
| + cao độ CNN, theo câu | 0,589 / 0,531 / 0,602 / 0,567 / 0,579 | 0,521 / 0,620 / 0,610 / 0,623 / 0,600 | −0,43 | 0,48 | −0,60 | −0,58 |
| + cao độ CNN, theo người nói | 0,584 / 0,551 / 0,602 / 0,588 / 0,553 | 0,519 / 0,646 / 0,619 / 0,635 / 0,597 | −0,17 | 0,78 | −0,20 | +0,04 |

- Mỗi fold chỉ có **một** số `best_val_UA` (UA validation của epoch được giữ, hằng số trong fold). File preds không lưu UA validation và UA test của từng epoch, nên **không so được các epoch trong cùng một fold**; tương quan giữa 5 fold (5 điểm, fold 0 khác hẳn các fold kia) không trả lời câu "chọn epoch theo validation có tác dụng không". Muốn trả lời cần log từng epoch (Kaggle) hoặc chạy lại với dự đoán test mỗi epoch.

## B5. Oracle và ECE

Oracle = đúng nếu ít nhất một trong hai model đúng (dự đoán oracle: lấy đáp án của model đúng). Accuracy là tỉ lệ câu đúng, UA là trung bình recall 4 lớp.

| Cặp | Chỉ A đúng | Chỉ B đúng | Cả hai sai | Bất đồng | Oracle accuracy | Oracle UA | Accuracy model đơn tốt hơn | Accuracy bản ghép | UA bản ghép |
|---|---|---|---|---|---|---|---|---|---|
| ExHuBERT + wav2vec2-vi | 11,5% | 13,5% | 28,9% | 32,3% | 0,711 | 0,710 | 0,595 | 0,608 | 0,608 |
| ExHuBERT + wav2vec2-en | 15,4% | 13,0% | 29,4% | 37,6% | 0,706 | 0,704 | 0,576 | 0,585 | 0,583 |

- Cặp ExHuBERT + en có oracle gần bằng cặp + vi, dù ghép với en gần như không hơn ExHuBERT (A3). Oracle chỉ đo mức bất đồng, không phải bằng chứng hai model bổ sung cho nhau.

| Hệ thống | ECE (10 bin) | Độ tin cậy TB | Accuracy | Sai với độ tin cậy > 0,8 (% mọi câu) |
|---|---|---|---|---|
| ExHuBERT | 0,178 | 0,753 | 0,576 | 14,6% |
| wav2vec2-vi | 0,139 | 0,734 | 0,595 | 10,3% |
| wav2vec2-en | 0,243 | 0,796 | 0,552 | 19,5% |
| bản ghép ExHuBERT + vi | 0,089 | 0,697 | 0,608 | 7,0% |
| bản ghép ExHuBERT + en | 0,121 | 0,706 | 0,585 | 8,6% |

- Trung bình hai phân phối xác suất làm độ tin cậy giảm một cách cơ học, nên ECE giảm ở cả hai cặp. ECE giảm không phải bằng chứng về tính bổ sung.

## Kết quả sau ngày nộp (3 seed: 42, 1, 2)

Tóm tắt từ kế hoạch thí nghiệm của nhóm (PROPOSAL) §5.3–5.7, kế hoạch thử stacking/router (PILOT_AB), kế hoạch đối chứng (PLAN_C) và các bảng trong `code/results/`. Các số đánh dấu **(tính lại)** được script này tính lại từ file preds; số khác đọc thẳng từ CSV nguồn ghi bên cạnh. Bootstrap của mục này theo `29_seeds_compare.py` (người nói theo `np.unique`, một rng `default_rng(0)` lần lượt cho ba góc nhìn), nên KTC trùng `step5_*.csv`. Ký hiệu: B0 ExHuBERT đệm, B1 ExHuBERT `masked_mean`, B0' wav2vec2-vi đệm, B2 wav2vec2-vi không đệm, EN wav2vec2-en không đệm (`w2v2_en_finetune_pool_masked_mean_last`), B2' = B0 + B0', B3 = B1 + B2, B3-en = B1 + EN (trung bình xác suất).

| Hệ thống | UA gộp seed 42 / 1 / 2 (tính lại) | Mean ± SD | Bỏ spk 0 (mean) | step5_seed_systems.csv |
|---|---|---|---|---|
| B0 | 0,577 / 0,558 / 0,559 | 0,565 ± 0,011 | 0,607 | 0,577 / 0,558 / 0,559 |
| B1 | 0,581 / 0,571 / 0,577 | 0,576 ± 0,005 | 0,616 | 0,581 / 0,571 / 0,577 |
| B0' | 0,594 / 0,583 / 0,588 | 0,588 ± 0,005 | 0,613 | 0,594 / 0,583 / 0,588 |
| B2 | 0,611 / 0,588 / 0,577 | 0,592 ± 0,017 | 0,625 | 0,611 / 0,588 / 0,577 |
| EN | 0,551 / 0,543 / 0,537 | 0,544 ± 0,007 | 0,601 | — (file mới) |
| B2' | 0,606 / 0,601 / 0,603 | 0,603 ± 0,003 | 0,640 | 0,606 / 0,601 / 0,603 |
| B3 | 0,614 / 0,604 / 0,599 | 0,606 ± 0,008 | 0,645 | 0,614 / 0,604 / 0,599 |
| B3-en | 0,593 / 0,583 / 0,589 | 0,588 ± 0,005 | 0,640 | — (file mới) |

- `w2v2_en_finetune_pool_masked_mean_last_seed1/2_preds.csv` là file mới (chưa có trong PROPOSAL 5.5, nơi ghi "B4-en chỉ có seed 42"); HANDOFF.md §5 đã dùng chúng (0,551 / 0,543 / 0,537).

**Ghép − model tốt hơn trong cặp** (tính lại; model tốt hơn chọn theo UA gộp trên đúng tập câu của góc nhìn; KTC cho seed đó, model tốt hơn cố định):

| Cặp | Góc nhìn | Seed 42 | Seed 1 | Seed 2 | Mean ± SD |
|---|---|---|---|---|---|
| ExHuBERT + vi (B3) | toàn bộ | +0,003 [−0,010; +0,032] (B2) | +0,016 [+0,006; +0,033] (B2) | +0,022 [+0,014; +0,035] (B2) | +0,014 ± 0,010 |
| ExHuBERT + vi (B3) | bỏ spk 0 | +0,016 [−0,001; +0,033] (B2) | +0,021 [+0,007; +0,036] (B2) | +0,024 [+0,012; +0,037] (B2) | +0,020 ± 0,004 |
| ExHuBERT + vi (B3) | fold 0, 2, 3, 4 | +0,005 [−0,008; +0,035] (B2) | +0,018 [+0,009; +0,035] (B2) | +0,023 [+0,015; +0,037] (B2) | +0,015 ± 0,010 |
| ExHuBERT + en (B3-en) | toàn bộ | +0,012 [−0,003; +0,033] (B1) | +0,012 [−0,004; +0,041] (B1) | +0,012 [−0,002; +0,041] (B1) | +0,012 ± 0,000 |
| ExHuBERT + en (B3-en) | bỏ spk 0 | +0,018 [−0,002; +0,038] (B1) | +0,025 [+0,003; +0,045] (B1) | +0,030 [+0,014; +0,045] (B1) | +0,024 ± 0,006 |
| ExHuBERT + en (B3-en) | fold 0, 2, 3, 4 | +0,005 [−0,006; +0,023] (B1) | +0,006 [−0,006; +0,034] (B1) | +0,010 [−0,003; +0,045] (B1) | +0,007 ± 0,003 |
| ExHuBERT + vi, đệm (B2') | toàn bộ | +0,013 [−0,000; +0,037] (B0') | +0,018 [+0,008; +0,040] (B0') | +0,014 [+0,007; +0,034] (B0') | +0,015 ± 0,003 |
| ExHuBERT + vi, đệm (B2') | bỏ spk 0 | +0,027 [+0,012; +0,040] (B0') | +0,028 [+0,013; +0,044] (B0') | +0,021 [+0,004; +0,040] (B0) | +0,025 ± 0,004 |
| ExHuBERT + vi, đệm (B2') | fold 0, 2, 3, 4 | +0,011 [−0,001; +0,036] (B0') | +0,016 [+0,005; +0,039] (B0') | +0,013 [+0,006; +0,032] (B0') | +0,013 ± 0,002 |

- Nguồn đối chiếu: `step5_seed_pairs.csv` (B3 − B2, B2' − B0'); dòng B3-en là tính mới từ file preds.

**Ensemble hai seed của cùng encoder − model tốt hơn** (tính lại; đối chứng hậu kiểm của PILOT_AB.md):

| Encoder | Cặp seed | Bất đồng | Toàn bộ | Bỏ spk 0 | Fold 0, 2, 3, 4 |
|---|---|---|---|---|---|
| ExHuBERT `masked_mean` | 42 + 1 | 18,3% | −0,002 | +0,002 | −0,002 |
| ExHuBERT `masked_mean` | 42 + 2 | 20,1% | +0,004 | +0,001 | +0,003 |
| ExHuBERT `masked_mean` | 1 + 2 | 19,1% | +0,004 | +0,003 | +0,005 |
| wav2vec2-vi không đệm | 42 + 1 | 17,5% | +0,001 | +0,006 | −0,002 |
| wav2vec2-vi không đệm | 42 + 2 | 18,9% | −0,013 | −0,003 | −0,014 |
| wav2vec2-vi không đệm | 1 + 2 | 19,8% | +0,008 | +0,011 | +0,007 |
| wav2vec2-en không đệm | 42 + 1 | 28,9% | +0,015 | +0,004 | +0,011 |
| wav2vec2-en không đệm | 42 + 2 | 26,2% | +0,006 | +0,011 | +0,003 |
| wav2vec2-en không đệm | 1 + 2 | 29,7% | +0,014 | +0,003 | +0,014 |
| khác encoder: ExHuBERT + vi | seed 42 | 34,0% | +0,003 | +0,016 | +0,005 |
| khác encoder: ExHuBERT + vi | seed 1 | 34,1% | +0,016 | +0,021 | +0,018 |
| khác encoder: ExHuBERT + vi | seed 2 | 33,8% | +0,022 | +0,024 | +0,023 |

- 6 cặp ExHuBERT + wav2vec2-vi (như PILOT_AB): mean +0,000, min −0,013, max +0,008 (PILOT_AB/HANDOFF: +0,000, −0,013 … +0,008).
- Kiểm nhanh đại lượng Δ của PLAN_C.md (mức tăng khác encoder − mức tăng cùng encoder; chỉ 3 seed, hồi cứu, chưa phải số chính thức): toàn bộ +0,013 [+0,005; +0,026], bỏ spk 0 +0,017, fold 0, 2, 3, 4 +0,016. KTC: bootstrap theo người nói, mỗi lần tính lại mọi mức tăng (chọn lại model tốt hơn) trên cùng mẫu.

**Sửa phần đệm theo seed** (`step5_seed_pairs.csv`; tính lại điểm giữa):

| So sánh | Seed 42 / 1 / 2 (CSV) | Tính lại | Mean ± SD | Dương ở | KTC > 0 ở | Theo quy tắc 3.6 |
|---|---|---|---|---|---|---|
| B1 − B0 (ExHuBERT, layer norm) | +0,004 / +0,012 / +0,018 | +0,004 / +0,012 / +0,018 | +0,012 ± 0,007 | 3/3 | 1/3 | không qua quy tắc |
| B2 − B0' (wav2vec2-vi, group norm) | +0,018 / +0,005 / −0,011 | +0,018 / +0,005 / −0,011 | +0,004 ± 0,014 | 2/3 | 1/3 | không qua quy tắc |
| B3 − B2' (khi ghép) | +0,008 / +0,003 / −0,003 | +0,008 / +0,003 / −0,003 | +0,002 ± 0,006 | 2/3 | 0/3 | không qua quy tắc |

**Ghép đặc trưng (concat + MLP, B4) so với trung bình xác suất và model đơn** (`step5_fusion_seed_pairs.csv`; B4 − B3r tính lại từ `fusion_train_B4*_preds.csv`, `fusion_recomputed_B3r*_preds.csv`):

| Train đầu trên | So sánh | Seed 42 / 1 / 2 | Mean ± SD | Dương ở | KTC > 0 ở | Kết luận |
|---|---|---|---|---|---|---|
| train | B4 − B3r | −0,001 / +0,006 / −0,016 | −0,004 ± 0,011 | 1/3 | 0/3 | không qua quy tắc |
| train | B4 − B2r | +0,002 / +0,022 / +0,005 | +0,010 ± 0,011 | 3/3 | 1/3 | hơn |
| train | B4 − H-vi | +0,007 / +0,014 / +0,014 | +0,012 ± 0,004 | 3/3 | 2/3 | hơn |
| train | B4 − H-ex | +0,038 / +0,032 / +0,018 | +0,029 ± 0,010 | 3/3 | 3/3 | hơn |
| train | B3r − B2r | +0,003 / +0,016 / +0,022 | +0,014 ± 0,010 | 3/3 | 2/3 | hơn |
| train | H-vi − B2r | −0,005 / +0,008 / −0,008 | −0,002 ± 0,009 | 1/3 | 0/3 | không qua quy tắc |
| val | B4 − B3r | −0,020 / −0,021 / −0,023 | −0,021 ± 0,002 | 0/3 | 0/3 | không qua quy tắc |
| val | B4 − B2r | −0,017 / −0,005 / −0,001 | −0,007 ± 0,008 | 0/3 | 0/3 | không qua quy tắc |
| val | B4 − H-vi | +0,008 / +0,013 / +0,019 | +0,013 ± 0,006 | 3/3 | 2/3 | hơn |
| val | B4 − H-ex | +0,017 / +0,033 / +0,003 | +0,018 ± 0,015 | 3/3 | 2/3 | hơn |
| val | H-vi − B2r | −0,025 / −0,017 / −0,020 | −0,021 ± 0,004 | 0/3 | 0/3 | không qua quy tắc |

- Tính lại B4 − B3r (train): −0,001 / +0,006 / −0,016.

**Stacking, router, trung bình có trọng số, chuẩn hoá theo người nói** (`pilot_ab_pairs.csv`, PILOT_AB.md; dự đoán của các hệ thống này không được lưu nên không tính lại được):

| So sánh | Hệ thống | Seed 42 / 1 / 2 | Mean (toàn bộ) | Mean bỏ spk 0 | Mean fold 0, 2, 3, 4 | KTC > 0 ở |
|---|---|---|---|---|---|---|
| A1 − B3 | trung bình có trọng số (cross-fit) | +0,002 / +0,009 / +0,001 | +0,004 | +0,003 | +0,004 | 1/3 |
| A2 − B3 | stacking (LogisticRegression) | +0,003 / −0,002 / −0,010 | −0,003 | −0,008 | −0,002 | 0/3 |
| A3 − B3 | router | +0,001 / −0,006 / −0,007 | −0,004 | −0,001 | −0,007 | 0/3 |
| B3-sn − B3 | chuẩn hoá người nói, mức xác suất | −0,072 / −0,070 / −0,070 | −0,071 | −0,112 | −0,064 | 0/3 |
| B4-sn − B3 | chuẩn hoá người nói, mức embedding | −0,042 / −0,045 / −0,054 | −0,047 | −0,079 | −0,043 | 0/3 |
| B4 − B3 | ghép đặc trưng (train lại trong script 33) | −0,001 / +0,006 / −0,017 | −0,004 | −0,002 | −0,005 | 0/3 |

- Tiêu chí chốt trước (PILOT_AB.md): thành kết quả chính chỉ khi ≥ +0,03 so với B3, dương ở mọi seed trên cả 3 góc nhìn. Không hệ thống nào đạt; chuẩn hoá theo người nói kém rõ (khoảng −0,07 ở mức xác suất).
