# Ghi chú đọc toàn văn các bài gần nhất (bước 2b, 25/11/2026)

Mục đích: chốt điểm mới của paper (PROPOSAL mục 3.5) trước khi làm fusion. Hai bài được đọc qua bản HTML trên arXiv; bản PDF không trích được chữ, nên các chi tiết dưới đây chưa đối chiếu với bản in chính thức.

## 1. Wang et al. 2022 (arXiv 2211.08237)

- **Bài:** *Multilingual Speech Emotion Recognition With Multi-Gating Mechanism and Neural Architecture Search.* Z. Wang, Q. Meng, H. Lan, X. Zhang, K. Guo (Columbia), A. Gupta (JP Morgan AI Research). arXiv v2 16/11/2022. Chưa thấy venue.
- **Model được ghép:** Allosaurus, wav2vec (2019), GE2E, BYOL, cùng MFCC. Không nêu dữ liệu và ngôn ngữ pretrain. **Không có encoder fine-tune cho cảm xúc, không có encoder riêng cho một ngôn ngữ.**
- **Dữ liệu:** IEMOCAP (Anh), EmoDB (Đức), CaFE (Pháp). **Chia ngẫu nhiên** 20/80 rồi 20/80; không nói chia theo người nói.
- **Fusion:** mỗi đặc trưng qua CNN → Bi-LSTM → self-attention, rồi nối lại. Multi-gating (mục 4.3.1): cổng softmax lấy đầu vào là embedding GE2E, mỗi miền ngôn ngữ một cổng, cho ra tổng có trọng số. Thêm NAS và loss tương phản phụ.
- **Baseline:** Base, shared bottom, OMoE, MMoE. **Không có** concatenation + MLP, trung bình xác suất hay cross-attention.
- **Phần đệm / mask:** không nhắc tới. Gộp frame bằng trạng thái cuối của Bi-LSTM và self-attention.
- **Kết quả:** UA tiếng Anh 0,7045 (MMoE 0,6883), Đức 0,9578, Pháp 0,8713; 5 lần chạy, không có độ lệch chuẩn. Dòng "Ours" khác nhau giữa các bảng mà không giải thích.
- **Đối chứng ngôn ngữ:** không có. Không có ngôn ngữ thanh điệu. "Multilingual" ở đây là train trên nhiều bộ dữ liệu, không phải pretrain theo ngôn ngữ.

## 2. PARROT (Interspeech 2025)

- **Bài:** *PARROT: Synergizing Mamba and Attention-based SSL Pre-Trained Models via Parallel Branch Hadamard Optimal Transport for Speech Emotion Recognition.* O. C. Phukan và cộng sự. Proc. Interspeech 2025, tr. 4468–4472, doi 10.21437/Interspeech.2025-2233. Đọc qua arXiv 2506.01138v1 (HTML); chưa đối chiếu với bản Interspeech.
- **Model được ghép (đóng băng):** Audio-MAMBA (AudioSet), WavLM base, UniSpeech-SAT base, wav2vec2 base, HuBERT base (đều LibriSpeech tiếng Anh), MMS-1B (khoảng 1.400 ngôn ngữ). **Không có model fine-tune cho cảm xúc, không có model tiếng Việt.**
- **Dữ liệu:** CREMA-D (Anh), EMO-DB (Đức), MESD (Tây Ban Nha Mexico). 5 fold; **không nói có chia theo người nói không.** Early stopping không nói theo dõi tập nào.
- **Fusion:** đặc trưng gộp của hai model → conv → chiếu về 120 chiều; nhánh tích Hadamard và nhánh optimal transport (Sinkhorn), nối lại, qua FCN.
- **Baseline fusion:** chỉ có **concatenation** cùng phần sau. **Không có** trung bình xác suất, gating hay cross-attention.
- **Phần đệm / mask:** không nhắc tới. Gộp frame bằng trung bình theo thời gian.
- **Kết quả:** CREMA-D: PARROT 73,68 so với concatenation 70,63 và model đơn tốt nhất 69,91. EMO-DB: 92,24 so với 89,92 và 90,01. MESD: không fusion nào hơn model đơn MMS (83,24), bài không bàn điều này. Một số dòng trong bảng 2 không khớp với lời văn. Không có độ lệch chuẩn, không có kiểm định.
- **Đối chứng ngôn ngữ:** không có. Không có ngôn ngữ thanh điệu.
- **Đáng dùng:** concatenation của PARROT là tiền lệ trực tiếp cho nhánh B4. Kết quả MESD (fusion không hơn model đơn) là khoảng trống mà paper có thể bàn.
- **Bài cần đọc thêm:** PARROT trích Wu et al., APSIPA 2023 (ghép nhiều model pretrain cho SER, tài liệu tham khảo số 17).

## 3. Atmaja & Sasou 2023 (arXiv 2309.11014, đọc 25/11)

- **Bài:** *Ensembling Multilingual Pre-Trained Models for Predicting Multi-Label Regression Emotion Share from Speech.* B. T. Atmaja, A. Sasou (AIST). arXiv 20/9/2023; ghi "accepted in APSIPA-ASC 2023" (chưa kiểm tra kỷ yếu). Đọc qua bản HTML.
- **Model:** 9 encoder dùng làm bộ trích đặc trưng (có vẻ đóng băng): `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (**đã fine-tune cho cảm xúc**), XLS-R 53/300M/1B/2B (đa ngôn ngữ), và 4 bản XLS-R **đã fine-tune riêng cho tiếng Anh hoặc tiếng Tây Ban Nha** (theo tên trên HuggingFace, nhiều khả năng là fine-tune ASR; bài không nói).
- **Ghép:** mỗi encoder một LinearSVR, rồi **lấy trung bình dự đoán**. Không có concatenation, gating, cross-attention; không so các cách ghép; không ablation tập con.
- **Dữ liệu:** ComParE 2023 Emotion Share (Hume AI), hồi quy 9 cảm xúc, tiếng Anh và Tây Ban Nha; 1.004 người nói, **chia theo người nói** (train/dev/test, không phải 5 fold). Metric Spearman.
- **Kết quả:** test 0,537 (ghép 9) so với 0,514 (wav2vec2 cảm xúc, model đơn tốt nhất). Trên dev, model đơn tốt nhất 0,502 gần bằng bản ghép 0,524. Một lần chạy, không có độ lệch hay kiểm định.
- **Đối chứng ngôn ngữ:** không có đối chứng cùng kiến trúc. So sánh EN/SP với XLS-R gốc lẫn cả ngôn ngữ lẫn việc fine-tune. Không có ngôn ngữ thanh điệu. Không nhắc phần đệm hay cách gộp frame.
- **Mức trùng lặp: cao nhất trong ba bài.** Ý "lấy trung bình dự đoán của encoder cảm xúc và encoder chuyên ngôn ngữ, đánh giá theo người nói, thì hơn model đơn" **đã có ở bài này**.

## 4. Wu et al., APSIPA 2023: chưa đọc được

- Tham chiếu (lấy từ danh mục của PARROT): Y. Wu, P. Yue, C. Cheng, T. Li. *Investigation of ensemble of self-supervised models for speech emotion recognition.* APSIPA ASC 2023, tr. 988–995.
- Không có bản arXiv cùng tên; IEEE Xplore chặn truy cập tự động. **Cần tải PDF thủ công** (qua tài khoản thư viện trường) rồi đọc.
- PARROT chỉ trích bài này như bằng chứng rằng ghép model pretrain giúp SER vì hành vi bổ sung nhau, và nói các bài trước chỉ ghép model attention. Phương pháp, dữ liệu và cách chia chưa rõ.

## 5. Kết luận cho PROPOSAL (cập nhật sau khi đọc thêm)

**Trùng lặp (không được tuyên bố là mới):**
- Ghép nhiều model pretrain/SSL cho SER, kể cả khi đóng băng encoder.
- Concatenation làm baseline fusion; gated fusion (Wang et al.).
- Gộp frame bằng trung bình; cross-validation 5 fold trên nhiều bộ dữ liệu.

**Chưa thấy ở Wang et al. và PARROT (trước khi đọc Atmaja & Sasou; xem mục 5 để biết kết luận cuối):**
- Ghép encoder **fine-tune cho cảm xúc** (ExHuBERT) với encoder **pretrain riêng cho một ngôn ngữ có thanh điệu** (tiếng Việt).
- **Đối chứng cùng kiến trúc, khác ngôn ngữ pretrain** (wav2vec2-base vi so với en).
- **Đánh giá theo người nói** với báo cáo theo fold, theo lớp và ảnh hưởng của một người nói lớn.
- So sánh **trung bình xác suất** với fusion đặc trưng trên **cùng checkpoint encoder đóng băng**.
- Ảnh hưởng của **phần đệm và cách gộp frame có mask** lên biểu diễn và lên kết luận về fusion.

**Hệ quả (sửa sau khi đọc Atmaja & Sasou 2023):** đóng góp 1 phải **thu hẹp**.
- **Không được** viết là mới: ghép (kể cả lấy trung bình dự đoán) encoder đã fine-tune cho cảm xúc với encoder chuyên một ngôn ngữ, đánh giá theo người nói, cho kết quả hơn model đơn. Atmaja & Sasou 2023 đã làm điều này (trên tiếng Anh/Tây Ban Nha, bài toán hồi quy).
- **Còn lại điểm mới có thể bảo vệ:**
  1. **Đối chứng cùng kiến trúc, chỉ khác ngôn ngữ pretrain** (wav2vec2-base vi so với en), trong khi Atmaja & Sasou lẫn ngôn ngữ với việc fine-tune.
  2. **So sánh trung bình xác suất với fusion đặc trưng trên cùng checkpoint encoder đóng băng.** Cả ba bài đều chỉ có một kiểu ghép, hoặc chỉ so với concatenation.
  3. **Ảnh hưởng của phần đệm và cách gộp frame** lên biểu diễn và lên kết luận về tính bổ sung. Không bài nào nhắc tới.
  4. **Ngôn ngữ có thanh điệu (tiếng Việt)**, đánh giá theo người nói với báo cáo theo fold, theo lớp và ảnh hưởng của một người nói lớn.
- Insight mục tiêu (tính bổ sung bề ngoài nhạy với cách gộp frame và thành phần người nói) càng trở thành trọng tâm, vì đây là phần không bài nào chạm tới.
- Vẫn phải đọc Wu et al. 2023 trước khi viết related work. Cả hai bài đều không có độ lệch chuẩn hay kiểm định; protocol của nhóm (KTC theo người nói, nhiều seed) là điểm khác biệt về độ chặt, nhưng không nên viết thành đóng góp chính.
