# Ghi chú đọc toàn văn: hai bài gần nhất (bước 2b, 25/11/2026)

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

## 3. Kết luận cho PROPOSAL

**Trùng lặp (không được tuyên bố là mới):**
- Ghép nhiều model pretrain/SSL cho SER, kể cả khi đóng băng encoder.
- Concatenation làm baseline fusion; gated fusion (Wang et al.).
- Gộp frame bằng trung bình; cross-validation 5 fold trên nhiều bộ dữ liệu.

**Chưa thấy ở hai bài này (điểm mới có thể bảo vệ, cần kiểm tra thêm Wu et al. 2023 và arXiv 2309.11014):**
- Ghép encoder **fine-tune cho cảm xúc** (ExHuBERT) với encoder **pretrain riêng cho một ngôn ngữ có thanh điệu** (tiếng Việt).
- **Đối chứng cùng kiến trúc, khác ngôn ngữ pretrain** (wav2vec2-base vi so với en).
- **Đánh giá theo người nói** với báo cáo theo fold, theo lớp và ảnh hưởng của một người nói lớn.
- So sánh **trung bình xác suất** với fusion đặc trưng trên **cùng checkpoint encoder đóng băng**.
- Ảnh hưởng của **phần đệm và cách gộp frame có mask** lên biểu diễn và lên kết luận về fusion.

**Hệ quả:** đóng góp 1 của PROPOSAL giữ nguyên, nhưng phải viết rõ "ghép model pretrain cho SER đã có (Wang et al. 2022; PARROT; Wu et al. 2023)", điểm mới nằm ở cặp encoder, đối chứng ngôn ngữ, đánh giá theo người nói và phân tích phần đệm. Cả hai bài đều không có độ lệch chuẩn hay kiểm định; protocol của nhóm (KTC theo người nói, nhiều seed) là điểm khác biệt về độ chặt, nhưng không nên viết thành đóng góp chính.
