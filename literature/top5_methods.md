# 5 bài đọc tập trung vào phương pháp (29/10/2026)

**Cách tìm:** chạy `scripts/07_lit_search.py`, port từ công cụ tìm tài liệu của luận văn.
- Tìm theo từ khoá ở 4 nguồn: OpenAlex, Semantic Scholar, Crossref, arXiv.
- Lần theo trích dẫn xuôi và ngược từ 8 bài hạt giống trong `lit_seeds.json`.
- Thu được 2.309 bài từ năm 2021, trong đó 1.477 bài liên quan. Danh sách đầy đủ: `raw/lit_search_2026-10-29.md`.
- Giới hạn: 8 truy vấn tìm theo từ khoá trên Semantic Scholar bị giới hạn tốc độ (HTTP 429). Phần lần theo trích dẫn trên Semantic Scholar vẫn chạy đủ.

**Tiêu chí chọn:**
- Bài phải đề xuất **phương pháp mới**. Bỏ benchmark, toolkit, dataset và review.
- Venue A\*/A/Q1, xuất bản 2023–2026.
- **Tải được toàn văn** (arXiv, ISCA Archive, bản mở) để cả nhóm đọc được. PDF nằm ở `papers/top5_methods/` (không đưa lên git).
- Có code, hoặc phương pháp đủ đơn giản để tự cài lại.
- Áp dụng được vào hướng của nhóm: ExHuBERT trên tiếng Việt (ViSEC).
- Năm bài thuộc 5 họ phương pháp khác nhau.

| # | Bài | Venue | Họ phương pháp | Phương pháp mới | Code | Dùng vào đồ án |
|---|---|---|---|---|---|---|
| 1 | **ExHuBERT**: Block Extension & Fine-tuning on 37 Emotion Datasets ([arXiv 2406.10275](https://arxiv.org/abs/2406.10275)) | Interspeech 2024 (A) | Mở rộng SSL đa ngữ liệu | Chèn thêm block khởi tạo 0 vào sau mỗi tầng HuBERT; fine-tune trên 37 bộ dữ liệu cảm xúc; đầu ra arousal × valence | [HF amiriparian/ExHuBERT](https://huggingface.co/amiriparian/ExHuBERT) (có trọng số) | Model chính. Đã có zero-shot, linear probe, fine-tune (`code/EXHUBERT.md`). Tóm tắt: [03](summaries/03_ExHuBERT.md) |
| 2 | **Vesper**: A Compact and Effective Pretrained Model for SER ([doi](https://doi.org/10.1109/taffc.2024.3369726)) | IEEE TAFFC 2024 (Q1), 96 trích dẫn | Pretrain SSL chuyên cho cảm xúc | Nén WavLM; masking theo vùng có nhiều cảm xúc; tự giám sát phân tầng và giữa các tầng | [HappyColor/Vesper](https://github.com/HappyColor/Vesper) (56★, không có trọng số) | Đối chiếu kết quả phân tích theo tầng của ExHuBERT (tầng giữa tốt nhất). Tóm tắt: [02](summaries/02_Vesper.md) |
| 3 | **Emo-DNA**: Emotion Decoupling and Alignment Learning for Cross-Corpus SER ([arXiv 2308.02190](https://arxiv.org/abs/2308.02190)) | ACM MM 2023 (A\*) | Thích nghi miền không cần nhãn | Contrastive tách đặc trưng cảm xúc khỏi đặc trưng bộ dữ liệu; căn chỉnh ở cả mức lớp và mức bộ dữ liệu | [Jiaxin-Ye/Emo-DNA](https://github.com/Jiaxin-Ye/Emo-DNA) (12★, có checkpoint) | Thay cho "trừ độ lệch": thích nghi từ dữ liệu tiếng Anh sang ViSEC không cần nhãn. Tóm tắt: [12](summaries/12_EmoDNA.md) |
| 4 | **CARE**: Leveraging Content and Acoustic Representations for SER ([arXiv 2409.05566](https://arxiv.org/abs/2409.05566)) | IEEE/ACM TASLP 2025 (Q1) | Distill hai nhánh ngữ nghĩa + âm học | Encoder có 2 nhánh: nhánh ngữ nghĩa học từ RoBERTa (qua lời ASR), nhánh âm học học từ PASE+; khi suy luận chỉ cần audio | [iiscleap/CARE](https://github.com/iiscleap/CARE) (5★, không có trọng số) | ViSEC không có transcript, nên đây là cách thêm thông tin ngữ nghĩa mà không cần text khi chạy. Tóm tắt: [07](summaries/07_CARE.md) |
| 5 | **PCM**: Pitch Contour Model with Transformer Cross-Attention for SER ([PDF](https://www.isca-archive.org/interspeech_2025/ryu25_interspeech.pdf)) | Interspeech 2025 (A) | Ghép đặc trưng cao độ vào model pretrain | Nhúng đường cao độ rồi ghép với đặc trưng wav2vec2 bằng cross-attention; phân tích chuẩn hoá cao độ và lệch ngôn ngữ (Anh / Hàn) | [snucclab/PCM](https://github.com/snucclab/PCM) (4★, có config Anh + Hàn) | Hướng cải tiến chính cho tiếng Việt có thanh điệu. Bài gốc ViSEC ([Pitch-fusion, ICASSP 2024](https://doi.org/10.1109/icassp48485.2024.10448373), hạng B) dùng cùng ý tưởng, tăng từ 61,7 lên 72,7. Tóm tắt: [13](summaries/13_PCM.md) |

## Chỉ dùng để trích số, không đưa vào 5 bài

- **EmoDim** ([doi](https://doi.org/10.1016/j.ins.2025.122956), Information Sciences 2025, Q1, code [vocievai/EmoDim](https://github.com/vocievai/EmoDim) thiếu script train). Có kết quả trên ViSEC (77,40 UA) nhưng **không tải được toàn văn**: ScienceDirect chặn, SSRN từ chối kết nối (29/10). Nếu nhóm lấy được bản đầy đủ qua thư viện trường thì có thể đưa lại vào danh sách.

## Bài dự phòng (cùng tiêu chí)

| Bài | Venue | Họ phương pháp | Code |
|---|---|---|---|
| SeeNet: Soft Emotion Expert and Data Augmentation ([doi](https://doi.org/10.1109/taffc.2025.3555406)) | IEEE TAFFC 2025 (Q1) | Nhãn mềm + augmentation | [ASolitaryMan/SeeNet](https://github.com/ASolitaryMan/SeeNet) |
| A Layer-Anchoring Strategy for Cross-Lingual SER ([arXiv 2407.04966](https://arxiv.org/abs/2407.04966)) | Interspeech 2024 (A) | Chọn tầng để chuyển giao giữa ngôn ngữ | Chưa thấy |
| Phonetically-Anchored Domain Adaptation for Cross-Lingual SER ([doi](https://doi.org/10.1109/taffc.2025.3530105)) | IEEE TAFFC 2025 (Q1) | Dùng nguyên âm chung làm điểm neo khi chuyển ngôn ngữ | Chưa tra |
| Prosody as Supervision (NOVA-ARC) ([arXiv 2604.17647](https://arxiv.org/abs/2604.17647)) | ACL 2026 (A\*) | Ngữ điệu làm tín hiệu giám sát, SER đa ngữ ít tài nguyên | Chưa thấy |
| Improving PTM-based SER from a Low-Level Speech Feature Perspective ([doi](https://doi.org/10.1109/tmm.2024.3410133)) | IEEE TMM 2024 (Q1) | Ghép MFCC với model pretrain, không fine-tune | Chưa đọc được (IEEE chặn) |

## Còn phải xác minh

- **EmoDim:** cần bản đầy đủ để xem họ chia fold theo người nói hay theo câu.
- **Bài IEEE TMM 2024:** chưa đọc được trang IEEE. Cần lấy qua thư viện trường.
