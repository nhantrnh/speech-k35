# AffectGPT: MLLM cho hiểu cảm xúc đa phương thức (ICML 2025 oral, A*)

- **Paper:** *AffectGPT: A New Dataset, Model, and Benchmark for Emotion Understanding with Multimodal Large Language Models*. Zheng Lian et al. (CASIA, Oulu, Tsinghua, ...). arXiv: https://arxiv.org/abs/2501.16566. Code + dữ liệu: https://github.com/zeroQiaoba/AffectGPT
- **Một câu tóm tắt:** Bài báo xây bộ dữ liệu mô tả cảm xúc lớn MER-Caption (115K mẫu) bằng quy trình "model-led, human-assisted", đề xuất AffectGPT (MLLM có module *pre-fusion* audio–video đặt trước LLM) và benchmark MER-UniBench với metric riêng cho đầu ra dạng văn bản tự do.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Multimodal emotion recognition (MER) chuyển từ phân loại vào một tập nhãn cố định (Ekman 6 lớp) sang *emotion understanding*: MLLM sinh mô tả bằng ngôn ngữ tự nhiên, có thể nêu nhiều cảm xúc chi tiết cùng tồn tại (tr. 1–2, Hình 1).

**Research gap.** (i) Thiếu dataset lớn có nhãn mô tả cảm xúc chất lượng: gán nhãn thủ công thì đắt và mô tả thiếu, gán nhãn tự động thì chất lượng kém. (ii) Các MLLM hiện có dồn toàn bộ việc fusion đa phương thức vào LLM. (iii) Chưa có cách đánh giá định lượng cho đầu ra dạng văn bản tự do (tr. 2).

**Giải pháp.** (1) MER-Caption/MER-Caption+: các mô hình tự sinh mô tả, còn human prior dùng để chọn mô hình và lọc mẫu. (2) AffectGPT: thêm pre-fusion (Q-Former hoặc attention) trên đặc trưng audio/video trước khi đưa vào LLM Qwen2.5 + LoRA. (3) MER-UniBench gồm 9 tập dữ liệu, 3 tác vụ, với các metric set-level F_s, HIT và WAF (tr. 2–7).

## 2. Deep dive

### 2.1 Research gap
- Annotation: cách human-based thì "costly", và "humans tend to focus on main cues, resulting in brief and incomplete descriptions". Cách model-based thiếu human proofreading nên "insufficient label quality". Cách human-led model-assisted (OV-MERD, 332 mẫu) thì khó mở rộng quy mô (tr. 2–3, Bảng 1).
- Theo tác giả, kiến trúc MLLM "leave everything of multimodal fusion to LLMs, which is insufficient for MER" (tr. 2, tr. 5). Các model cảm xúc trước đó hoặc chỉ dùng một modality, hoặc dồn hết tương tác cross-modal vào LLM như Emotion-LLaMA (Phụ lục A.2, tr. 14).
- Đầu ra free-form có số nhãn thay đổi, nên accuracy truyền thống "not suitable" (tr. 6).

### 2.2 Giải pháp
**Dữ liệu (tr. 3–4, Hình 2):**
1. *Description generation:* trước tiên gán nhãn chi tiết cho một tập nhỏ, rồi dùng tập này để chọn mô hình. Kết quả chọn được SALMONN (ALLM, sinh audio cue), Chat-UniVi (VLLM, sinh visual cue) và GPT-3.5 để gộp các cue với transcript. Thay GPT-3.5 bằng LLM mã nguồn mở thì hiệu năng giảm (tr. 3; Bảng 10, tr. 17).
2. *Low-level filtering:* dùng TalkNet bỏ các mẫu mà người xuất hiện trên hình không phải người đang nói (độ chính xác >90%), đồng thời bỏ các mô tả có độ dài nằm ở hai đuôi phân phối (tr. 4).
3. *High-level filtering ("model-based crowdsourcing"):* huấn luyện nhiều classifier emotion/sentiment (CLIP ViT-L + HuBERT-L, attention fusion) trên các dataset có nhãn người, rồi majority vote. Mẫu nào có nhãn trích từ mô tả lệch với nhãn vote thì bị loại (tr. 4). Kết quả: 115.595 mẫu (MER-Caption) và 31.327 mẫu (MER-Caption+) (Bảng 1, tr. 3). Dữ liệu thô lấy từ phần không nhãn của MER2024 (tr. 3).

**Mô hình (tr. 5–6, Hình 3):** audio encoder HuBERT-L, video encoder CLIP ViT-L (frozen), sau đó là projector và pre-fusion, rồi đến LLM Qwen2.5 (frozen, LoRA rank 16). Mô hình được huấn luyện autoregressive để tối đa P(R | X_v, X_a, X_t, Q) (Eq. 1–2).
- *Q-Former pre-fusion:* nối Z_a và Z_v theo trục thời gian, cộng positional encoding, rồi dùng K learnable query cross-attend vào đó (Eq. 3–4).
- *Attention pre-fusion (mặc định tốt nhất):* average-pool từng modality, tính trọng số attention giữa 2 modality bằng W ∈ R^{2×2d}, ra vector fused Z_f ∈ R^d (Eq. 5–7).
- Chi tiết huấn luyện: tối đa 60 epoch × 5000 iteration, batch 3, AdamW, lr 1e-5, chạy trên A100 80GB (tr. 14–15).

**Metric (tr. 6–7):** đầu ra free-form được Qwen2.5 trích thành danh sách nhãn (Phụ lục E, tr. 16), sau đó gom synonym qua 3 mức (base form → synonym → emotion wheel; dùng 5 wheel, tr. 20).
- Fine-grained: F_s là trung bình set-level precision/recall trên các wheel.
- Basic emotion: HIT = 1 nếu nhãn thật nằm *trong* tập nhãn dự đoán.
- Sentiment: WAF.

## 3. Kết quả

- **Dữ liệu:** Train trên MER-Caption+. Test (Bảng 11, tr. 19) gồm OV-MERD+ (532 mẫu), MER2023 (411), MER2024 (1.169), IEMOCAP Session 5 (1.241, 4 lớp), MELD test (2.610), CMU-MOSI (686), CMU-MOSEI (4.659), CH-SIMS (457), CH-SIMS v2 (1.034). Về ngôn ngữ: MER2023/2024 và CH-SIMS là tiếng Trung, MOSI/MOSEI là tiếng Anh (tr. 19–20); IEMOCAP và MELD là tiếng Anh. Video thường dài 2–5 giây (tr. 18).
- **Metric:** HIT (basic), WAF (sentiment), F_s (fine-grained). "Mean" là trung bình các metric chính trên 9 tập (tr. 7).
- **Baseline:** 15 MLLM (SALMONN, Qwen-Audio, SECap, Chat-UniVi, mPLUG-Owl, Emotion-LLaMA, ...) dùng trọng số chính thức, zero-shot, so theo từng tổ hợp modality (tr. 7, Bảng 9 tr. 15). Lưu ý: AffectGPT được train trên dữ liệu cảm xúc, còn baseline chỉ chạy zero-shot.

**Bảng số chính**

| Cấu hình | MER2023 HIT | IEMOCAP HIT | MOSEI WAF | OV-MERD+ F_s | Mean | Nguồn |
|---|---|---|---|---|---|---|
| SALMONN (A+T) | 55.53 | 46.84 | 67.03 | 45.00 | 57.89 | Bảng 2, tr. 7 |
| **AffectGPT (A+T)** | 72.94 | 55.68 | 80.74 | 59.98 | 72.18 | Bảng 2, tr. 7 |
| Emotion-LLaMA (A+V+T) | 59.38 | 55.47 | 67.66 | 52.97 | 64.17 | Bảng 2, tr. 7 |
| **AffectGPT (A+V+T)** | 78.54 | 60.54 | 80.90 | 62.52 | 74.77 | Bảng 2, tr. 7 |

| Ablation | MER-UniBench mean | Nguồn |
|---|---|---|
| **Chỉ audio** / chỉ face / chỉ text | **60.08** / 60.47 / 67.44 | Bảng 6, tr. 9 |
| audio+face+text | 74.77 | Bảng 6, tr. 9 |
| Không pre-fusion / Q-Former / Attention | 72.95 / 74.16 / 74.77 | Bảng 5, tr. 8 |
| Không lọc / low-level / low+high (E+S) | 68.91 / 69.54 / 74.77 | Bảng 4, tr. 8 |
| Train trên MERR-Fine / MAFW / MER-Caption+ | 64.55 / 58.16 / 74.77 | Bảng 3, tr. 8 |
| Audio encoder: ImageBind / data2vec / WavLM-L / HuBERT-L | 73.81 / 74.48 / 74.39 / 74.77 | Hình 4b, tr. 9 |
| Không LoRA / LoRA r=16 | 73.30 / 74.77 | Bảng 8, tr. 9 |

**Cái gì work, cái gì không, vì sao**
- *Tác giả nói:*
  - Dữ liệu là yếu tố lớn nhất. Đổi dataset huấn luyện làm mean dao động từ 21.65 lên 74.77 (Bảng 3).
  - Lọc 2 mức giúp tăng khoảng 6 điểm dù số mẫu ít hơn, tức "quality is as critical as quantity" (tr. 8).
  - Pre-fusion chỉ giúp thêm khoảng 1.8 điểm (Bảng 5).
  - Đổi LLM (74.40–75.12) hay đổi encoder thì gần như không ảnh hưởng (Hình 4).
  - Thêm modality không phải lúc nào cũng tốt hơn. Ví dụ MELD ở cấu hình V+T đạt 57.63, cao hơn A+V+T (55.65) (Bảng 2).
  - Dùng face tốt hơn frame một chút (Bảng 6).
- *Nhận xét của người đọc:*
  - **Text là modality mạnh nhất**: text-only 67.44 so với audio-only 60.08. Audio đơn lẻ chỉ ngang video.
  - Audio-only *có* báo cáo, nhưng chỉ dưới dạng một con số mean (Bảng 6). Không có kết quả audio-only theo từng tập (ví dụ IEMOCAP), nên không so trực tiếp được với SER UA/WA.
  - HIT dễ hơn accuracy vì mô hình có thể liệt kê nhiều nhãn, nên con số không so sánh trực tiếp với UA/WA truyền thống.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Dataset mô tả cảm xúc đa phương thức lớn nhất tại thời điểm công bố, có code và dữ liệu công khai (tr. 1, Bảng 1).
- Quy trình lọc tận dụng các classifier huấn luyện trên nhãn người, rẻ hơn kiểm tra thủ công. Có ablation rõ cho từng bước lọc.
- Benchmark thống nhất 9 tập dữ liệu, metric xử lý được vấn đề synonym và số nhãn thay đổi.
- Ablation khá đầy đủ: dataset, filtering, fusion, LLM, encoder, LoRA, số frame (Phụ lục N, tr. 22).

**Nhược điểm**
- MER-Caption+ chưa được kiểm tra thủ công nên có thể chứa mô tả sai (tác giả tự nêu, tr. 8).
- Bỏ các mẫu audio–video không khớp và chỉ xét video một người. Multi-person MER để lại cho future work (tác giả tự nêu, tr. 4, tr. 19).
- HIT không phạt các nhãn dư/sai, và chưa có metric cho các nhãn thừa (tác giả tự nêu, tr. 7).
- Chọn mô hình sinh mô tả dựa trên kết quả từng mô hình riêng lẻ, chưa dựa trên kết quả tổ hợp (tác giả tự nêu, tr. 17).
- Mô tả sinh ra phụ thuộc GPT-3.5 (API đóng). Thay bằng LLM mở thì kém hơn (tác giả tự nêu, tr. 3).
- Dữ liệu train chủ yếu là phim/TV tiếng Trung (MER2024), không có tiếng Việt. Khả năng tổng quát hóa sang ngôn ngữ khác chưa được kiểm chứng (nhận xét của người đọc).
- Phải train trên A100 80GB với LLM nhiều tỉ tham số, nên không chạy được trên CPU (nhận xét của người đọc).
- Pre-fusion tăng ít (khoảng 1.8 điểm) và không có độ lệch chuẩn/significance test cho Bảng 2–8 (nhận xét của người đọc).
- So sánh với baseline zero-shot chưa hoàn toàn công bằng, vì không fine-tune baseline trên cùng dữ liệu (nhận xét của người đọc).

## 5. Take-away
- Với emotion, **chất lượng và quy mô nhãn quan trọng hơn kiến trúc**: đổi LLM hay encoder gần như không ảnh hưởng, đổi dữ liệu thì thay đổi rất lớn.
- "Model-based crowdsourcing" (nhiều classifier vote để lọc pseudo-label) là kỹ thuật rẻ để làm sạch nhãn tự động.
- Fusion tường minh bên ngoài LLM, dùng các đặc trưng đã pooling, đơn giản mà vẫn hiệu quả. Kết quả này khớp với nhận định của MERBench rằng giữ thông tin thời gian không nhất thiết tốt hơn.
- Audio-only kém text-only rõ rệt trong khung MLLM. Ngữ cảnh lời nói (transcript) mang nhiều thông tin.
- Khi đánh giá đầu ra free-form cần pipeline trích nhãn và gom synonym, và metric HIT không tương đương accuracy.

## 6. Future work
- *Tác giả đề xuất:*
  - Xử lý các mẫu audio–video không khớp, tức tác động của người đối thoại (tr. 4).
  - Thêm kỹ thuật post-filtering cho MER-Caption+ (tr. 8).
  - Metric đánh giá các nhãn dư trong tác vụ basic emotion (tr. 7).
  - Chọn mô hình sinh mô tả theo kết quả tổ hợp (tr. 17).
  - Multi-person MER (tr. 19).
- *Vấn đề mở (người đọc):*
  - Đưa MLLM cảm xúc sang ngôn ngữ ít tài nguyên như tiếng Việt khi không có MER-Caption tương ứng.
  - Đánh giá speech-only một cách nghiêm ngặt, với UA/WA theo từng tập và speaker-independent.
  - Metric free-form có hiệu chỉnh: phạt nhãn sai thay vì chỉ tính "hit".

## 7. Liên hệ với đồ án của nhóm

**(a) Có chạy hoặc tái sử dụng trên ViSEC được không?**
- Train lại AffectGPT trên CPU hoặc Colab miễn phí là **không khả thi**: bài báo dùng A100 80GB, 60×5000 iteration, LLM Qwen2.5 cộng LoRA khoảng 40M tham số train thêm (tr. 14; Bảng 8, tr. 9).
- Inference zero-shot checkpoint chính thức với input **audio + transcript tiếng Việt** về lý thuyết có thể chạy trên Colab GPU nếu model vừa VRAM. Kích thước model không ghi trong text, cần kiểm tra repo. Kỳ vọng thấp vì dữ liệu train là tiếng Trung, encoder HuBERT-L pretrain tiếng Anh, và ViSEC không có video.
- Cách làm khả thi: ánh xạ đầu ra sang 4 lớp bằng cách trích nhãn (Phụ lục E) cộng gom synonym, rồi báo cả HIT lẫn UA (ép chọn 1 nhãn). Kết quả chỉ nên coi là một baseline MLLM zero-shot tham khảo, không phải hướng chính.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp cho Vietnamese SER**
1. **Model-based crowdsourcing để lọc nhãn hoặc pseudo-label:** huấn luyện vài classifier (emotion2vec+, WavLM, HuBERT kèm logistic regression) và dùng majority vote để (i) phát hiện mẫu nhãn nghi sai trong ViSEC, (ii) gán pseudo-label cho audio tiếng Việt không nhãn nhằm tăng dữ liệu cho các speaker thiểu số, giảm lệch do speaker chiếm 42% dữ liệu. Toàn bộ chạy được trên CPU.
2. **Attention pre-fusion nhẹ (Eq. 5–7):** áp cho fusion *nhiều encoder* hoặc *nhiều layer*. Đây là phiên bản có trọng số học được của việc "trung bình 8 layer" (đang cho UA ≈ 53%), có thể học trọng số theo layer/encoder thay vì trung bình đều. Chi phí rất thấp.
3. **Thêm nhánh text:** transcript ASR tiếng Việt (ví dụ PhoWhisper) cộng embedding text. Bảng 6 cho thấy text là modality mạnh nhất, nhưng cần kiểm tra nội dung câu trong ViSEC có mang cảm xúc hay không.

## 8. Ghi chú độ tin cậy
- Bảng 4 và Bảng 13 bị dính dòng trong file text. Các số được tách lại theo thứ tự cột, khá chắc nhưng nên đối chiếu với PDF.
- Số trong Hình 4 (LLM, encoder) và Hình 10 là nhãn trên biểu đồ được trích ra. Thứ tự cột suy từ trục: ImageBind, data2vec, WavLM-L, HuBERT-L.
- Ngôn ngữ của MER-Caption (raw từ MER2024): text chỉ nói MER2024 "widely used in Chinese MER research" (tr. 19). Việc dữ liệu là tiếng Trung là suy luận.
- Phụ lục J ghi IEMOCAP "merge surprise and happiness into happiness" (tr. 19). Có thể là lỗi, vì chuẩn thường là gộp excitement vào happiness. Chưa xác minh được.
- Kích thước Qwen2.5 dùng (số tỉ tham số) và yêu cầu VRAM khi inference không có trong text.
- Text không cho kết quả audio-only theo từng tập, chỉ có con số mean 60.08.
