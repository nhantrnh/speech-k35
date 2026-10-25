# Emotion-LLaMA (NeurIPS 2024, A*)

- **Paper:** *Emotion-LLaMA: Multimodal Emotion Recognition and Reasoning with Instruction Tuning*. Zebang Cheng, Zhi-Qi Cheng et al. (Shenzhen Tech. Univ., CMU, Alibaba, NUS, CASIA). arXiv: https://arxiv.org/abs/2406.11161 · Code: https://github.com/ZebangCheng/Emotion-LLaMA
- **Một câu tóm tắt:** Nhóm tác giả tự động sinh bộ dữ liệu instruction đa phương thức MERR (28.618 mẫu coarse + 4.487 mẫu fine), rồi instruction-tune LLaMA2-7B (LoRA) nhận đầu vào là token từ HuBERT (audio) và ba encoder hình ảnh, để vừa nhận dạng vừa giải thích cảm xúc.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Nhận dạng cảm xúc đa phương thức (audio + video + text) trên clip phim/TV, kèm *emotion reasoning*: sinh lời giải thích bằng ngôn ngữ tự nhiên cho nhãn dự đoán.

**Gap.** Các MLLM tổng quát (vd. GPT-4V) không xử lý được audio và bỏ sót micro-expression trên khuôn mặt. Tác giả cho rằng nguyên nhân chính là thiếu dữ liệu instruction chuyên về cảm xúc đa phương thức. Bộ EMER chỉ có 100 mẫu gán tay (tr. 1–2, 20).

**Giải pháp.** (i) Pipeline tự động gán nhãn MERR: chọn khung hình đỉnh theo Action Unit, mô tả bằng MiniGPT-v2, Qwen-Audio và LLaMA-3. (ii) Mô hình Emotion-LLaMA: encoder đông cứng → linear projection → token đưa vào LLaMA2-chat 7B + LoRA. (iii) Huấn luyện coarse-to-fine theo kiểu multi-task, gồm hai nhiệm vụ recognition và reasoning (tr. 3–5).

## 2. Deep dive

### 2.1 Research gap
- Các phương pháp fusion truyền thống chủ yếu xử lý feature interaction và modality completion, chưa khai thác tương tác ở mức tri thức, vốn cần cho suy luận cảm xúc (tr. 1).
- GPT-4V có hai điểm yếu: không xử lý được audio và không nhận ra micro-expression (tr. 1). Các MLLM có nhận audio như PandaGPT, Video-LLaMA cũng không nổi bật, mà tác giả giải thích là do trích xuất thông tin cảm xúc từ audio kém hiệu quả (tr. 6–7).
- LLaVA và EmoVIT sinh instruction data nhưng không có audio. AffectGPT/EMER vì chi phí cao chỉ gán tay được 100 mẫu (tr. 2, 20).

### 2.2 Giải pháp
1. **Xây MERR** (Alg. 1, tr. 3–4; App. A, tr. 18–21):
   - Lấy nguồn từ hơn 70.000 clip chưa gán nhãn của MER2023 (tr. 10).
   - OpenFace trích AU. Gán pseudo-label bằng luật tổ hợp AU (Bảng 10) và chọn *peak frame* có tổng cường độ AU lớn nhất (Eq. 1).
   - Sinh các mô tả thành phần: AU → mô tả biểu cảm C_ved; MiniGPT-v2 mô tả bối cảnh C_vod; **Qwen-Audio mô tả giọng điệu C_atd**; phụ đề C_ls.
   - LLaMA-3 tổng hợp các mô tả trên thành mô tả đa phương thức C_md. Bốn chuyên gia bỏ phiếu chọn ra 4.487 mẫu fine-grained (tr. 20).
   - MERR có 9 lớp, trong đó có thêm *doubt* và *contempt* (tr. 18).
2. **Kiến trúc** (Hình 2, tr. 4–5):
   - Audio: **HuBERT-Chinese large** (đông cứng) cho ra **một audio token duy nhất**.
   - Hình ảnh: MAE (khuôn mặt, average pooling qua 16 frame), VideoMAE (động học khuôn mặt) và EVA (peak frame 448×448, có cả bối cảnh) cho ra ba visual token.
   - Mỗi feature đi qua linear riêng lên 4096 chiều, rồi nối với text token theo template `[INST] <VideoFeature> <AudioFeature> [Task] Prompt [/INST]` (tr. 4, 6).
3. **Huấn luyện** (tr. 5–6):
   - Giai đoạn 1 pretrain trên 28.618 mẫu coarse. Giai đoạn 2 instruction-tune trên 4.487 mẫu fine, cộng với MER2023 và DFEW.
   - Loss là autoregressive LM. Mỗi mẫu được gán ngẫu nhiên một trong hai tác vụ `[emotion]` hoặc `[reason]`.
   - LoRA r=64, α=16 trên W_q và W_v; tổng cộng 34M tham số train (0,495%).
   - Train trên 4×A100, 300.000 bước, khoảng 20 giờ.

## 3. Kết quả

- **Dữ liệu:**
  - MERR: 28.618 / 4.487 mẫu, phần lớn clip dài 2–4 giây (tr. 20).
  - MER2023: tiếng Trung, phim/TV; tập train chỉ 3.373 mẫu (tr. 10).
  - MER2024 có hai track NOISE và OV, cùng nguồn tiếng Trung.
  - DFEW: 7 lớp, clip phim.
  - EMER: dùng để đánh giá reasoning.
- **Metric:**
  - MER2023/MER2024-NOISE: F1, cụ thể là WAF, tức F1 trung bình có trọng số theo số mẫu mỗi lớp (tr. 31).
  - DFEW: **UAR** (trung bình recall các lớp) và **WAR** (recall có trọng số, tương đương accuracy) (tr. 31).
  - MER-OV: trung bình của Accuracy_s và Recall_s.
  - EMER: Clue Overlap và Label Overlap (thang 0–10), **do ChatGPT gpt-3.5-turbo chấm** (tr. 6, 32).
- **Baseline / protocol:**
  - Các MLLM khác ở chế độ zero-shot trên DFEW, EMER và MER-OV.
  - Các phương pháp SOTA chuyên biệt sau fine-tune: DFEW gồm MAE-DFER, S2D…; MER2023 gồm VAT, FBP và baseline của challenge.

**Bảng số chính**

| Thiết lập | Kết quả | Nguồn |
|---|---|---|
| MER2023-SEMI, A+V+T | F1 0,9036 (VAT, A+V: 0,8911) | Bảng 3, tr. 8 |
| MER2023, Emotion-LLaMA A+V | F1 0,8905 | Bảng 3, tr. 8 |
| MER2023, chỉ HuBERT (A) | F1 0,8511; wav2vec 2.0: 0,4028; VGGish: 0,5481 | Bảng 3, tr. 8 |
| Ablation encoder: chỉ HuBERT | F1 0,8394 | Bảng 6, tr. 9 |
| Ablation: cả 3 encoder hình ảnh, không audio | F1 0,7122 | Bảng 6, tr. 9 |
| Ablation: HuBERT + 3 encoder hình ảnh | F1 0,8910 | Bảng 6, tr. 9 |
| Ablation: Whisper / Wav2Vec làm audio encoder | F1 0,5324 / 0,4893 | Bảng 6, tr. 9 |
| DFEW zero-shot | UAR 45,59 / WAR 59,37 (GPT-4V: 47,69 / 54,85) | Bảng 2, tr. 7 |
| DFEW fine-tune | UAR 64,21 / WAR 77,06 (S2D: 61,82 / 76,03) | Bảng 2, tr. 7 |
| EMER | Clue 7,83 / Label 6,25 (Valley: 7,24 / 5,77) | Bảng 1, tr. 6 |
| MER2024-OV | Avg 66,10 (GPT-4V: 57,58) | Bảng 4, tr. 8 |
| MER2024-NOISE | WAF 84,52%, hạng 1 | tr. 35 |

**Cái gì work, cái gì không, vì sao**
- *Tác giả nêu:*
  - Kết hợp nhiều góc nhìn hình ảnh tốt hơn từng encoder riêng lẻ (0,7122 so với tối đa 0,6762), và audio bổ sung cho vision (tr. 9).
  - Về dữ liệu instruction: dùng mô tả "Raw" (nối thô) cho Clue/Label 5,54/4,31; coarse cho 7,41/5,56; fine cho 7,83/6,25 (Bảng 7, tr. 10).
  - Pretrain trên MERR (0,9036) tốt hơn pseudo-label toàn bộ 73.148 mẫu (0,8950) và high-confidence với 36.490 mẫu (0,8831) (Bảng 8, tr. 10).
  - Zero-shot gần như bằng 0 ở lớp *disgust* (0,00) và rất thấp ở *fear* (3,31). Tác giả cho là do ràng buộc an toàn của LLM và mất cân bằng lớp (tr. 7, 33).
- *Nhận xét của người đọc (quan trọng với nhóm):*
  - **Audio là modality mạnh nhất.** Chỉ HuBERT đã đạt 0,8394, gấp đôi phần lớn các encoder audio khác. Thêm toàn bộ vision chỉ tăng +0,052; thêm text tăng tiếp +0,013 (0,8905 → 0,9036).
  - Chênh lệch giữa HuBERT (0,85) và wav2vec 2.0/Whisper (0,40–0,53) nhiều khả năng đến từ việc HuBERT được **pretrain trên tiếng Trung, khớp ngôn ngữ với MER2023**. Đây là suy luận của người đọc; bài không tách riêng yếu tố ngôn ngữ và kích thước mô hình.
  - Toàn bộ thông tin audio bị nén vào **một token**. LLM chủ yếu làm bộ phân loại/sinh văn bản phía trên feature đông cứng.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Pipeline sinh instruction data tự động, rẻ, có thể mở rộng. MERR được công bố ở dạng JSON mô tả, kèm mã nguồn và trọng số mô hình (tr. 10, 44).
- Kết quả SOTA trên nhiều benchmark, kể cả trong điều kiện có nhiễu (MER2024-NOISE).
- Có ablation rõ ràng về encoder và về chất lượng dữ liệu instruction.
- Vừa đưa ra nhãn vừa có giải thích, nên dễ diễn giải hơn mô hình chỉ phân loại.

**Nhược điểm**
- Một phần nhỏ mẫu bị lệch giữa các cue cảm xúc khi sinh dữ liệu tự động (tác giả tự nêu, checklist tr. 43).
- Lớp Neutral có điểm đánh giá người thấp nhất vì cue mặt và giọng yếu, khó tự động gán nhãn (tác giả tự nêu, tr. 21).
- Mất cân bằng lớp: disgust và fear kém (tác giả tự nêu, tr. 33–34).
- Pseudo-label ban đầu dựa **chỉ vào AU khuôn mặt**, nên MERR thiên về thị giác, và audio chỉ đóng vai trò mô tả phụ (nhận xét của người đọc).
- Metric reasoning do ChatGPT chấm, chỉ có một lần chạy, không có error bar; tác giả trả lời NA về độ ý nghĩa thống kê (tr. 45–46) (nhận xét của người đọc).
- Chỉ đánh giá trên dữ liệu phim/TV, chủ yếu tiếng Trung; không có thí nghiệm audio-only cho SER thuần, cũng không thử ngôn ngữ khác (nhận xét của người đọc).
- Chi phí cao: 4×A100 trong khoảng 20 giờ, cộng LLM 7B (nhận xét của người đọc).

## 5. Take-away
- Trong MER video phim, **encoder audio pretrain tốt là đóng góp lớn nhất**, còn LLM và vision chỉ cộng thêm vài điểm F1.
- Việc chọn SSL encoder phù hợp (nhiều khả năng là khớp ngôn ngữ) có thể tạo chênh lệch hơn 0,3 F1 (Bảng 3, 6).
- Chất lượng instruction data quan trọng: mô tả được LLM tổng hợp tốt hơn hẳn mô tả nối thô (Bảng 7).
- Pseudo-label có chọn lọc trên dữ liệu chưa gán nhãn giúp ích khi tập train nhỏ (Bảng 8).
- Khi đánh giá trên dữ liệu mất cân bằng nên báo cáo UAR; WAR/accuracy dễ che giấu các lớp hiếm.

## 6. Future work
- *Tác giả đề xuất:*
  - Xử lý mất cân bằng lớp bằng oversampling, sinh mẫu tổng hợp hoặc loss có trọng số theo lớp (tr. 33–34).
  - Khắc phục hạn chế khi gán nhãn lớp Neutral (tr. 21).
  - Tìm hiểu vấn đề "disgust" bị chặn bởi ràng buộc an toàn của LLM (tr. 7).
- *Vấn đề mở (người đọc):*
  1. Emotion-LLaMA chưa được kiểm chứng khi chỉ có audio, hoặc với ngôn ngữ ít tài nguyên.
  2. Nén audio thành một token có làm mất thông tin prosody theo thời gian không?
  3. Pipeline sinh mô tả giọng điệu (Qwen-Audio) chưa được đánh giá độ đúng riêng cho từng ngôn ngữ.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy lại hoặc tái sử dụng trên ViSEC?**
- **Toàn bộ Emotion-LLaMA thì không khả thi.** Mô hình cần LLaMA2-7B, ba encoder hình ảnh và GPU A100. ViSEC lại không có video, nên các visual token và pipeline AU hoàn toàn không dùng được.
- **Phần tái sử dụng được** là ý tưởng "SSL speech encoder đông cứng + linear head". Đây cũng chính là baseline hiện tại của nhóm.
- Thí nghiệm rẻ, chạy được trên CPU/Colab:
  - Thử thêm **HuBERT/wav2vec2 pretrain trên tiếng Việt hoặc đa ngôn ngữ** (XLS-R, các checkpoint wav2vec2 tiếng Việt trên HuggingFace), so sánh với emotion2vec+ trong cùng protocol 5-fold speaker-independent.
  - Mục đích là kiểm tra giả thuyết "khớp ngôn ngữ" mà Bảng 3 và 6 gợi ý.
- Có thể thử **Qwen-Audio zero-shot** trên một tập con ViSEC trên Colab, xem như baseline LLM. Tuy vậy, Qwen-Audio chỉ đạt UAR 25,23 trên DFEW (Bảng 2, tr. 7), nên kỳ vọng thấp.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp**
1. **Nghiên cứu encoder khớp ngôn ngữ cho SER tiếng Việt:** so sánh encoder đa ngôn ngữ, encoder tiếng Việt và emotion2vec. Bài này có bằng chứng gián tiếp rằng lựa chọn encoder chi phối kết quả.
2. **Chọn pseudo-label có chọn lọc** (Bảng 8) trên audio tiếng Việt chưa gán nhãn (podcast, phim) để tăng dữ liệu. Cách này giúp giảm ảnh hưởng của việc một speaker chiếm 42% dữ liệu.
3. Thay vì nén thành một token, có thể **pool có trọng số theo layer hoặc theo thời gian**. Hướng này khớp với quan sát của nhóm: trung bình 8 layer tăng UA từ 50 lên 53%.
4. Báo cáo UA/WA và confusion matrix theo lớp, vì lớp Neutral được chính tác giả xác nhận là khó (tr. 21).

## 8. Ghi chú độ tin cậy
- Các Hình 3–10 (xác suất dự đoán, phân bố lớp, confusion matrix, ablation learning rate/tỉ lệ dữ liệu, bảng xếp hạng MER2024) không trích xuất được thành số. Vì vậy không có số liệu từ các hình đó.
- Bảng 3 ghi Emotion-LLaMA A+V là 0,8905, còn Bảng 6 ghi HuBERT + 3 encoder hình ảnh là 0,8910. Có thể đây là hai cấu hình khác nhau; bài không giải thích chênh lệch.
- Bảng 8 có chỗ không khớp: văn bản ghi F1 0,7977 cho standard training, còn bảng ghi 0,7917 (tr. 10).
- Bảng 6 không nói rõ tập đánh giá; người đọc giả định là MER2023.
- Nhận định "HuBERT mạnh vì khớp tiếng Trung" là suy luận của người đọc. Bài chỉ ghi "HuBERT-Chinese large" (tr. 6) mà không có thí nghiệm kiểm soát.
- Bảng 15 (so sánh dataset) bị lệch cột khi trích xuất, nên không dùng.
