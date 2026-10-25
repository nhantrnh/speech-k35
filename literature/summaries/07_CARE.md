# CARE: Content and Acoustic Representations of Emotions (IEEE/ACM TASLP 2025, Q1)

- **Paper:** *Leveraging Content and Acoustic Representations for Speech Emotion Recognition*. Soumya Dutta, Sriram Ganapathy (IISc Bangalore). arXiv: https://arxiv.org/abs/2409.05566 (bản v3, 26/08/2025). Code: https://github.com/iiscleap/CARE
- **Một câu tóm tắt:** CARE là mô hình self-supervised cỡ base (160M) gồm hai nhánh: nhánh semantic học bắt chước embedding câu của RoBERTa (tính trên transcript do Whisper sinh ra), nhánh acoustic học dự đoán đặc trưng PASE+ theo từng frame. Dùng embedding frozen của CARE cộng một classifier nhẹ kiểu SUPERB, mô hình có WF1 trung bình cao nhất trên 8 dataset, nhỉnh hơn cả SALMONN-13B.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Bài toán là SER khi dữ liệu có nhãn ít. Các mô hình lớn dễ overfit, còn SSL tổng quát (WavLM, HuBERT) lại được huấn luyện trên tiếng nói trung tính (tr. 1).

**Gap.** Các mô hình SSL chuyên cho cảm xúc như Vesper và emotion2vec chỉ khai thác tín hiệu âm học. Thông tin về nội dung lời nói (semantic) gần như chưa được đưa vào giai đoạn pre-training (tr. 1). Ngoài ra, mô hình nhỏ thì hiệu năng thấp, còn mô hình dựa trên LLM (SALMONN 7B/13B) thì tốn tài nguyên (tr. 2, Hình 1).

**Giải pháp.** CARE dùng hai encoder chạy trên chỉ một đầu vào là âm thanh: (i) encoder semantic được distill từ embedding RoBERTa đã mean-pool, tính trên transcript của Whisper-large-v3; (ii) encoder acoustic hồi quy đặc trưng PASE+ ở mức frame. Khi suy luận chỉ cần audio, không cần ASR (tr. 3–4).

## 2. Deep dive

### 2.1 Research gap
- Theo tác giả, cảm xúc còn phụ thuộc vào nội dung ngữ nghĩa, và nhận diện cảm xúc từ transcript thường hiệu quả hơn từ audio thô. Tuy vậy, "việc tích hợp nội dung lời nói vào pha pre-training của mô hình SER vẫn chưa được khai thác" (tr. 1).
- Các hướng multimodal hiện có mô hình hóa riêng từng modality rồi fusion, nên lúc suy luận cần cả text. CARE thì chỉ cần input một modality (tr. 2).
- Về trade-off hiệu năng và kích thước: SALMONN có 7B tham số, chi phí train và inference rất lớn (tr. 2).
- Random masking kém hiệu quả cho emotion so với masking có chọn lọc vào vùng năng lượng hoặc pitch cao (theo Vesper). Vì vậy tác giả chọn target là PASE+, gồm filter-bank, pitch và các LLD (tr. 3).

### 2.2 Giải pháp (Hình 2, tr. 3)
1. **Feature extractor (CNN) + common encoder (6 transformer):** sinh frame 20 ms, khởi tạo từ conv và 6 layer đầu của WavLM-base (tr. 3–4).
2. **Semantic encoder:** gồm 6 transformer lấy từ 6 layer cuối của RoBERTa-base và được **frozen**. Trước và sau mỗi layer có một 1D-conv adapter (kernel 5, 768→768). Adapter đứng trước downsample chuỗi ×3, adapter đứng sau upsample ×3; các adapter được khởi tạo ngẫu nhiên. Đầu ra được average-pool rồi so với y_text, tức RoBERTa mean-pool trên transcript Whisper-large-v3 (WER 12,53%) (tr. 3–4).
3. **Acoustic encoder:** gồm 6 transformer lấy từ 6 layer cuối của WavLM-base, tiếp theo là một lớp FC 768→256 để hồi quy PASE+ 256 chiều, downsample xuống 50 Hz (tr. 3).
4. **Loss:** L = L_sem (MSE mức câu) + λ·L_acoust (MSE mức frame), với λ = 1. Thử λ = 0,1 thì kết quả kém hơn, còn λ = 10 không tốt hơn λ = 1 (tr. 4–5).
5. **Pre-training:** MSP-PODCAST, 149.307 câu, 230 giờ, chia 80/20 train/val. Cắt hoặc pad về 5 s, AdamW, lr 1e-5, batch 128, 200.000 bước (tr. 4–5).
6. **Downstream protocol (giống baseline của nhóm, điểm khác ghi rõ bên dưới)** (tr. 4–5):
   - Lấy **13 biểu diễn layer**: 1 từ conv extractor, 6 từ common encoder, 6 từ phép concat [acoustic layer i ; output conv-adapter sau semantic layer i], mỗi biểu diễn 1536 chiều. Output của conv và common được nhân đôi để đủ 1536 chiều.
   - Gộp các layer bằng **convex combination có trọng số học được** (SUPERB weighted sum), sau đó **mean-pool theo thời gian** thành vector 1536 chiều.
   - Classifier là **MLP 2 lớp** (hidden 256, ReLU), loss cross-entropy, AdamW, lr 1e-4, batch 32, 50 epoch. Chỉ học trọng số layer và head, upstream giữ frozen. Audio được cắt tối đa 30 s và pad tối thiểu 1 s.
   - Mọi baseline (kể cả SALMONN và SONAR) đều dùng chung backend này. Kết quả lấy trung bình trên 5 random init, đánh giá theo 5-fold (tr. 4–6).

## 3. Kết quả

- **Dữ liệu (Bảng I, tr. 4–5):** IEMOCAP-4 và IEMOCAP-6 (tiếng Anh), MELD (Anh, 7 lớp), CMU-MOSI (Anh, sentiment nhị phân), DAIC-WOZ (Anh, trầm cảm), RAVDESS-Song (Anh, hát, 23 ca sĩ, 1012 bản ghi), CaFE (Pháp Canada, 936 câu, 12 người nói), EmoDB (Đức, 535 câu, 10 người nói). Có thêm MSP-IMPROV (8438 câu, 12 diễn viên) cho bài toán hồi quy V/A/D (tr. 6).
- **Metric:** chỉ số chính là **weighted F1** (Eq. 4). UAR (tương đương UA) ghi trong ngoặc ở Bảng II. CCC dùng cho V/A/D (tr. 5–6).
- **Protocol:** 5-fold. Với RAVDESS, CaFE và EmoDB, tác giả tự tạo 5 split **speaker-independent** (ví dụ CaFE: 8 người train, 4 người chia đôi cho val và test) (tr. 5). Bảng I cho thấy MELD không speaker-independent. Cách chia fold của IEMOCAP không được mô tả.
- **Baseline:** WavLM, HuBERT, data2vec, emotion2vec (mỗi mô hình 94M), SONAR (600M), SALMONN-7B và SALMONN-13B (Bảng II). Ngoài ra có PASE+, Whisper, Whisper+RoBERTa và Teacher-fusion (Bảng IV).

**Bảng số chính (WF1 %, UAR trong ngoặc; Bảng II, tr. 6):**

| Dataset | HuBERT | emotion2vec | SALMONN-13B | CARE |
|---|---|---|---|---|
| IEMOCAP-4 | 65.0 (68.0) | 67.5# (69.0) | 72.9# (74.9) | 69.4 (70.1) |
| MELD | 45.3 (24.0) | 47.6# (27.4) | 52.6 (32.8) | 48.1 (28.8) |
| CaFE | 66.5 (69.1) | 59.3 (62.6) | 69.8 (71.4) | 77.0 (78.1) |
| EmoDB | 66.9 (68.2) | 64.4 (66.7) | 82.2 (84.1) | 83.4 (83.9) |
| Avg. (8 dataset) | 59.5 (57.0) | 58.7 (56.9) | 65.6 (63.1) | 66.0 (63.5) |

(# đánh dấu mô hình đã thấy dataset này trong lúc pre-training.)

Thành phần (WF1 trung bình, Bảng IV, tr. 8): Semantic+Common 62.16, Acoustic+Common 62.81, CARE đầy đủ 66.02, Teacher-fusion (1.6B) 60.78, PASE+ 51.62.

**Cái gì work, cái gì không (tác giả nói):**
- Kết hợp hai encoder luôn tốt nhất. Hai nhánh đơn lẻ cho kết quả tương đương nhau nhưng nắm giữ thông tin khác nhau. Trên 3 dataset ngoài miền (RAVDESS, CaFE, EmoDB), nhánh acoustic tốt hơn nhánh semantic (tr. 7).
- Khởi tạo semantic encoder bằng RoBERTa và dùng conv adapter đều cần thiết. Ở Bảng V (tr. 8), random init cho IEMOCAP-4 là 65.71, bỏ adapter (Trans.) là 65.89, fine-tune toàn bộ là 68.16, so với CARE là 69.39.
- Target RoBERTa dạng pooled tốt hơn Whisper (cả dạng pool lẫn dạng frame) và tốt hơn target mức frame (Hình 4, tr. 9). PASE+ tốt hơn eGeMAPS (Hình 3, tr. 9).
- Pre-training tiếp WavLM trên MSP-PODCAST (cùng 200k bước) chỉ có lợi trên IEMOCAP, còn trên các dataset khác vẫn thua nhánh Acoustic+Common có cùng 94M tham số (Hình 5, tr. 9). Vậy cái mang lại lợi ích là mục tiêu distillation, không phải chỉ dữ liệu cảm xúc.
- Trên MELD và CMU-MOSI, CARE thua Whisper+RoBERTa (75.14 so với 66.74 trên MOSI), vì ở các tập này text mang nhiều thông tin cảm xúc (tr. 7).
- Initialization: HuBERT-init cho EmoDB 86.51, cao hơn WavLM-init 83.41, nhưng trung bình thấp hơn (64.56 so với 66.02) (Bảng VI, tr. 8).

**Diễn giải của người đọc:** Ở nhóm base, mức tăng chủ yếu đến từ các dataset nhỏ ngoài miền (CaFE, EmoDB, RAVDESS), nơi phương sai lớn (±1.5–4.8). Trên IEMOCAP-4, CARE chỉ hơn emotion2vec khoảng 1,9 điểm WF1. Ngoài ra, emotion2vec trong bảng có trung bình (58.7) thấp hơn HuBERT (59.5), nên cách cấu hình emotion2vec ở đây (loại biểu diễn nào, layer nào) có thể chưa tối ưu.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Ý tưởng sạch: đưa thông tin "content" vào encoder chỉ dùng audio qua distillation, nên inference không cần ASR.
- Protocol so sánh công bằng: mọi upstream đều frozen và dùng chung một head, có báo cả UAR và độ lệch chuẩn qua 5 seed.
- Ablation đầy đủ: hai nhánh, adapter, initialization, loại target, continued pre-training.
- Có code công khai, kích thước 160M nên chạy được trên phần cứng nhỏ.

**Nhược điểm**
- Chỉ có 230 giờ dữ liệu pre-training **(tác giả tự nêu, tr. 10)**.
- Thua các mô hình LLM trên một số tập in-domain như CMU-MOSI **(tác giả tự nêu, tr. 10)**.
- Pre-training chỉ trên tiếng Anh, và teacher semantic là RoBERTa tiếng Anh, nên chưa rõ nhánh semantic có ý nghĩa gì với ngôn ngữ khác ngoài Anh/Pháp/Đức **(nhận xét của người đọc)**.
- Metric chính là weighted F1, dễ bị lớp đa số chi phối. UAR có báo nhưng thấp hơn đáng kể, ví dụ MELD 28.8 **(nhận xét của người đọc)**.
- Không mô tả cách chia fold của IEMOCAP. MELD lại không speaker-independent. Các dataset ngoài miền rất nhỏ (106–176 câu test), nên phương sai cao **(nhận xét của người đọc)**.
- Không có kiểm định thống kê, và một số con số "relative improvement" không khớp với hàng Avg (xem mục 8) **(nhận xét của người đọc)**.

## 5. Take-away
- Thông tin content và acoustic **bổ sung cho nhau**: gộp hai nhánh cho thêm khoảng 3–4 điểm WF1 trung bình so với từng nhánh riêng (Bảng IV).
- **Weighted sum các layer (SUPERB) + MLP nhỏ** là protocol chuẩn để so sánh các upstream frozen. Nên dùng nó thay cho việc chọn hoặc lấy trung bình layer thủ công.
- Teacher là embedding **pooled mức câu** tốt hơn target mức frame khi distill semantic cho SER (Hình 4).
- Với dữ liệu ngoài miền hoặc ngôn ngữ khác, **nhánh acoustic** chuyển giao tốt hơn nhánh semantic (tr. 7).
- Nếu chỉ thêm dữ liệu cảm xúc để pre-train tiếp (WavLM-Cont.) thì lợi ích hạn chế. Mục tiêu học mới là yếu tố quyết định (Hình 5).

## 6. Future work
- **Tác giả đề xuất:** mở rộng CARE sang SER multimodal speech+text (tr. 10). Họ đã có thử nghiệm sơ bộ: CARE+RoBERTa đạt 75.19 so với WavLM+RoBERTa 73.02 trên IEMOCAP-4 (tr. 9). Họ cũng ngầm gợi ý tăng lượng dữ liệu pre-training (tr. 10).
- **Vấn đề mở (người đọc):** (1) Một phiên bản CARE đa ngôn ngữ, trong đó teacher semantic là encoder text đa ngôn ngữ và ASR hoạt động tốt cho ngôn ngữ ít tài nguyên. (2) Đo xem lỗi ASR (WER) trên tiếng nói cảm xúc ảnh hưởng thế nào đến chất lượng teacher. (3) Đánh giá trên dữ liệu tự nhiên, không phải diễn xuất, của ngôn ngữ thanh điệu, nơi pitch vừa mang nghĩa từ vựng vừa mang cảm xúc.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC được không?**
- **Dùng checkpoint CARE như một upstream frozen thứ hai:** khả thi. Mô hình 160M chạy inference trên CPU được, ViSEC chỉ có 3,18 giờ audio. Có thể trích 13 layer (mỗi layer 1536 chiều), mean-pool rồi lưu ra file, sau đó chạy đúng pipeline 5-fold speaker-independent hiện tại (LogReg hoặc MLP). Cần kiểm tra repo có công bố trọng số pre-trained không (chưa xác minh).
- **Kỳ vọng:** nhánh acoustic có lẽ chuyển giao được sang tiếng Việt (như kết quả CaFE và EmoDB). Nhánh semantic được distill từ RoBERTa tiếng Anh nên khả năng thấp là mang được nội dung tiếng Việt. Nên báo riêng kết quả Acoustic+Common và CARE đầy đủ.
- **Pre-train lại CARE cho tiếng Việt** (Whisper → PhoBERT, 200k bước, batch 128) **không khả thi** với CPU hoặc Colab miễn phí.
- **Áp dụng protocol của họ:** thay phép lấy trung bình 8 layer (UA khoảng 53%) bằng **convex combination có trọng số học được** cùng MLP 2 lớp (hidden 256). Việc này rẻ, chạy được trên CPU nếu cache sẵn embedding theo frame hoặc theo layer đã pool. Đây là bước nâng cấp hợp lý tiếp theo sau kết quả 50% → 53%.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp cho SER tiếng Việt:**
1. **Baseline "Teacher-fusion" rẻ:** concat embedding emotion2vec với embedding PhoBERT pooled trên transcript của Whisper hoặc một ASR tiếng Việt (kiểu PASE+ ⊕ Whisper+RoBERTa ở tr. 7). Cách này đo trực tiếp xem nội dung lời nói có giúp SER tiếng Việt không. Cần lưu ý WER của ASR trên ViSEC.
2. **CARE-lite cho tiếng Việt:** giữ emotion2vec frozen, chỉ train một adapter nhỏ (conv và pool) để hồi quy embedding PhoBERT của transcript trên dữ liệu tiếng Việt không nhãn, rồi concat với embedding âm học. Việc này có thể làm trong giới hạn Colab GPU.
3. **Phân tích tách nhánh:** báo cáo xem với tiếng Việt (ngôn ngữ có thanh điệu), nhánh acoustic hay semantic đóng góp nhiều hơn, theo kiểu Bảng IV. Ngoài ra nên báo UA và cả WF1, đồng thời kiểm soát ảnh hưởng của người nói chiếm 42% dữ liệu.

## 8. Ghi chú độ tin cậy
- **Bảng I (tr. 4) bị lỗi ký hiệu:** cột ClassBal và Spkr.Ind. hiện thành "#" và "!". Tôi đoán "!" là ✓ và "#" là ✗. Theo cách hiểu này, MELD không speaker-independent, các dataset còn lại có. Điều này chưa kiểm chứng được với PDF.
- **Header Bảng II bị dính dòng.** Thứ tự tham số tôi đọc là WavLM/HuBERT/data2vec/emotion2vec mỗi cái 94M, SONAR 600M, SALMONN 7B và 13B, CARE 160M. Cột SALMONN-7B và 13B được suy ra theo thứ tự.
- **Một số "relative improvement" không tái tạo được từ hàng Avg:** 15,6% so với HuBERT (66.0/59.5 ≈ 10,9%), 29,76% so với PASE+, 8,08% của Acoustic+Common so với HuBERT. Có thể tác giả lấy trung bình relative theo từng dataset. Tôi giữ nguyên con số của tác giả và chưa xác minh.
- **Mâu thuẫn nhỏ:** ở tr. 7, baseline Whisper+RoBERTa được mô tả là "RoBERTa fine-tuned", trong khi phần mô tả baseline nói chỉ học trọng số layer và head. Bảng II còn trích dẫn WavLM là [34] (WavLLM) ở tr. 5, có vẻ là lỗi đánh máy.
- Hình 3–6 chỉ có trục, không có số trong text trích xuất, nên các nhận định về chúng lấy từ lời văn của tác giả.
- Chưa kiểm tra repo GitHub, nên không rõ checkpoint có được công bố hay không.
