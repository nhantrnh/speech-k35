# SER Evals: benchmark SER in-domain và out-of-domain (Interspeech 2024, rank A)

- **Paper:** *SER Evals: In-domain and Out-of-domain Benchmarking for Speech Emotion Recognition*. Mohamed Osman et al. (Osman, Kaplan, Nadeem; Virginia Commonwealth University và realiz.ai). arXiv: https://arxiv.org/abs/2408.07851. Code: https://github.com/spaghettiSystems/serval
- **Một câu tóm tắt:** Bài báo dựng benchmark gồm 19 corpus cảm xúc đa ngôn ngữ, ít được dùng, để đo 9 backbone đóng băng cả trong miền (in-domain) lẫn zero-shot ngoài miền (OOD), và thấy encoder Whisper (mô hình ASR) tổng quát hóa tốt hơn các mô hình SSL chuyên dụng.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Các mô hình SSL (wav2vec2, HuBERT, WavLM) đạt kết quả cao trên SER, nhưng chưa rõ chúng tổng quát hóa ra sao sang ngôn ngữ khác và kiểu biểu đạt cảm xúc khác (tr. 1).

**Research gap.** Các benchmark hiện có (IEMOCAP, MSP-Podcast, EMO-SUPERB, SERAB) dùng ít bộ dữ liệu, ít ngôn ngữ và chủ yếu đo in-domain. Khả năng tổng quát hóa OOD gần như bị bỏ qua (tr. 1–2).

**Giải pháp.** Tác giả gom 19 bộ dữ liệu đa ngôn ngữ và ánh xạ nhãn về một không gian 8 lớp chung. Với mỗi backbone đóng băng, họ huấn luyện một MLP nhỏ trên từng bộ, rồi đánh giá trên mọi bộ để được một ma trận train × test. Phân phối lớp khác nhau giữa các bộ được hiệu chỉnh bằng logit adjustment. Từ ma trận đó, họ rút ra 3 chỉ số: ID (đường chéo), OOD theo bộ train (hàng) và OOD theo bộ test (cột) (tr. 2–3).

## 2. Deep dive

### 2.1 Research gap
- Benchmark SER thường chỉ gồm vài bộ dữ liệu quen thuộc, nên không phản ánh thực tế (tr. 1, dẫn [5]).
- Benchmark chỉ đo in-domain thì không thấy được khả năng tổng quát hóa OOD, vốn là yếu tố cốt lõi khi triển khai (tr. 1).
- Các nghiên cứu SER đa ngôn ngữ dùng SSL [4, 30] chỉ bao phủ ít ngôn ngữ (tr. 1–2). EMO-SUPERB và SERAB còn hạn chế về độ đa dạng ngôn ngữ và bộ dữ liệu, và không nhấn mạnh OOD (tr. 2).
- Tác giả cố ý chọn các corpus ít phổ biến để tránh overfit vào benchmark (tr. 1, 2).

### 2.2 Giải pháp (từng bước)
1. **Dữ liệu (tr. 1–2, Bảng 1):** 19 corpus. Audio dài tối đa 30 s. Nhãn được ánh xạ về 8 lớp chung; bảng ánh xạ chi tiết chỉ có trong code. 9 bộ được đánh dấu "OOD eligible", tức có đúng cùng tập lớp sau ánh xạ (không tính lớp "other"). Khi đo OOD, mẫu nhãn "other" bị bỏ và mô hình không được dự đoán lớp "other" (tr. 2).
2. **Backbone (Bảng 2, tr. 2):** w2v-bert-2.0 (580M), HuBERT-large (315M), WavLM-large (315M), CLAP music & speech (193M), MERT-v1-330M (315M), và encoder Whisper medium (307M), large, large-v2, large-v3 (636M). Mọi checkpoint lấy từ HuggingFace.
3. **Classifier (tr. 2):** MLP 2 lớp ẩn, khoảng 500K tham số, train 100 epoch, label smoothing 0.1. Điểm khác thường: MLP chạy **trên từng frame**, sau đó mới lấy trung bình các dự đoán. Cách thông thường là pooling feature trước rồi mới phân loại. Theo tác giả, cách này "giữ nhiều thông tin hơn, kết quả mạnh và ổn định hơn" (tr. 2), nhưng không có ablation định lượng đi kèm.
4. **Logit adjustment [9] (tr. 3):** khi đánh giá, logit được chỉnh theo chênh lệch phân phối lớp giữa tập train và tập test. Bài không ghi công thức cụ thể.
5. **Protocol (Hình 1, tr. 2–3):** train trên 80% của mỗi bộ, test in-domain trên 20% còn lại, test OOD trên toàn bộ các bộ eligible khác. Ma trận hiệu năng có hàng là bộ train, cột là bộ test. Chỉ số gồm: (1) trung bình đường chéo, tức in-domain separability; (2) trung bình theo hàng, bỏ đường chéo; (3) trung bình theo cột, bỏ đường chéo. Tất cả đo bằng macro-F1 (tr. 3).

## 3. Kết quả

- **Dữ liệu (Bảng 1, tr. 1):** Urdu (URDU, 400 mẫu, 6 speaker); German (EmoDB 535, Thorsten 2399 mẫu nhưng chỉ 1 speaker); Italian (EMOVO 588, DEMoS 9697); English (eNTERFACE 1293, MELD 12924/407 speaker, MEAD 31724, Expresso 11954); Spanish (MESD 1150); **Mandarin** (MASC 25636/68 speaker, CASIA 1200/4 speaker); Greek (AESDD 604); Turkish (BAUM 1398); Estonian (EEKK 1164); Russian (RESD 1396); French (CaFE 936); Persian (ShEMO 3000); Bangla (SUBESCO 7000). Số lớp sau ánh xạ dao động từ 4 đến 8.
  - **Ngôn ngữ thanh điệu:** chỉ có Mandarin (MASC, CASIA), và cả hai đều **không** OOD eligible (Bảng 1). Vì vậy kết luận OOD không nói gì về ngôn ngữ thanh điệu. Benchmark **không có tiếng Việt hay tiếng Thái**.
- **Metric:** macro-F1 (tr. 3). Ngoài ra có "Weighted Average" = (Avg OOD + Avg ID)/2 − λ·(Std OOD + Std ID)/2, với λ = 1.0 (tr. 4). Công thức trong file text bị vỡ dấu ngoặc; tôi tự tính lại cho Whisper-Large-v2 và ra đúng 0.3457, khớp với Bảng 3.
- **Baseline / protocol:** 9 backbone được so với nhau qua cùng một MLP probe. Bài không so với hệ SOTA nào đã công bố. Split là 80/20 cho mỗi bộ (Hình 1, tr. 2). Bài **không nói split có speaker-independent hay không**.

**Bảng số chính (macro-F1, Bảng 3, tr. 4):**

| Backbone | ID avg | ID std | OOD avg | OOD std | Weighted avg |
|---|---|---|---|---|---|
| Whisper-Large-v2 | 0.782 | 0.195 | 0.194 | 0.090 | 0.346 |
| Whisper-Large | 0.781 | 0.204 | 0.198 | 0.086 | 0.345 |
| Whisper-Large-v3 | 0.777 | 0.201 | 0.193 | 0.084 | 0.342 |
| Whisper-medium | 0.757 | 0.201 | 0.197 | 0.088 | 0.332 |
| WavLM-Large | 0.765 | 0.206 | 0.161 | 0.068 | 0.326 |
| CLAP Music & Speech | 0.743 | 0.215 | 0.148 | 0.056 | 0.310 |
| HuBERT Large | 0.733 | 0.207 | 0.157 | 0.067 | 0.308 |
| MERT v1 330M | 0.708 | 0.211 | 0.127 | 0.050 | 0.287 |
| w2v-bert-2.0 | 0.668 | 0.212 | 0.142 | 0.062 | 0.268 |

**Cái gì work, cái gì không, vì sao**
- *Tác giả nêu:* Whisper dẫn đầu cả ID lẫn OOD. Điều này đi ngược quan niệm rằng mô hình ASR không hợp với SER vì chỉ tập trung vào âm vị (tr. 1, 3, 4). HuBERT, MERT và w2v-bert-2.0 thấp nhất (tr. 3).
- *Tác giả nêu:* OOD dao động mạnh theo bộ train. Train trên BAUM tổng quát hóa tốt hơn nhiều so với train trên MELD (Hình 2, tr. 3). EMOVO, MELD và MEAD là các bộ khó nhất khi chưa thấy, còn URDU và AESDD dễ nhất (Hình 3, tr. 3). Std cao cho thấy độ bền vững vẫn là vấn đề mở (tr. 4).
- *Tác giả nêu:* logit adjustment "hiệu quả" (tr. 4), nhưng **không có ablation** có/không logit adjustment.
- *Nhận xét của người đọc:* OOD chỉ khoảng 0.13–0.20 macro-F1, trong khi ID khoảng 0.67–0.78. Khoảng cách này rất lớn, và zero-shot cross-corpus gần như vẫn chưa giải được. Whisper-medium (307M) có OOD avg (0.197) ngang Whisper-Large (0.198), nên kích thước mô hình không phải yếu tố chính. Việc Whisper thắng có thể một phần do dữ liệu pretrain đa ngôn ngữ (680k–5000k giờ, Bảng 2), không hẳn do mục tiêu ASR.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Quy mô lớn: 19 corpus, 13 ngôn ngữ, 9 backbone. Code, kết quả đầy đủ và log đều được công bố (tr. 1).
- Protocol ma trận train × test rõ ràng, tách được ba góc nhìn: ID, OOD theo nguồn và OOD theo đích.
- Dùng macro-F1 cùng logit adjustment để xử lý mất cân bằng lớp.
- Có phát hiện thực dụng: encoder Whisper đóng băng là feature extractor mạnh cho SER.

**Nhược điểm**
- Cần nghiên cứu thêm tính chất nào của bộ dữ liệu giúp tổng quát hóa tốt (tác giả tự nêu, tr. 3, 6).
- Độ bền vững còn thấp, std cao (tác giả tự nêu, tr. 4).
- Không có ablation cho logit adjustment và cho cách frame-wise MLP so với pooling (nhận xét của người đọc).
- Không nói split có speaker-independent hay không. Thorsten chỉ có 1 speaker, CASIA chỉ có 4, nên điểm in-domain có thể bị thổi phồng do lẫn speaker (nhận xét của người đọc).
- Chỉ dùng layer cuối hay có tổng hợp nhiều layer: bài không nói rõ. Mỗi backbone dùng một cấu hình duy nhất, không tune (nhận xét của người đọc).
- Không có emotion2vec hay mô hình SER chuyên dụng trong danh sách so sánh (nhận xét của người đọc).
- Ngôn ngữ thanh điệu không có mặt trong phần OOD. Bảng ánh xạ nhãn chỉ có trong code (nhận xét của người đọc).
- Văn bản có chỗ thiếu nhất quán: Hình 3 chỉ liệt kê 9 bộ eligible, nhưng phần chữ lại nói URDU và AESDD (không eligible) là dễ nhất (nhận xét của người đọc).

## 5. Take-away (học được gì)
- Encoder Whisper đóng băng cùng một probe nhỏ là baseline SER mạnh và đáng thử ngang hàng với các mô hình SSL.
- Điểm in-domain cao (khoảng 0.78) không bảo đảm tổng quát hóa: OOD chỉ khoảng 0.2. Nên luôn báo cáo thêm đánh giá cross-corpus.
- Phân loại theo từng frame rồi lấy trung bình dự đoán là một lựa chọn thay cho mean-pooling feature, rẻ và dễ thử.
- Mất cân bằng lớp nên xử lý ở bước suy luận bằng logit adjustment, và nên báo cáo bằng macro-F1.
- Bộ train quyết định nhiều đến khả năng tổng quát hóa: BAUM tốt, MELD kém.

## 6. Future work
- **Tác giả đề xuất (tr. 4):** domain adaptation, few-shot learning, meta-learning, và nghiên cứu tính chất nào của bộ dữ liệu giúp tổng quát hóa.
- **Vấn đề mở theo người đọc:**
  1. Đưa ngôn ngữ thanh điệu (Mandarin, tiếng Việt) vào phần OOD, để xem F0 vừa mang thanh điệu vừa mang cảm xúc có làm chuyển giao khó hơn không.
  2. Phân tích theo từng layer của Whisper và các SSL, thay vì chỉ một cấu hình.
  3. Lặp lại benchmark với split speaker-independent bắt buộc.

## 7. Liên hệ với đồ án của nhóm

**(a) Có chạy hoặc tái dùng được trên ViSEC không?** Có, ở mức probe.
- Repo `serval` dùng HuggingFace để trích feature và MLP khoảng 500K tham số (tr. 2). Có thể thêm ViSEC như một dataset mới, với ánh xạ 4 lớp neutral/angry/happy/sad. Riêng split 80/20 cần thay bằng 5-fold speaker-independent, vì ViSEC có một speaker chiếm 42% dữ liệu.
- Với CPU: ViSEC dài 3.18 h. Trích feature một lần bằng encoder Whisper-medium (307M) là khả thi trên laptop, dù chậm. Whisper-large (636M) nên chạy trên Colab GPU. Sau đó cache embedding và train probe trên CPU.
- Cách làm rẻ nhất: giữ pipeline LR hiện tại và chỉ thay emotion2vec+base bằng encoder Whisper, so ở cả mean-pool layer cuối lẫn trung bình các layer. Bài báo gợi ý Whisper-medium có OOD gần bằng Large (Bảng 3, tr. 4), nên đây là lựa chọn tiết kiệm.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp**
- So sánh Whisper và emotion2vec trên tiếng Việt. Bài báo không đo emotion2vec, và không có ngôn ngữ thanh điệu trong phần OOD, nên đây là một khoảng trống thật.
- Thử phân loại theo từng frame rồi lấy trung bình dự đoán, thay cho mean-pooling, rồi đo xem UA thay đổi bao nhiêu so với 50–53%.
- Dùng logit adjustment để bù mất cân bằng lớp trên ViSEC.
- Đánh giá zero-shot cross-lingual: train trên các corpus khác (CASIA, SUBESCO, EmoDB…), test trên ViSEC theo 4 lớp chung, và ngược lại. Đây là cách đặt tiếng Việt vào khung OOD của bài báo, một đóng góp nhỏ nhưng mới.

## 8. Ghi chú độ tin cậy
- Hình 2 và Hình 3 là biểu đồ cột; file text chỉ còn nhãn trục, không có giá trị số. Các nhận định về BAUM/MELD và EMOVO/MELD/MEAD lấy từ phần chữ (tr. 3).
- Công thức Weighted Average bị vỡ khi trích xuất. Tôi suy ra dạng (ID+OOD)/2 − λ(stdID+stdOOD)/2 và kiểm tra khớp với hàng Whisper-Large-v2 trong Bảng 3.
- Số lớp, số speaker và số mẫu trong Bảng 1 là số sau khi ánh xạ nhãn. Chi tiết ánh xạ không có trong bài.
- Tôi không xác minh được: công thức logit adjustment cụ thể, việc dùng layer nào của backbone, và split có speaker-independent hay không. Bài không nêu; cần đọc code.
- Hình 1 trong text bị vỡ bố cục. Tỉ lệ 80/20 lấy từ nhãn trong hình.
