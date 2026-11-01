# Proposal paper (bản nháp 4, 01/11/2026)

**Hướng:** ghép biểu diễn hướng cảm xúc (ExHuBERT) với biểu diễn pretrain tiếng Việt cho SER tiếng Việt, đánh giá theo người nói.

**Tên tạm:** *Combining Emotion-Oriented and Vietnamese-Pretrained Speech Representations for Speaker-Independent Emotion Recognition*

**Giả thuyết:** emotion-oriented representations and Vietnamese-pretrained speech representations capture complementary information that can improve speaker-independent speech emotion recognition.

**Giới hạn của bằng chứng hiện có:** kết quả ghép model hiện tại (0,622) mới cho thấy hai model **sai ở những câu khác nhau**. Nó **chưa chứng minh** rằng fusion ở mức đặc trưng tốt hơn lấy trung bình xác suất. Các đóng góp ở mục 2 chỉ được tuyên bố khi ablation ở mục 4 chứng minh được.

## 1. Tín hiệu sơ bộ (chia theo người nói, cùng fold, 1 seed)

| Tín hiệu | Mức chắc chắn | Ghi chú |
|---|---|---|
| wav2vec2-base-vi hơn wav2vec2-base-en: +3,2 điểm, KTC [+0,008; +0,062], thắng 5/5 fold | Khá chắc | Pretrain đúng ngôn ngữ có ích |
| Lấy trung bình xác suất của ExHuBERT + wav2vec2-vi: UA 0,622, +2,7 so với ExHuBERT, KTC [+0,012; +0,043], thắng 5/5 fold | Có tiềm năng | 11,5% câu chỉ ExHuBERT đúng, 13,5% câu chỉ wav2vec2-vi đúng |
| Câu ≤ 1,5 giây có UA thấp nhất (ExHuBERT 0,543, so với 0,594 cho câu 2–3 giây) | Cần kiểm tra | Code hiện tại lấy trung bình cả frame đệm. Đây mới là giả thuyết; câu ngắn có thể vốn khó hơn |

**Phân tích sơ bộ, không đưa vào bảng kết quả chính.** Nếu chọn đúng model cho từng câu thì đạt 71%. Con số này giả định đã biết nhãn đúng khi chọn giữa hai hệ thống, nên không phải hiệu năng đạt được lúc suy luận. Đây là *oracle upper bound*.

## 2. Đóng góp dự kiến

1. **Representation complementarity:** an empirical investigation of complementary information between emotion-oriented and Vietnamese-pretrained speech representations for speaker-independent Vietnamese SER.
2. **Temporal aggregation and fusion analysis:** a systematic ablation of masked temporal pooling and feature-level fusion strategies, comparing simple concatenation with adaptive fusion mechanisms.
3. **Reproducible speaker-independent evaluation:** a controlled evaluation protocol on ViSEC, with speaker-grouped folds, component-wise ablations, and uncertainty analysis.

**Cách diễn đạt:**
- Dùng "investigate/evaluate", **không dùng "develop"**, vì đây là các kỹ thuật đã có.
- Nếu chỉ concatenation hơn trung bình xác suất, còn gated fusion và cross-attention không hơn, paper vẫn có giá trị. Khi đó viết đúng theo kết quả đó.

## 3. Protocol

### 3.1 Chỉ số

| Vai trò | Chỉ số |
|---|---|
| **Chính** | UA gộp trên toàn bộ dự đoán out-of-fold: hiệu năng trên ViSEC theo đúng phân phối câu của bộ dữ liệu |
| Phụ | UA trung bình 5 fold: mỗi fold trọng số ngang nhau, dù fold 0 chỉ có 1 người nói còn các fold khác có 34–40 người |
| Phân tích thêm | UA riêng speaker 0; UA trên 4 fold không chứa speaker 0, để kiểm tra mức cải thiện có còn khi bỏ người nói lớn nhất |
| So sánh 2 model | Chênh lệch UA gộp; KTC 95% bằng paired bootstrap theo người nói (mục 3.6); số fold thắng |
| Độ ổn định | Trung bình ± độ lệch chuẩn qua 3 seed (seed đo độ nhạy khi train, không thay được KTC theo người nói) |

- Hai chỉ số UA gộp và UA trung bình fold trả lời hai câu hỏi khác nhau, nên không thay thế cho nhau.
- **Mọi bảng đều báo cáo đủ 4 con số** ở dòng Chính, Phụ và Phân tích thêm, kể cả khi chúng cho kết luận khác nhau. Không chọn chỉ số theo kết quả đẹp.

### 3.2 Fold và speaker 0
- Fold chia bằng StratifiedGroupKFold, nhóm theo người nói, ghi cố định trong `code/results/folds_visec.csv`.
- Speaker 0 có 2.217 câu (42% dữ liệu) và đủ cả 4 lớp. Vì chia theo nhóm người nói, **speaker 0 luôn nằm một mình trong một fold**. Đổi seed không làm thay đổi điều này.
- Fold 0 có 2.217 câu, trong đó angry chiếm 39%. Các fold 1–4 có 763–772 câu, angry chiếm khoảng 20%.
- Mức chênh của ExHuBERT trên speaker 0 so với phần còn lại: UA riêng speaker 0 là 0,516; UA gộp bỏ speaker 0 là 0,615.

### 3.3 Chọn epoch
- UA validation hiện gần như không dự báo được UA test: tương quan −0,06 với ExHuBERT, −0,68 với wav2vec2-vi. Validation chỉ có 16–21 người nói.
- **Quy tắc đề xuất:** chọn **số epoch cố định riêng cho từng encoder**, vì mỗi encoder hội tụ với tốc độ khác nhau.
  - Số epoch lấy theo đường UA validation của một lần chạy thử. Không bao giờ chọn theo kết quả test.
  - Sau khi chốt, mọi fold, mọi seed và mọi biến thể pooling/fusion của cùng encoder đều dùng chung số epoch đó.
  - Thí nghiệm fusion đầu tiên **đóng băng encoder** (mục 4), nên không phải chọn một số epoch chung cho hai encoder. Phần fusion có số epoch riêng, chọn theo cùng quy tắc.
  - Nếu còn quota, báo cáo thêm độ nhạy theo số epoch (±1 epoch).
- **Hai chế độ validation được mô tả riêng:**
  - Chia theo người nói: 15% người nói của tập train.
  - Chia theo câu: 10% số câu, giữ tỷ lệ lớp.

### 3.4 Baseline nhãn theo người nói (dùng khi so với các bài chia theo câu)
- Tên gọi: **speaker-identity-based label-prior baseline**. Đây không phải model nhận dạng người nói.
- **Cách tính:** với mỗi fold, phân phối cảm xúc của từng người nói chỉ tính từ **nhãn của tập train**. Mỗi câu test được dự đoán bằng lớp nhiều nhất của người nói đó. Người nói chưa có trong train thì dùng lớp phổ biến nhất của tập train. Không dùng nhãn test.
- **Kết quả khi chia theo câu:** UA 0,453 ± 0,011; bỏ speaker 0 còn 0,529; recall angry / happy / neutral / sad = 0,81 / 0,28 / 0,36 / 0,36.
- **Kết quả khi chia theo người nói:** mọi người nói test đều chưa thấy, nên baseline luôn đoán một lớp, UA = 0,25. Khác biệt này chính là điều baseline muốn đo.

### 3.5 Các bài liên quan
- Bài gốc (ICASSP 2024) ghi rõ chia theo câu, 80/10/10. Wang et al. theo cách chia của bài gốc.
- ViP-VL ghi 5 fold, không nói rõ chia theo gì.
- EmoDim không công bố cách chia.
- Chỉ ghi đúng những gì từng bài công bố.
- **Ghép nhiều model pretrain cho SER đã có người làm** (tìm trên web ngày 01/11; mới đọc tóm tắt, **chưa đọc toàn văn**):
  - [Wang et al. 2022, arXiv 2211.08237](https://arxiv.org/abs/2211.08237): với mỗi ngôn ngữ, gộp đặc trưng từ nhiều model pretrain bằng cơ chế multi-gating.
  - [Ensembling multilingual PTMs, arXiv 2309.11014](https://arxiv.org/pdf/2309.11014): ghép 9 model pretrain của nhiều ngôn ngữ, tốt hơn mọi model đơn.
  - [PARROT, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/phukan25e_interspeech.html): fusion các model SSL, so với fusion đơn giản.
  - [HuMP-CAT, arXiv 2501.10408](https://arxiv.org/html/2501.10408v1): HuBERT + MFCC + prosody, gộp bằng cross-attention, cho SER khác ngôn ngữ.
  - [Phukan et al., Interspeech 2024](https://arxiv.org/abs/2402.01579): biểu diễn cận ngôn ngữ (TRILLsson) tốt cho SER ngoài tiếng Anh, vì bắt được cao độ và ngữ điệu.
- **Chưa thấy** bài nào ghép đúng một encoder **đã fine-tune cho cảm xúc** (ExHuBERT, emotion2vec) với một encoder **pretrain riêng cho một ngôn ngữ có thanh điệu**.
- **Hệ quả cho cách viết:** không được tuyên bố "ghép hai encoder" là mới. Điểm mới nằm ở:
  - cặp encoder hướng cảm xúc + encoder tiếng Việt;
  - tiếng Việt;
  - ablation có kiểm soát tách được tác dụng của phần đệm, cách gộp frame và fusion, đánh giá theo người nói.
- **Phải đọc toàn văn** Wang et al. 2022 và PARROT trước khi viết related work, vì đây là hai bài gần nhất.

### 3.6 Khoảng tin cậy: thuật toán bootstrap
1. Gộp dự đoán out-of-fold của cả hai model A và B trên cùng tập câu.
2. Lặp 1.000 lần:
   - lấy mẫu **có hoàn lại** 147 người nói;
   - với mỗi người nói được chọn, đưa **toàn bộ câu** của người đó vào mẫu (người được chọn k lần thì xuất hiện k lần);
   - tính UA(A), UA(B) và UA(A) − UA(B) **trên cùng mẫu** đó (paired bootstrap).
3. KTC 95% là phân vị 2,5% và 97,5% của 1.000 giá trị.

**Đại lượng ước lượng:** UA theo trọng số câu, tức đúng như chỉ số chính.
- Speaker 0 vẫn có ảnh hưởng lớn trong mỗi mẫu có chứa người này. Ảnh hưởng đó được báo cáo riêng qua UA bỏ speaker 0.
- Không dùng UA theo trọng số người nói, vì 35 người nói chỉ có 1 lớp nên UA từng người không xác định.
- Code: [20_compare_finetune.py](../code/scripts/20_compare_finetune.py).

## 4. Ablation

Mỗi cặp so sánh chỉ đổi **một** yếu tố. Mọi dòng dùng cùng fold, cùng seed, cùng quy tắc chọn epoch (mục 3.3).

| ID | Encoder | Gộp frame | Fusion | Trả lời câu hỏi |
|---|---|---|---|---|
| B0 | ExHuBERT | trung bình | — | mốc |
| B0' | wav2vec2-base-vi | trung bình | — | mốc |
| B1 | ExHuBERT | attention có mask | — | B1 so với B0: gộp có mask có giúp không? |
| B2 | wav2vec2-base-vi | attention có mask | — | B2 so với B0': hiệu quả có nhất quán giữa hai encoder? |
| B2' | B0 + B0' | trung bình | trung bình xác suất | mốc fusion hiện tại (0,622); chạy lại theo protocol mới |
| B3 | B1 + B2 | attention có mask | trung bình xác suất | B3 so với B2': gộp có mask có giúp khi ghép? |
| B4 | ExHuBERT + wav2vec2-vi | attention có mask | concatenation + MLP | B4 so với B3: fusion đặc trưng có hơn trung bình xác suất? |
| B5 | như B4 | như B4 | gated fusion | B5 so với B4: fusion thích nghi có hơn? |
| B6 | như B4 | như B4 | cross-attention | B6 so với B4: tương tác giữa hai biểu diễn có cần? |
| B7 | ExHuBERT + **một** encoder tiếng Việt lớn | attention có mask | fusion tốt nhất trong B4–B6 | encoder lớn hơn có tăng không? |

**Ghi chú:**
- **B2' và B3 không tốn GPU train thêm.** Chúng chỉ ghép dự đoán của các dòng đơn encoder. B2' chạy lại nếu B0 hoặc B0' được chạy lại theo quy tắc epoch mới.
- **Encoder lớn ở B7: chỉ chọn một.** PhoWhisper (encoder của model nhận dạng tiếng nói) và wav2vec2-large-vi (tự học có giám sát yếu) có mục tiêu pretrain khác nhau, nên không xem là tương đương. Chọn sau khi kiểm tra trên CPU: checkpoint, license, tần số lấy mẫu, cách lấy hidden state. Paper ghi rõ checkpoint và mục tiêu pretrain.
- **Xử lý phần đệm:** cách xử lý khác nhau theo encoder, theo kết quả bước 1 (mục 5.1).
  - **ExHuBERT** (layer norm): truyền `attention_mask` và chỉ gộp trên frame thật.
  - **wav2vec2-vi** (group norm): **không đệm**. Mỗi câu chạy forward riêng; một batch là các forward lặp lại rồi cộng dồn gradient.
  - Số frame hợp lệ tính bằng `_get_feat_extract_output_lengths`.
  - Mask không loại được khoảng lặng bên trong câu. Bản chính không thêm VAD.
- **Fusion, giai đoạn đầu (phương án A):** đóng băng encoder.
  - Lấy encoder đã fine-tune của B1 và B2 ở từng fold, giữ nguyên, rồi chỉ train module fusion và đầu phân loại.
  - Như vậy B3 và B4 dùng **cùng checkpoint encoder**, cùng cách xử lý phần đệm, cùng fold, và epoch chọn theo cùng quy tắc. Mức chênh B4 − B3 vì thế phản ánh tác dụng của fusion đặc trưng, không lẫn với tác dụng của việc train chung.
  - Giai đoạn này rẻ, vì encoder chỉ chạy forward.
  - Encoder đã train thì lưu checkpoint theo từng fold, khoảng 0,7 GB mỗi fold với ExHuBERT, trên Kaggle output.
- **Fusion, giai đoạn sau (phương án B):** fine-tune chung hai encoder, learning rate riêng cho từng encoder. Chỉ làm nếu phương án A có tín hiệu. Báo cáo tách riêng, ghi rõ mức chênh có thể đến từ việc train chung.
- **Căn frame:** hai encoder có cùng phần conv đầu vào (kernel 10,3,3,3,3,2,2; stride 5,2,2,2,2,2,2), nên số frame trùng nhau. Đã kiểm tra: câu 1,5 giây cho 74 frame ở cả hai encoder. Cross-attention không cần nội suy frame.

## 5. Thứ tự làm và điểm dừng

### 5.1 Kết quả bước 1 (CPU, 01/11)
- **Cấu hình:**
  - ExHuBERT dùng `feat_extract_norm=layer`, `do_stable_layer_norm=True`.
  - wav2vec2-base-vi dùng `feat_extract_norm=group`.
  - Phần conv đầu vào giống hệt nhau: bước 320 mẫu, khoảng 20 ms.
- **Model nhỏ, trọng số ngẫu nhiên:**
  - Số frame theo công thức khớp với số frame thực tế (74).
  - ExHuBERT có mask thì frame thật không đổi chút nào (sai lệch 0,000).
  - wav2vec2-vi có mask vẫn lệch 0,38, vì group norm tính thống kê trên cả phần đệm.
- **Trọng số pretrain thật, 3 câu ViSEC dài 1,3–1,5 giây đệm lên 3 giây.** Cosine giữa vector gộp và vector của câu không đệm:

| Encoder | Code hiện tại (đệm, trung bình mọi frame) | Đệm, trung bình frame thật | Đệm + mask, trung bình frame thật |
|---|---|---|---|
| ExHuBERT | 0,49 / 0,87 / 0,97 | 0,54 / 0,88 / 0,99 | **1,000** |
| wav2vec2-base-vi | **0,08 / 0,18 / 0,31** | 0,58 / 0,79 / 0,82 | 0,89 / 0,96 / 0,96 |

- **Ý nghĩa:**
  - Với câu ngắn, phần đệm làm biểu diễn **đổi rất nhiều**, nhất là với wav2vec2-vi. Điều này làm giả thuyết của B1/B2 mạnh hơn.
  - Số đo dùng trọng số **pretrain**, chưa fine-tune. Model fine-tune đã train cùng kiểu đệm nên có thể đã thích nghi một phần. Chỉ B1/B2 mới cho biết UA thay đổi bao nhiêu.
  - Mọi model trong các so sánh cũ đều đệm giống nhau, nên các so sánh đó vẫn công bằng. Riêng mức tuyệt đối, nhất là của wav2vec2-vi, có thể bị kéo xuống.
- **Script kiểm tra:** phần model nhỏ đã thành [test_pooling.py](../code/scripts/test_pooling.py). Phần đo bằng trọng số thật chạy một lần, không đưa vào repo.
- **Thêm biến thể `masked_mean`:** chỉ sửa phần đệm, vẫn lấy trung bình frame. So `masked_mean` với `mean` cho tác dụng của việc sửa phần đệm; so `attn` với `masked_mean` cho tác dụng của attention pooling. Nếu đủ quota thì chạy cả hai cho mỗi encoder.

| Bước | Việc | Tài nguyên | Đi tiếp khi |
|---|---|---|---|
| 1 | Kiểm tra trên CPU: mask, số frame, căn frame, kích thước đầu ra, ảnh hưởng của phần đệm | CPU | ✅ xong (mục 5.1) |
| 1b | Viết code B1/B2 (mask cho ExHuBERT, không đệm cho wav2vec2-vi, attention pooling); test trên CPU rằng đổi độ dài phần đệm không làm đổi đầu ra; tìm tài liệu liên quan (mục 3.5) | CPU | ✅ xong: `POOL=mean\|masked_mean\|attn` trong script 17/19, [pooled_models.py](../code/scripts/pooled_models.py), [test_pooling.py](../code/scripts/test_pooling.py) 17/17 test đạt |
| 2 | Chạy thử 1 lần để chốt số epoch cho từng encoder (mục 3.3) | ~2 giờ GPU | Có số epoch |
| 3 | Ablation pooling: B0, B0', B1, B2 (lưu checkpoint từng fold), rồi B2', B3 (ghép, không tốn GPU) | ~20 giờ | Luôn đi tiếp, vì kết quả nào cũng dùng được |
| 4 | Fusion B4, đóng băng encoder (phương án A) | ~2 giờ | B4 hơn B3 |
| 5 | B5, B6, đóng băng encoder | ~4 giờ | Bước 4 có tín hiệu. Nếu B1 không hơn B0 thì vẫn làm bước 4–5, vì gộp có mask có thể chỉ có ích khi ghép; kết luận ghi theo từng thí nghiệm |
| 6 | Cấu hình tốt nhất: thêm 2 seed; phương án B (fine-tune chung) nếu còn quota | ~10–15 giờ | — |
| 7 | B7 (encoder lớn) | ~8 giờ | Sau khi chốt fusion |

**Ước tính:**
- Khoảng 45–50 giờ GPU nếu đi hết, cộng dự phòng 20–30% cho lỗi, chạy lại và lưu checkpoint.
- Fusion rẻ hơn bản trước vì encoder được đóng băng.
- Nếu bước 4 không có tín hiệu thì dừng ở khoảng 25 giờ. Khi đó paper chuyển trọng tâm sang ablation pooling và kết quả âm của fusion.

## 6. Lịch

| Thời gian | Việc |
|---|---|
| đến 15/11 | Nộp đồ án; bước 1 trên CPU |
| 16–22/11 | Bước 2–4 (quota tuần mới) |
| 23–29/11 | Bước 5–6 tuỳ kết quả; viết bản nháp |
| 30/11–6/12 | Bước 7 nếu còn quota; chọn hội nghị theo phạm vi chủ đề và hạn nộp |
