# SECap: mô tả cảm xúc giọng nói bằng LLM (AAAI 2024, A*)

- **Paper:** *SECap: Speech Emotion Captioning with Large Language Model*. Yaoxun Xu et al. (Tsinghua SIGS, Tencent AI Lab, CUHK). arXiv: https://arxiv.org/abs/2312.10381. Code: https://github.com/thuhcsi/SECap
- **Một câu tóm tắt:** Thay vì gán một nhãn cảm xúc rời rạc, SECap sinh một **câu mô tả cảm xúc bằng tiếng Trung**. Pipeline gồm HuBERT (frozen), Q-Former được huấn luyện bằng hai loss: mutual information để tách nội dung lời nói và contrastive để kéo đặc trưng gần caption, rồi đến LLaMA (frozen).

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Speech Emotion Captioning (SEC) là bài toán mới tác giả đề xuất: nhận vào một câu nói và sinh ra một câu tự nhiên mô tả cảm xúc, bao gồm loại cảm xúc, cường độ, âm lượng và tốc độ nói (tr. 1, 5).

**Research gap.** SER truyền thống chỉ gán một nhãn duy nhất, nên mất sắc thái (cường độ, cảm xúc dao động, cảm xúc pha trộn) và còn bị ảnh hưởng bởi tính chủ quan khi người gán nhãn đánh giá. Trước bài này hầu như chưa có công trình nào mô tả cảm xúc giọng nói bằng ngôn ngữ tự nhiên (tr. 1).

**Giải pháp.** Bài dùng kiến trúc encoder–Bridge-Net–decoder lấy cảm hứng từ Automated Audio Captioning và BLIP-2. HuBERT-large trích đặc trưng, Q-Former nén và lọc thông tin liên quan đến cảm xúc, LLaMA (bản Chinese) sinh caption. Mô hình được huấn luyện qua 2 stage (tr. 3–5).

## 2. Deep dive

### 2.1 Research gap
- Nhãn một từ "thiếu sắc thái", không diễn tả được cường độ và sự dao động. Một câu nói có thể chứa đồng thời nhiều cảm xúc, ví dụ vừa vui vừa hồi hộp. Ngoài ra, cảm nhận cảm xúc mang tính chủ quan nên nhãn giữa các người nghe có thể khác nhau (tr. 1).
- Dữ liệu speech có kèm emotion caption rất ít, nên không thể train audio encoder từ đầu. Dùng trực tiếp đặc trưng HuBERT ở mức frame thì tốn tính toán (tr. 1).
- Đặc trưng HuBERT trộn cả thông tin âm học lẫn nội dung lời nói. Tác giả lập luận rằng nội dung có thể lấy được từ bản transcript, nên Bridge-Net cần giữ phần âm học liên quan đến cảm xúc và loại bỏ phần nội dung (tr. 2–3).
- Không có dataset SEC công khai nào, cũng không có metric nào dành riêng cho SEC (tr. 5).

### 2.2 Giải pháp
1. **Audio encoder:** HuBERT-large pretrain trên WenetSpeech L (10k giờ tiếng Quan Thoại), giữ frozen suốt quá trình (tr. 4–5).
2. **Q-Former (Bridge-Net):** dùng `nq` Q-queries học được. Các query đi qua self-attention, sau đó cross-attention vào đặc trưng HuBERT. Đầu ra là Q-Embedding có độ dài cố định, không phụ thuộc độ dài audio (Eq. 1–2, tr. 3). Q-Former được khởi tạo từ BERT-base (tr. 4).
3. **Stage 1 (HuBERT frozen):** caption và transcript cũng được đưa qua Q-Former (bỏ phần cross-attention) để tạo C-Embedding và T-Embedding (tr. 3).
   - **STMIL:** tối thiểu hóa cận trên của mutual information giữa Q-Emb và T-Emb, ước lượng theo vCLUB (Eq. 4). Mục đích là tách đặc trưng audio khỏi nội dung lời nói (tr. 3–4).
   - **SCCL:** contrastive dùng cosine similarity giữa Q-Emb và C-Emb (Eq. 5). Mỗi batch lấy K cặp từ mỗi nhóm trong N nhóm nhãn cảm xúc. Các mẫu cùng nhóm được kéo lại gần nhau, còn các mẫu khác nhóm bị đẩy xa bằng ReLU(S − m), với m là margin (tr. 4).
   - Loss stage 1 là tổng có trọng số của STMIL và SCCL (Eq. 6).
4. **Stage 2:** fine-tune Q-Former và projection layer, giữ LLaMA và HuBERT frozen. Input có dạng `BOS + L-Embedding + prompt`. Prompt được chọn ngẫu nhiên từ 30 câu tương đương nghĩa, đại ý "mô tả cảm xúc người nói bằng một câu tiếng Trung". Mô hình học bằng teacher forcing với cross-entropy (Eq. 7, tr. 5).
5. **Quy mô:** stage 1 có 100M tham số train trên tổng 517M. Stage 2 có 103M tham số train trên tổng 7.4B (Bảng 1, tr. 5).

## 3. Kết quả

- **Dữ liệu:** EMOSpeech là dataset **nội bộ, tiếng Trung**, sampling rate 24 kHz. Gồm 7 speaker (5 nữ, 2 nam), 41.6 giờ, 30,526 câu. Mỗi câu có 3–5 caption, nhãn cảm xúc và transcript (tr. 5). Chia **ngẫu nhiên theo câu**: 600 test, 600 validation, 29,326 train (tr. 5). Chỉ có test set được công bố trên GitHub (chú thích 2, tr. 5). Caption và prompt đều bằng tiếng Trung.
- **Metric:**
  - Metric của AAC: BLEU1/4, METEOR, ROUGE-L, CIDEr, SPICE.
  - SIM1: sentence similarity bằng model text2vec MacBERT train trên Chinese STS-B. SIM2: model Sentence-BERT fine-tune trên Tencent Cloud (tr. 5).
  - MOS 1–5 với tiêu chí 3 bước: câu có mô tả cảm xúc không, cảm xúc có đúng không, cường độ có đúng không. 50 câu, 15 người chấm (tr. 5–6).
- **Baseline:** HTSAT-BART (mô hình AAC mạnh). Thêm các biến thể đầu vào: transcript thô, T-Emb, kết hợp với Q-Emb. Trong MOS còn so với nhãn người gán và nhãn của một model SER tiếng Trung trên HuggingFace (tr. 6). Protocol **không speaker-independent**, vì split ngẫu nhiên theo câu với chỉ 7 speaker (tr. 5).

**Bảng số chính**

| Cấu hình | SIM1 | SIM2 | BLEU4 | CIDEr | Nguồn |
|---|---|---|---|---|---|
| HTSAT-BART (#1) | 59.62 | 53.19 | 3.05 | 2.21 | Bảng 2, tr. 6 |
| SECap chỉ Raw Trans (#2) | 56.49 | 22.38 | 0.00 | 0.00 | Bảng 2, tr. 6 |
| SECap chỉ T-Emb (#3) | 65.90 | 62.24 | 4.28 | 18.37 | Bảng 2, tr. 6 |
| SECap T-Emb + Q-Emb (#5) | 69.66 | 70.02 | 7.25 | 33.82 | Bảng 2, tr. 6 |
| **SECap chỉ Q-Emb (#6)** | **71.95** | **70.51** | **8.12** | **34.81** | Bảng 2, tr. 6 |
| HuBERT + Linear + LLaMA | 68.62±0.32 | – | – | – | Bảng 3, tr. 7 |
| Không có stage 1 | 67.29±0.22 | – | – | – | Bảng 4, tr. 7 |
| Chỉ STMIL / chỉ SCCL | 68.75 / 69.40 | – | – | – | Bảng 4, tr. 7 |
| STMIL + SCCL, Q-Former frozen ở stage 2 | 57.92±0.19 | – | – | – | Bảng 4, tr. 7 |
| MOS: SECap / nhãn người / caption người | 3.77 / 3.39 / 3.85 | | | | tr. 2 |

**Cái gì work, cái gì không, vì sao**

*Tác giả nêu:*
- Thay BART bằng LLaMA tăng SIM1 8.92%. Thay HTSAT bằng HuBERT tăng 7.26%. Thay Linear bằng Q-Former tăng thêm 4.85% (Bảng 3, tr. 7).
- STMIL và SCCL đều có ích khi dùng riêng lẻ, và kết hợp cả hai cho kết quả tốt nhất (+6.92% so với không có stage 1). Nếu đóng băng Q-Former ở stage 2, SIM1 giảm 19.50%, vì LLaMA không được tham gia định hướng Q-Former (tr. 7).
- Thêm transcript vào **làm giảm** metric khách quan (#4, #5 so với #6). Tác giả giải thích rằng audio và text có thể chứa thông tin mâu thuẫn, khiến LLaMA khó cân bằng (tr. 6). Ngược lại, trong MOS thì Q-Emb + T-Emb lại tốt hơn chỉ Q-Emb, vì người chấm ưu tiên caption khớp với nội dung lời nói (tr. 6–7).

*Nhận xét của người đọc:*
- Mâu thuẫn giữa metric khách quan và MOS cho thấy caption của người gán (ground truth) chủ yếu mô tả âm học. Trong khi đó, người nghe lại bị nội dung lời nói chi phối. Như vậy STMIL tối ưu cho "cảm xúc âm học" chứ chưa chắc khớp với cảm nhận của con người.
- Mọi cải thiện đều được đo trên cùng 7 speaker xuất hiện ở cả train và test, nên khả năng tổng quát hóa sang speaker mới chưa được chứng minh.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Mở ra một hướng bài toán mới (SEC) với đầu ra giàu thông tin hơn nhãn rời rạc.
- Ablation khá đầy đủ cho từng thành phần và từng loss, có báo cáo ± (Bảng 3–4).
- Thiết kế hiệu quả về tham số: chỉ khoảng 100M tham số được train, HuBERT và LLaMA đều frozen (Bảng 1).
- Code, model và test set được công bố.

**Nhược điểm**
- Không có dataset SEC công khai, phải dùng dữ liệu nội bộ (tác giả tự nêu, tr. 5). Hệ quả là không tái lập được phần train.
- Metric cho SEC còn chưa có chuẩn. Metric khách quan và đánh giá chủ quan cho kết quả lệch nhau (tác giả tự nêu, tr. 5–7).
- Chỉ có 7 speaker, split theo câu, không speaker-independent (nhận xét của người đọc).
- Chỉ thử trên tiếng Trung và một dataset, không đánh giá cross-corpus (nhận xét của người đọc).
- Không báo cáo độ chính xác phân loại (UA/WA) của caption sau khi quy về nhãn, nên không so sánh trực tiếp được với SER (nhận xét của người đọc).
- Giá trị N, K, w1–w3, m và nq không có trong bài, chỉ được nói là "xem GitHub" (nhận xét của người đọc).
- Mẫu MOS nhỏ (50 câu) và không báo cáo khoảng tin cậy (nhận xét của người đọc).

## 5. Take-away
- Q-Former kiểu BLIP-2 là một cách gọn để nén đặc trưng SSL ở mức frame thành vài query có độ dài cố định trước khi đưa vào LLM.
- Có thể dùng vCLUB (cận trên của mutual information) như một loss để **loại bỏ thông tin nội dung lời nói** khỏi embedding cảm xúc.
- Contrastive có lấy mẫu theo nhóm nhãn (K mẫu mỗi nhóm) giúp tránh false negative khi các mẫu có cảm xúc giống nhau.
- Thứ tự đóng góp theo Bảng 3: encoder SSL tốt và decoder mạnh đóng góp nhiều nhất, Bridge-Net có huấn luyện riêng đóng góp thêm một phần.
- Fine-tune bridge cùng LLM ở stage 2 là bắt buộc. Nếu đóng băng thì hiệu năng giảm mạnh.

## 6. Future work
- Bài **không có mục future work riêng**. Phần Conclusion chỉ khẳng định SEC là "góc nhìn mới" (tr. 7). Ý ngầm từ tr. 5: cần dataset SEC công khai và metric đánh giá chuyên biệt.
- Các vấn đề mở người đọc thấy:
  1. Đánh giá SEC theo protocol speaker-independent và cross-lingual.
  2. Xây dựng metric tự động tương quan tốt với MOS, ví dụ dùng LLM làm judge.
  3. Khi nào nên kết hợp nội dung lời nói và khi nào nên loại bỏ, khi cảm xúc âm học và cảm xúc trong ngữ nghĩa xung đột.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC?**
- Không khả thi để tái lập toàn bộ.
  - Stage 2 cần LLaMA 7B (tổng 7.4B tham số, Bảng 1). CPU laptop không chạy nổi, Colab free cũng rất khó, trừ khi dùng 4-bit nhưng đó là suy đoán, bài không đề cập.
  - ViSEC không có caption. HuBERT được pretrain trên tiếng Quan Thoại, LLaMA là bản tiếng Trung.
- Phần tái dùng được là **ý tưởng stage 1 ở quy mô nhỏ**:
  - Thay HuBERT bằng emotion2vec+base (frozen, đã có embedding).
  - Xây một Q-Former nhỏ hoặc attention pooling với vài query trên các frame/layer, rồi đặt đầu phân loại 4 lớp thay cho LLaMA.
  - SCCL có thể chuyển thành supervised contrastive theo nhãn ViSEC, lấy K mẫu mỗi lớp trong mỗi batch.
  - Mô hình cỡ vài triệu tham số, train được trên CPU hoặc Colab.

**(b) Ý tưởng cải tiến cho SER tiếng Việt**
1. **Loại bỏ thông tin không mong muốn bằng vCLUB.** Thay "transcript" bằng **speaker embedding** (ví dụ ECAPA). Minimize mutual information giữa embedding cảm xúc và speaker, để giảm việc mô hình học thuộc speaker chiếm 42% dữ liệu. Phương pháp này cần được đánh giá bằng UA trong 5-fold speaker-independent.
2. **Learnable query pooling** thay cho trung bình 8 layer. Đây là bước tổng quát hóa tự nhiên từ kết quả UA ≈ 53% hiện có.
3. **Thử nghiệm phụ:** phân tích xem nội dung lời nói tiếng Việt (qua ASR) giúp hay gây hại cho SER, tương tự kết quả #4/#5 so với #6 của bài.

## 8. Ghi chú độ tin cậy
- Bảng 4 bị lỗi trích xuất: dấu ✓/✗ hiện thành "!"/"%". Tôi suy ra rằng "!" nghĩa là có dùng, và cách hiểu này khớp với các % tác giả nêu ở tr. 7.
- Dòng "HTSAT-BART" trong Bảng 4 ghi 63.95, trùng với dòng HuBERT+Linear+BART ở Bảng 3, trong khi Bảng 2 và 3 ghi HTSAT-BART = 59.62. Có thể là lỗi trong bài gốc.
- Các giá trị MOS của từng cấu hình nằm trong Hình 4, không trích xuất được. Chỉ có 3.77 / 3.39 / 3.85 trong văn bản (tr. 2). Bài không nói rõ con số 3.77 thuộc cấu hình nào.
- Bảng 2 ghi BLEU1 của #2 là "0.014". Tôi giữ nguyên, nhưng giá trị này có vẻ lạ.
- Số nhóm cảm xúc N và các hyperparameter không có trong văn bản.
