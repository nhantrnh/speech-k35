# Charting 15 Years of Progress in DL for SER (IEEE TAC 2026, Q1)

- **Paper:** *Charting 15 Years of Progress in Deep Learning for Speech Emotion Recognition: A Replication Study*, Andreas Triantafyllopoulos et al. (với Anton Batliner, Björn W. Schuller; TU Munich). arXiv: https://arxiv.org/abs/2508.02448. Code: https://github.com/CHI-TUM/ser-progress-replication
- **Một câu tóm tắt:** Tác giả huấn luyện lại 43 mô hình audio và 7 mô hình text trong cùng một pipeline, trên FAU-AIBO và MSP-Podcast. Kết quả là mô hình mới hơn hay lớn hơn không tốt hơn một cách nhất quán; tiến bộ đã chững lại từ thời transformer SSL, và hyperparameter tuning có thể tạo ra chênh lệch lớn ngang với việc đổi kiến trúc.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Cộng đồng SER mặc định rằng mô hình DL sâu hơn và nhiều tham số hơn thì "tốt hơn". Bài báo đặt câu hỏi: sau 15 năm, tính từ INTERSPEECH 2009 Emotion Challenge, thực sự đã tiến bộ được bao nhiêu, và nên đi tiếp theo hướng nào?

**Research gap.** Các bài thường chép số baseline từ paper khác thay vì chạy lại. Dataset dùng để so sánh liên tục thay đổi (FAU-AIBO bị bỏ dần, IEMOCAP không có protocol chuẩn, MSP-Podcast ra nhiều phiên bản). Các benchmark như SUPERB và HEAR chỉ có một dataset SER nhỏ, gồm giọng đóng vai (acted).

**Giải pháp.** Tác giả thực hiện một nghiên cứu replication quy mô lớn. Mọi mô hình dùng chung toolkit `autrainer`, có cùng ngân sách cập nhật và cùng hyperparameter, rồi top-5 được tune thêm. Ngoài hiệu năng IID, bài còn đánh giá OOD, robustness với nhiễu, probing, CKA, công bằng theo từng speaker (Gini) và mức bổ trợ giữa audio và text.

## 2. Deep dive

### 2.1 Research gap
- HEAR và SUPERB chỉ xét SER "một cách gián tiếp": mỗi bộ chỉ có một dataset nhỏ, acted (CREMA-D, IEMOCAP), và chỉ benchmark các mô hình DL gần đây. Chúng cũng không phân tích vì sao mô hình này tốt hơn mô hình kia (tr. 1).
- Các challenge như ComParE hay Odyssey chỉ phản ánh "Zeitgeist" ở từng thời điểm và không chạy lại phương pháp cũ (tr. 1).
- SER thiếu một benchmark naturalistic được chấp nhận rộng rãi. IEMOCAP không có scheme đánh giá chuẩn (có bài dùng LOSO, có bài dùng leave-one-session-out). EmoDB thì acted và nội dung ngôn ngữ hạn chế (tr. 1–2).
- Các bài thường "lấy số baseline từ literature mà không reproduce", nên khó lượng hóa tiến bộ (tr. 2).

### 2.2 Giải pháp (quy trình)
1. **Dữ liệu và task:** gồm FAU-AIBO 2 lớp, FAU-AIBO 5 lớp và MSP-Podcast-v1.11 4 lớp (tr. 3, 14).
2. **43 mô hình audio, chia theo thời kỳ (tr. 2–3; Phụ lục B, tr. 15):**
   - Các bộ đặc trưng openSMILE IS09–IS16 và eGeMAPS. Dạng static đi qua MLP 3 lớp (`-s-mlp`), dạng dynamic đi qua LSTM 2 lớp (`-d-lstm`).
   - CNN vision huấn luyện trên ImageNet, áp lên mel-spectrogram: AlexNet, VGG, ResNet50, EfficientNet, ConvNeXt, Swin.
   - CRNN end-to-end.
   - Mô hình supervised audio: CNN14, AST, ETDNN, Whisper t/b/s.
   - Mô hình SSL: w2v2 và hubert các size, cùng w2v2-L-12-avd.
3. **Pha exploration:** Adam, lr 1e-4, 30 epoch, batch 4 do giới hạn GPU (tr. 3). Lúc train, audio được crop/pad ngẫu nhiên về 3 s; lúc inference dùng nguyên utterance. Loss là weighted cross-entropy. Toàn bộ mô hình được fine-tune, riêng w2v2/hubert thì đóng băng (freeze) feature extractor CNN. Epoch tốt nhất được chọn theo tập validation (tr. 3–4).
4. **Pha tuning cho top-5:** grid search optimizer {Adam, SGD} × lr {.01, .001, .0001}. FAU-AIBO tune thêm batch size {4, 8, 16} và train 50 epoch; MSP-Podcast chỉ train 5 epoch (tr. 3).
5. **Mô hình text:**
   - BERT, RoBERTa, DistilBERT, Electra: fine-tune toàn phần.
   - Llama-2, Llama-3, Mistral: LoRA trên các ma trận Q/K/V/O, kết hợp lượng tử hóa 4-bit.
   - Transcript: FAU-AIBO dùng bản chép tay; MSP-Podcast dùng Whisper-large-v2 (tr. 4).
6. **Các phân tích:**
   - Tương quan Spearman giữa UAR và năm, MACs, số tham số (có CI bootstrap).
   - OOD trên EmoDB và IEMOCAP.
   - CKA để xem động học transfer learning.
   - Linear probe 10 đặc trưng eGeMAPS bằng LOSO trên EmoDB.
   - Nhiễu TAU Urban ở SNR 0 dB.
   - Gini của UAR tính theo từng speaker (tr. 4–5).

## 3. Kết quả

- **Dữ liệu:**
  - FAU-AIBO: trẻ em nói tiếng Đức, kịch bản Wizard-of-Oz, 18 216 chunk. Hai trường được dùng làm split train (Ohm) và test (Mont); validation là speaker Ohm_31 và Ohm_32 (tr. 3).
  - MSP-Podcast-v1.11: tiếng Anh, podcast, gồm 44 586 / 11 947 / 20 845 mẫu train/dev/test. Các partition độc lập speaker. Dùng 4 lớp angry/happy/neutral/sad (tr. 3, 14).
  - OOD: EmoDB và IEMOCAP, trong đó lớp excited của IEMOCAP được gộp vào happy (tr. 4).
- **Metric:** UAR, tức recall trung bình không trọng số giữa các lớp, có CI 95% bằng bootstrap. Công bằng đo bằng Gini của UAR theo từng speaker (tr. 4–5).
- **Baseline so sánh:** baseline gốc của Challenge 2009 (.677/.382), đội thắng challenge (.703/.417), fusion các bài nộp (.712/.440) và Zhao et al. (.454 cho 5 lớp) (Bảng III, tr. 6). Protocol là split chính thức, độc lập speaker.

**Bảng số chính (UAR)**

| Mô hình / thiết lập | FAU-AIBO2 | FAU-AIBO5 | MSP-Podcast | Nguồn |
|---|---|---|---|---|
| eGeMAPS-d-lstm (exploration) | .667 | .397 | .491 | Bảng I, tr. 5 |
| CNN14 (exploration) | .692 | .394 | .524 | Bảng I, tr. 5 |
| hubert-L (exploration) | .667 | .418 | .570 | Bảng I, tr. 5 |
| w2v2-L-12-avd (exploration) | .684 | .411 | .609 | Bảng I, tr. 5 |
| w2v2-b / hubert-b / w2v2-L (exploration) | .500 | .200 | .250 (bằng mức ngẫu nhiên) | Bảng I, tr. 5 |
| 2009 Winners / Fusion | .703 / .712 | .417 / .440 | – | Bảng III, tr. 6 |
| Tốt nhất sau tuning | .717 (w2v2-L-12-avd) | .454 (Whisper-t) | .650 (w2v2-L-12-avd) | Bảng III–IV, tr. 6 |
| hubert-L sau tuning | – | – | .624 | Bảng IV, tr. 6 |
| Text tốt nhất | .667 (DistilBERT) | .401 (Llama-3) | .564 (Llama-2) | Bảng VIII, tr. 10 |
| OOD của w2v2-L-12-avd (EmoDB / IEMOCAP) | – | – | .806 / .617 | Bảng V, tr. 9 |
| Nhiễu 0 dB của w2v2-L-12-avd | – | – | .609 → .546 | Bảng XV, tr. 18 |

**Cái gì work, cái gì không, vì sao**

*Tác giả kết luận:*
- **Đã chững lại:**
  - Tương quan Spearman giữa UAR và năm, MACs, số tham số đều rất thấp, cao nhất chỉ .230 (MACs, FAU-AIBO5). CI cắt qua 0 (Bảng II, tr. 6).
  - Trên FAU-AIBO, sau 15 năm phần lớn mô hình vẫn quanh mức baseline hoặc đội thắng 2009. Kết quả tune tốt nhất cũng chỉ ngang fusion (tr. 7).
  - Robustness với nhiễu không tăng theo năm hay theo kích thước mô hình (ρ ≤ .10) (tr. 8).
- **Hyperparameter là yếu tố lớn nhất:**
  - Phương sai theo hyperparameter rất cao (Hình 2, tr. 7).
  - Cùng recipe chung, nhiều mô hình transformer và CNN rơi về mức ngẫu nhiên, gồm w2v2-b, hubert-b, w2v2-L, VGG19, Swin-b và Whisper-b (Bảng I).
  - CKA cho thấy các mô hình này lệch quá xa trạng thái pretrained, có lẽ vì lr quá cao (tr. 8).
  - Tác giả viết: "hyperparameter tuning, rather than architectural innovation, may be responsible for reported empirical gains" (tr. 12).
- **Mô hình đáng làm baseline:** SSL transformer đã được tune hoặc adapt cho cảm xúc (w2v2-L-12-avd/emo, hubert-L) là mạnh nhất. Ngoài ra nên có CNN14 hoặc EfficientNet làm baseline không phải transformer, và eGeMAPS/IS10 + LSTM làm baseline cổ điển, vì chúng vẫn cạnh tranh được (Bảng I, III).
- **Thứ hạng IID dự đoán được OOD:** ρ = .909 với EmoDB và .843 với IEMOCAP (tr. 8). Nhưng thứ hạng mô hình giữa các task chỉ nhất quán ở mức vừa (ρ .359–.714; Hình 1, tr. 6), tức là không có "one winner".
- **Probing:** mô hình tốt hơn encode pitch trung bình tốt hơn. Tuy nhiên, mọi transformer đều encode độ biến thiên pitch (σ(P) ≤ .237) và jitter kém (Bảng VI, tr. 10).
- **Text:**
  - LLM đạt .564 trên MSP-Podcast, gần bằng hubert-L (tr. 9).
  - Llama-2 và EfficientNet bổ trợ nhau nhiều hơn so với w2v2 với bất kỳ mô hình nào. Lý do: w2v2 đã ngầm mã hóa thông tin ngôn ngữ (tr. 10).
- **Công bằng:**
  - Trên MSP-Podcast, Gini trung bình là .329. Mô hình UAR cao hơn cũng công bằng hơn (ρ = −.344).
  - Trên FAU-AIBO thì ngược lại: mô hình lớn hơn kém công bằng hơn (tr. 9; Bảng VII).

*Nhận xét của người đọc:*
- Con số .609/.650 của w2v2-L-12-avd được lợi vì mô hình này đã fine-tune trên chính MSP-Podcast (v1.7, cho task dimensional). Tác giả có thừa nhận điều này (tr. 5). Vì vậy không nên đọc con số đó là "tiến bộ kiến trúc".
- Kết quả tuning được chọn trên **tập test**, và tác giả gọi đó là "erroneous practice of overfitting" (tr. 7). Do đó các số tune là cận trên lạc quan.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Quy mô lớn (43 + 7 mô hình), cùng pipeline, có công khai code và checkpoint w2v2-L-12-emo (tr. 7).
- Báo cáo CI bootstrap và xét nhiều chiều: OOD, nhiễu, công bằng, probing.
- Chỉ ra cụ thể rằng kết luận về "tiến bộ" phụ thuộc vào tập mô hình được chọn để so sánh (tr. 10).
- Dùng dữ liệu naturalistic thay vì acted.

**Nhược điểm**
- Chỉ dùng 2 dataset (tác giả tự nêu, tr. 11).
- Không có large audio-language model (tác giả tự nêu, tr. 11).
- Tuning còn mỏng: hyperparameter chung có thể ưu ái một số mô hình, và MSP-Podcast chỉ tune 5 epoch (tác giả tự nêu, tr. 3, 11–12).
- Kết luận "inconclusive" (tác giả tự nêu, tr. 12).
- Chọn cấu hình theo test set (tác giả tự nêu, tr. 7).
- Batch size 4 và chỉ có 1 seed. Không báo phương sai giữa các seed, nên các mô hình "về mức ngẫu nhiên" có thể là do lỗi tối ưu chứ không phải do kiến trúc (nhận xét của người đọc).
- Chỉ fine-tune toàn phần, không thử linear probe hay weighted-layer trên representation đóng băng. Đây là protocol phổ biến (SUPERB) và rẻ hơn nhiều (nhận xét của người đọc).
- Không có emotion2vec hay WavLM, và không có tiếng nói ngoài Anh/Đức (nhận xét của người đọc).

## 5. Take-away
- Đừng coi "mô hình mới hoặc lớn hơn" là lý do đủ. Phải chạy lại baseline trong cùng pipeline, đừng chép số từ paper khác.
- Tune hyperparameter cho **cả** baseline lẫn phương pháp mới (ít nhất vài lr và optimizer), rồi báo cáo khoảng kết quả và CI. Chênh lệch giữa các hyperparameter có thể lớn hơn chênh lệch giữa các kiến trúc.
- Bộ baseline tối thiểu nên có: SSL transformer (đã adapt cho cảm xúc nếu có), một CNN audio (CNN14), và eGeMAPS + mô hình nhỏ.
- Nên báo công bằng theo speaker (Gini), robustness và OOD, không chỉ UAR tổng.
- Độ biến thiên pitch là điểm yếu mà SSL transformer chưa nắm tốt, nên có thể là chỗ cần bổ sung đặc trưng.

## 6. Future work
**Tác giả đề xuất:**
- Hợp tác liên viện để có đủ compute, theo mô hình "shared authorship for shared compute" (tr. 12).
- Đầu tư vào interpretability và phân tích lỗi, công bằng, robustness, ví dụ vì sao mô hình kém với biến thiên pitch (tr. 12).
- Kiểm chứng scaling hypothesis *trong cùng một họ kiến trúc* (tr. 11).
- Xem MSP-Podcast (nay đã ổn định) cùng `autrainer` như benchmark chung (tr. 11).
- Hướng "beyond deep learning", tức dùng reasoning model kết hợp world knowledge (tr. 12).

**Vấn đề mở (người đọc):**
- (1) Không có kết luận nào cho ngôn ngữ thanh điệu, nơi pitch mang nghĩa từ vựng. Ở đó điểm yếu σ(P) có thể nghiêm trọng hơn.
- (2) Chưa có benchmark so sánh probe trên representation đóng băng với fine-tune cho dataset nhỏ.
- (3) Công bằng khi dữ liệu train bị lệch về một speaker chi phối.

## 7. Liên hệ với đồ án của nhóm

**(a) Có chạy lại được trên ViSEC không?**
- Pipeline đầy đủ (fine-tune 43 mô hình, LoRA LLM 7B) thì **không khả thi** trên CPU laptop. Colab free cũng chỉ chạy được một vài mô hình.
- Cái tái dùng được là **khung đánh giá** của bài, áp lên setup hiện tại của nhóm:
  - Chạy thêm các baseline rẻ trong **cùng** 5-fold speaker-independent CV:
    - eGeMAPS (openSMILE, chạy được trên CPU) + LR hoặc MLP.
    - Embedding đóng băng của CNN14, w2v2-L-robust, hubert-L, và checkpoint `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` hoặc w2v2-L-12-emo đã công bố (tr. 7, 17). Trích embedding một lần trên Colab rồi train LR trên CPU.
  - Grid nhỏ cho LR: C, class_weight, và chọn layer hoặc trung bình layer.
  - Báo cáo CI bootstrap.
  - Báo Gini theo speaker, đặc biệt vì 1 speaker chiếm 42% dữ liệu. Nên báo cả UA khi bỏ hoặc tách speaker đó.
- Toolkit `autrainer` có thể dùng để fine-tune 1–2 mô hình nhỏ trên Colab nếu cần.

**(b) Hướng cải tiến hoặc đóng góp cho SER tiếng Việt:**
- (1) Một **mini-replication cho tiếng Việt**: so sánh công bằng giữa các họ mô hình (eGeMAPS → CNN14 → w2v2/hubert → emotion2vec) với cùng protocol và cùng mức tuning, xem có lặp lại hiện tượng chững lại hay không. Đây là đóng góp rõ ràng vì chưa có trên ViSEC.
- (2) Bài cho thấy SSL transformer encode σ(P) và jitter kém (Bảng VI). Tiếng Việt có thanh điệu, nên có thể **ghép đặc trưng prosody** (eGeMAPS: σ(P), jitter, shimmer) vào embedding emotion2vec theo layer-average. Có thể thêm probing để kiểm tra emotion2vec có cùng điểm yếu không.
- (3) Thêm nhánh **text** (transcript ASR tiếng Việt + PhoBERT, chạy được trên CPU) và late fusion. Bài cho thấy text bổ trợ cho mô hình audio *không* mã hóa ngôn ngữ (tr. 10). Emotion2vec phần lớn huấn luyện trên dữ liệu không phải tiếng Việt, nên mức bổ trợ có thể cao hơn. Đây là giả thuyết cần kiểm chứng.

## 8. Ghi chú độ tin cậy
- Bản text là arXiv v1, có ghi "Under review". Venue TAC 2026 lấy theo thông tin được giao, không thấy trong văn bản. Số liệu trong bản xuất bản chính thức có thể khác.
- Hình 4 (tr. 11) bị vỡ khi trích xuất: các con số UAR theo tập con "+/−" không gán chắc chắn được cho từng cột, nên bản tóm tắt không dùng.
- Hình 1–3 chỉ có số ở Hình 1. Hình 2 (phân bố tuning) và Hình 3 (CKA) không có số trong text.
- Có điểm không nhất quán: nhãn IS16-s-mlp/d-lstm trong Bảng I bị đảo thành IS16-s-lstm/d-mlp trong Bảng V và XV. Ngoài ra, tương quan Gini với MACs được in là "(.−25)" (tr. 9), có lẽ ý là −.25.
- Phụ lục C mô tả thí nghiệm codec (MP3, AAC, Opus, EnCodec, SemantiCodec) nhưng **không có bảng kết quả** trong text.
- Mức ngẫu nhiên .25/.20/.50 trong các bảng được tác giả dùng làm ngưỡng "chance" (tr. 9).
