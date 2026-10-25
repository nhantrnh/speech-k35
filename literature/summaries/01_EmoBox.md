# EmoBox (Interspeech 2024, CORE A)

- **Paper:** *EmoBox: Multilingual Multi-corpus Speech Emotion Recognition Toolkit and Benchmark*, Ziyang Ma, Mingjie Chen et al. (SJTU, Univ. of Sheffield, Fudan). arXiv: https://arxiv.org/abs/2406.07162 · Code: https://github.com/emo-box/EmoBox
- **Một câu tóm tắt:** EmoBox là toolkit kèm benchmark SER, gồm cách chia dữ liệu thống nhất cho 32 corpus thuộc 14 ngôn ngữ, cộng với bộ test cross-corpus cân bằng speaker/cảm xúc. Nhóm tác giả dùng nó để so sánh 10 pre-trained speech model theo giao thức frozen-feature, tức là không fine-tune backbone.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Speech Emotion Recognition (SER) nhận audio và dự đoán nhãn cảm xúc rời rạc. Muốn so sánh model thì cần split chuẩn và benchmark chung cho nhiều corpus.

**Research gap.** Các split dataset được chấp nhận rộng rãi còn rất ít. Cũng chưa có benchmark nào phủ nhiều corpus và nhiều ngôn ngữ. Hậu quả là kết quả giữa các bài khó so sánh và khó tái lập (tr. 1).

**Giải pháp.** (i) Chuẩn hóa 32 dataset: chuyển về mono 16 kHz, mỗi utterance một nhãn, chia dữ liệu theo bộ quy tắc dựa trên số speaker và độ cân bằng cảm xúc. (ii) Tạo test set cross-corpus cân bằng cho 4 corpus. Nhãn được lọc bằng emotion2vec. (iii) Benchmark 10 model gồm SSL và Whisper, trích feature ở layer cuối, đưa qua một downstream nhỏ (tr. 1–4).

## 2. Deep dive

### 2.1 Research gap
- Lĩnh vực SER "đã lâu gặp hai vấn đề": (1) có ít split dataset hợp lý và phổ quát, nên khó so sánh model; (2) chưa có benchmark dùng chung phủ nhiều corpus và ngôn ngữ, nên tái lập kết quả tốn công (Abstract, tr. 1). Nhóm tác giả dẫn [3], một bài reality check trên IEMOCAP, và SERAB [4] làm ví dụ cho hai vấn đề này (tr. 1).
- Theo tác giả, chưa có công trình SER nào đạt được một test set cân bằng cả speaker lẫn phân bố cảm xúc (tr. 1).
- Annotation của các corpus có thể sai hoặc không nhất quán, nên đánh giá cross-corpus bị nhiễu (tr. 2).

### 2.2 Giải pháp
1. **Tiền xử lý (tr. 2):** 32 dataset, 14 ngôn ngữ, gồm 12 English, 3 Mandarin, 2 mỗi ngôn ngữ French/German/Italian, 1 mỗi ngôn ngữ còn lại và 2 dataset trộn nhiều ngôn ngữ. Audio được đưa về mono 16 kHz, một nhãn/utterance.
2. **Quy tắc chia dữ liệu intra-corpus (tr. 2):**
   - Dataset có split chính thức thì giữ nguyên, ví dụ IEMOCAP 5 fold với 2 speaker/fold, MELD theo train/dev/test.
   - Dataset có dưới 4 speaker, hoặc từ 4 speaker trở lên nhưng phân bố cảm xúc giữa các speaker lệch (ví dụ M3ED), thì chia **speaker-dependent**: lấy 25% dữ liệu của mỗi cảm xúc làm test.
   - Dataset từ 4 speaker trở lên và cân bằng thì dùng **leave-speaker-out n-fold**. Nếu có 4–6 speaker thì n bằng số speaker. Nếu nhiều hơn 6 speaker thì n = 4 và gộp nhiều speaker vào mỗi fold.
3. **Test set cross-corpus (tr. 2, Bảng 2–3):** gồm IEMOCAP (elicited, crosstalk), MELD (spontaneous, noisy), RAVDESS (acted, clean) và SAVEE (acted, British, clean). Quy trình: dùng emotion2vec bản fine-tuned (huấn luyện trên hơn 10.000 giờ) gán pseudo-label, rồi chỉ giữ mẫu có pseudo-label trùng nhãn gốc. Sau đó mỗi corpus lấy 240 mẫu cho 4 lớp angry/happy/neutral/sad, tức 60 mẫu/lớp. Số speaker và số mẫu/speaker/cảm xúc lần lượt là IEMOCAP 10×6, MELD 6×10, RAVDESS 20×3, SAVEE 4×15 (Bảng 3).
4. **Model và downstream (tr. 2, 4):** wav2vec 2.0 base, HuBERT base/large, WavLM base/large, data2vec base/large, data2vec 2.0 base/large và Whisper large v3 encoder. Kích thước: base khoảng 95M, large khoảng 315M, Whisper encoder khoảng 635M tham số.
   - Feature được lấy ở **layer Transformer cuối**, sau đó qua LayerNorm.
   - Downstream gồm linear hidden layer, ReLU, pooling và classification head.
   - Sweep lr ∈ {1e-3, 1e-4} và hidden ∈ {128, 256}, rồi báo cáo cấu hình tốt nhất. Validation lấy 20% từ tập train. Mỗi lần huấn luyện chạy 100 epoch, 10 epoch đầu là warm-up.

## 3. Kết quả

- **Dữ liệu:** 32 corpus, tổng cộng 3.510 speaker, 262.020 utterance, 294,4 giờ (Bảng 1, tr. 1). Lớn nhất là MSP-Podcast với 73.042 utt và 113,6 giờ. Nhỏ nhất là Polish với 450 utt và 0,1 giờ. Không có dataset tiếng Việt.
- **Metric:** UA (unweighted average accuracy, tức trung bình recall theo lớp), WA (weighted accuracy) và Macro F1 cho intra-corpus (tr. 4). Cross-corpus báo cáo accuracy cho từng cặp train→test. Accuracy trung bình được tính trên n² − n = 12 cặp với n = 4 (Công thức 1, tr. 4).
- **Benchmark / so sánh:** 10 model được so sánh với nhau. Bài không so với SOTA đã công bố. Giao thức intra-corpus là split EmoBox, có dataset speaker-independent và có dataset speaker-dependent (xem 2.2). Cross-corpus là zero-shot: train trên toàn bộ một corpus, test trên test set cân bằng của corpus khác.
- **Bảng số chính:**

| Kết quả | Giá trị | Nguồn |
|---|---|---|
| Whisper large v3 xếp top-1 / top-3 (intra) | 23/32 · 30/32 dataset | tr. 4 |
| WavLM large xếp top-3 (intra) | 31/32 dataset | tr. 4 |
| IEMOCAP UA: Whisper / WavLM large / wav2vec2 base | 73,54 / 69,47 / 58,27 | Bảng 4, tr. 3 |
| MSP-Podcast UA: Whisper / WavLM large | 22,24 / 18,6 | Bảng 4, tr. 3 |
| MELD UA (WA): Whisper | 31,54 (51,89) | Bảng 4, tr. 3 |
| M3ED UA (WA): Whisper | 32,84 (49,42) | Bảng 4, tr. 3 |
| Cross-corpus avg acc: Whisper / WavLM large / HuBERT large / wav2vec2 base | 52,01 / 44,48 / 42,52 / 33,44 | Hình 1, tr. 4 (*) |
| Whisper đứng nhất cross-corpus | 9/12 cặp | tr. 4 |

(*) Xem mục 8 về độ tin cậy của Hình 1.

- **Cái gì work, cái gì không, vì sao:**
  - *Tác giả nêu:* Whisper large v3 mạnh nhất, có thể nhờ dữ liệu đa ngôn ngữ và scaling cả dữ liệu lẫn model (tr. 4). Trong nhóm SSL, WavLM large tốt nhất, có thể vì dùng nhiều dữ liệu hơn và có noise trong SSL training. Từ đó tác giả cho rằng "SSL feature được train trên nhiều dữ liệu hơn giúp SER" (tr. 4). Layer cuối của wav2vec 2.0 large "thất bại" trên phần lớn corpus nên không được báo cáo (chú thích 3, tr. 4). Trong cross-corpus, base model tốt nhất là HuBERT base (tr. 4).
  - *Nhận xét của người đọc:* Có thể thấy rõ khoảng cách giữa dữ liệu acted và dữ liệu tự nhiên. Các corpus acted như TESS và EmoV-DB đạt UA khoảng 99%, trong khi MSP-Podcast, MELD và M3ED chỉ khoảng 20–33% UA (Bảng 4). Trên các corpus mất cân bằng lớp này, WA cao hơn UA rất nhiều, nên UA mới là metric đáng tin. Bài không có ablation thật sự, ví dụ theo layer, theo downstream hay theo speaker, nên các lý giải "vì sao" chỉ là giả thuyết. Kết quả của data2vec rất thất thường, chẳng hạn AESDD chỉ khoảng 46–50% so với 84% của WavLM large. Điều này gợi ý rằng chỉ dùng layer cuối là chưa ổn định.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Quy mô lớn: 32 corpus, 14 ngôn ngữ, 294,4 giờ. Tác giả cho đây là benchmark SER lớn nhất tính đến thời điểm công bố (tr. 1).
- Quy tắc chia dữ liệu rõ ràng, có code công khai, nên dễ tái lập.
- Test cross-corpus cân bằng hoàn toàn về lớp và speaker, có lọc nhãn nhiễu.
- Báo cáo đủ cả UA, WA và F1.

**Nhược điểm**
- Chỉ đánh giá layer cuối của model, lý do là "khối lượng công việc lớn" (tác giả tự nêu, tr. 4).
- Một số dataset chia speaker-dependent, ví dụ M3ED và PAVOQUE, nên kết quả intra-corpus không đồng nhất về độ khó giữa các dataset (nhận xét của người đọc).
- Lọc test set bằng emotion2vec giữ lại những mẫu "dễ" và gây bias theo hướng emotion2vec. Bản thân emotion2vec lại không được đưa vào benchmark (nhận xét của người đọc).
- Không có error bar hay độ lệch giữa các fold. Hyper-parameter được chọn theo kết quả tốt nhất, và văn bản không nói rõ chọn trên validation hay trên test (nhận xét của người đọc).
- Không có ngôn ngữ Đông Nam Á hay ngôn ngữ có thanh điệu ngoài Mandarin. Bài cũng không phân tích yếu tố ngôn ngữ, chỉ gợi ý hướng này (nhận xét của người đọc).

## 5. Take-away
- Protocol quan trọng ngang model. Cách chia dữ liệu (speaker-independent hay speaker-dependent, số fold) làm thay đổi đáng kể con số báo cáo.
- Với frozen feature cộng downstream nhẹ, encoder đa ngôn ngữ và lớn (Whisper large v3) vượt các SSL chỉ train trên tiếng Anh ở đa số corpus, kể cả corpus không phải tiếng Anh.
- Trên dữ liệu tự nhiên và mất cân bằng, phải báo cáo UA/F1 song song với WA.
- Chỉ dùng layer cuối có thể thất bại hẳn (wav2vec 2.0 large), nên việc chọn hoặc tổng hợp layer là một biến số cần xét.
- Có thể dùng một SER foundation model để lọc nhãn nhiễu khi xây test set sạch.

## 6. Future work
- *Tác giả đề xuất:* thiết kế đánh giá toàn diện hơn thay vì chỉ dùng layer cuối, và rút ra kết luận về khả năng tổng quát hóa có tính hướng dẫn hơn (tr. 4). Họ cũng gợi ý dùng EmoBox nghiên cứu "tương quan và khác biệt ngôn ngữ" trong cảm xúc (tr. 4).
- *Vấn đề mở người đọc thấy:* (1) cross-lingual SER, tức train trên các ngôn ngữ giàu tài nguyên và test trên ngôn ngữ ít tài nguyên như tiếng Việt. Cross-corpus trong bài chỉ có tiếng Anh. (2) Cách chia dữ liệu công bằng khi có một speaker chiếm phần lớn dataset. (3) Đánh giá theo từng layer hoặc weighted-sum layer, kèm phương sai giữa các fold.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC được không?**
- **Có, và khá khả thi.** Giao thức của EmoBox là frozen feature cộng downstream nhỏ, giống pipeline hiện tại của nhóm. ViSEC chỉ có 3,18 giờ, nên trích feature một lần và cache lại là đủ.
- **Phần cứng:**
  - Base model (khoảng 95M tham số) chạy CPU được.
  - Whisper large v3 encoder (khoảng 635M, tr. 4) nên chạy trên Colab GPU free. Chỉ cần trích feature một lần, lưu `.npy`, rồi phần huấn luyện downstream làm trên CPU.
- **Các bước:**
  1. Định dạng metadata ViSEC theo cấu trúc data của repo EmoBox (16 kHz mono).
  2. Dùng lại script trích feature và downstream (Linear→ReLU→Pool→Linear, sweep lr {1e-3, 1e-4} và hidden {128, 256}, 100 epoch).
  3. Chạy cùng 5-fold speaker-independent của nhóm để có bảng so sánh WavLM large, HuBERT large, Whisper large v3 và emotion2vec+ trên ViSEC.
- **Lưu ý:**
  - Theo quy tắc EmoBox (tr. 2), ViSEC có hơn 6 speaker nhưng phân bố lệch (một speaker chiếm 42%), nên có thể bị xếp vào nhóm speaker-dependent. Nhóm nên giữ speaker-independent và giải thích rõ lý do: tránh rò rỉ speaker.
  - Không nên dùng emotion2vec để lọc test set rồi lại đánh giá emotion2vec trên chính test set đó.

**(b) Ý tưởng cải tiến hoặc đóng góp**
1. **Đóng góp benchmark:** báo cáo kết quả 10 model của EmoBox, cộng thêm emotion2vec+, trên ViSEC với split speaker-independent công khai. Đây sẽ là benchmark đầu tiên cho tiếng Việt theo đúng protocol EmoBox.
2. **Thử Whisper large v3 encoder:** EmoBox cho thấy Whisper vượt các SSL tiếng Anh trên nhiều ngôn ngữ (tr. 4). Tiếng Việt có thanh điệu, nên encoder đa ngôn ngữ đáng thử so với emotion2vec.
3. **Khoảng trống "chỉ dùng layer cuối"** (tr. 4) khớp với phát hiện của nhóm: trung bình 8 layer nâng UA từ khoảng 50% lên khoảng 53%. Nhóm có thể mở rộng thành phân tích theo từng layer hoặc học weighted-sum layer trên nhiều backbone.
4. **Cross-lingual:** train trên các corpus EmoBox có 4 lớp angry/happy/neutral/sad, test zero-shot trên ViSEC, hoặc dùng chúng để pre-train downstream rồi fine-tune trên ViSEC.

## 8. Ghi chú độ tin cậy
- **Bảng 5 (cross-corpus, tr. 4) bị vỡ khi trích xuất.** Mỗi hàng chỉ có 3 giá trị off-diagonal cho mỗi model, và không xác định được cột nào ứng với test set nào. Vì vậy summary không trích từng ô.
- **Hình 1:** số trung bình được ghép với tên model theo thứ tự xuất hiện. Khi tự tính trung bình 12 số của wav2vec 2.0 base trong Bảng 5 được khoảng 27,7, không khớp với 33,44. Với Whisper được khoảng 46,9, không khớp với 52,01. Có thể văn bản trích xuất bị lệch, hoặc hình và bảng không nhất quán. Cần kiểm tra lại trên PDF gốc.
- Văn bản nhắc tới "Figure 3" cho thành phần test set (tr. 2), nhưng thông tin đó thực ra nằm ở Bảng 3, có thể là lỗi của bản gốc.
- Bảng 4 trích ra khá sạch. Thứ tự cột được giả định là UA/WA/F1 theo header. Một vài ô chỉ có 1 chữ số thập phân, ví dụ 15.5 và 43.6, và được giữ nguyên.
