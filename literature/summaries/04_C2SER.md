# C²SER: ALM cho SER ổn định nhờ Contextual Perception + CoT (IEEE/ACM TASLP, vol. 34, Q1)

- **Paper:** *Steering Language Model to Stable Speech Emotion Recognition via Contextual Perception and Chain of Thought*. Zhixian Zhao et al. (ASLP@NPU, Lei Xie). arXiv: https://arxiv.org/abs/2502.18186. Code: https://github.com/zxzhao0/C2SER
- **Venue:** IEEE/ACM TASLP vol. 34, tr. 415–426 (theo trích dẫn ở bài khác; arXiv ghi accepted by TASLP). Vol. 34 nhiều khả năng là năm 2026, cần xác minh năm và DOI trên IEEE Xplore.
- **Một câu tóm tắt:** C²SER ghép Whisper encoder (ngữ nghĩa) với Emotion2Vec-S (âm học; là emotion2vec có thêm category-level contrastive loss) vào Qwen2-7B-Instruct (LoRA), huấn luyện với explicit CoT rồi self-distill sang implicit CoT để giảm hallucination khi nhận dạng cảm xúc.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Các audio language model (ALM) như Qwen2-Audio làm SER không ổn định: chúng "hallucinate", tức là bịa ra ngữ cảnh không có trong audio rồi dẫn tới nhãn sai (ví dụ câu vui bị gán "sadness" kèm lý do "Maybe he is preparing for an exam") (tr. 1, Hình 1).

**Research gap.** ALM thiếu cơ chế suy luận bám vào bằng chứng âm học và ngữ nghĩa. Ở tầng biểu diễn, các SSL model cho cảm xúc (gồm emotion2vec) chỉ dùng ràng buộc ở mức instance, nên dễ nhầm những cảm xúc nghe giống nhau như fear và sadness (tr. 3).

**Giải pháp.** (i) Contextual perception: Whisper-medium encoder cùng Emotion2Vec-S, nối với LLM qua một connection module. (ii) Explicit CoT: model mô tả nội dung lời nói và phong cách nói (tốc độ, cao độ, năng lượng) trước, sau đó mới suy ra cảm xúc. (iii) Self-distillation sang implicit CoT, trong đó model trả lời trực tiếp. Tác giả cũng giới thiệu test set Emo-Emilia (1.400 câu Trung và Anh) (tr. 2, 6).

## 2. Deep dive

### 2.1 Research gap
- ALM có khả năng hiểu audio tổng quát nhưng làm SER còn kém, chủ yếu vì hallucination. Model có thể bị nội dung lời nói đánh lừa. DeSTA và Kang et al. có cải thiện khả năng cảm nhận paralinguistic nhưng "do not explicitly address the reasoning deficits" (tr. 2).
- emotion2vec kết hợp utterance-level loss với frame-level loss, nhưng cả hai "operate at the instance level". Không có ràng buộc nào kéo các câu cùng nhãn lại gần nhau, nên fear và sadness dễ bị lẫn (tr. 3).
- Explicit CoT chạy chậm khi inference và lỗi có thể dồn qua các bước suy luận dài (tr. 5).

### 2.2 Giải pháp
1. **Emotion2Vec-S** (tr. 3–4, 7). Kiến trúc giữ nguyên emotion2vec_base (data2vec 2.0 kèm utterance tokens). Tác giả thêm một category-level contrastive loss lấy cảm hứng từ CLIP: trên global embedding *G* (average pooling), các câu cùng nhãn là cặp dương, khác nhãn là cặp âm, dùng cosine similarity. Câu không có nhãn được đánh dấu "unknown" (Hình 3), nên đây là semi-supervised. Hàm loss: *L = L_Frm + λ_utt·L_Utt + λ_cate·L_Cate* với λ_utt = 0,1 và λ_cate = 100 (tr. 4, 7). Có thêm classifier 3 lớp FC. Backbone, kích thước model và số chiều feature giữ đúng như emotion2vec (tr. 7). Dữ liệu train gồm các corpus có nhãn ở Bảng II cùng khoảng 2.400 giờ dữ liệu nội bộ không nhãn (tr. 5). Model được train trên 8 GPU RTX 4090 (tr. 7).
2. **Contextual perception** (tr. 3, 7). Whisper-medium encoder (24 lớp Transformer) cho biểu diễn ngữ nghĩa *S*. Emotion2Vec-S, được freeze, cho biểu diễn âm học *A*. Connection module gồm 4 lớp Transformer và một lớp linear (FFN 2.560). LLM là Qwen2-7B-Instruct với LoRA (r = 8, α = 32, dropout 0,1). Train trên 2 GPU A6000.
3. **Dữ liệu explicit CoT** (tr. 4–5, Bảng I). Pitch đo bằng PENN, energy bằng pyloudnorm, speaking rate là số phoneme chia thời lượng. Mỗi đại lượng được rời rạc hoá thành Low/Medium/High theo ngưỡng µ±σ. GLM-4-9B-Chat sinh câu lý giải từ các nhãn này, transcript và nhãn cảm xúc gốc.
4. **Implicit CoT** (tr. 5). Dùng cùng dữ liệu nhưng target chỉ là câu mô tả cảm xúc. Trong mỗi batch, xác suất lấy mẫu explicit giảm tuyến tính từ 1,0 về 0,0, nên cuối giai đoạn model chỉ còn học implicit.
5. **Đánh giá ALM** (tr. 8). Output tự do của model được Qwen2.5-14B ánh xạ về 1 trong 7 nhãn.

## 3. Kết quả

- **Dữ liệu.** Train (Bảng II, tr. 6): IEMOCAP, ESD, MER2024, BIIC-Podcast, MSP-Podcast, cùng một corpus nội bộ tiếng Trung (439.300 câu, 788,35 giờ, nhãn tự động lấy giao của emotion2vec_plus_large và GLM-4). Tổng cộng 672.668 câu, 1.215,72 giờ, 7 nhãn. Neutral chiếm gần một nửa, fear và disgust mỗi loại dưới 2% (tr. 6). Test (Bảng IV, tr. 8): CASIA, M3ED (Trung); MELD, EmoV-DB (Anh); ESD, ASVP-ESD (hỗn hợp); EMOVO (Ý) và MESD (Mexico) dùng làm zero-shot cross-lingual; Emo-Emilia gồm 1.400 câu, 7 nhãn × 100 câu × 2 ngôn ngữ, khoảng 3,3 giờ (Bảng III, tr. 6).
- **Metric.** WA (accuracy tổng), UA (trung bình accuracy theo lớp) và Macro F1 (tr. 7).
- **Baseline và protocol.**
  - SSL model (WavLM-base, data2vec, data2vec2.0, emotion2vec, Emotion2Vec-F tức emotion2vec train trên cùng corpus): theo protocol EmoBox. Lấy feature lớp Transformer cuối, đưa qua linear, ReLU, pooling rồi classifier, đánh giá bằng leave-one-session-out 5-fold CV (tr. 7). Bài không nói rõ protocol này có speaker-independent hay không.
  - ALM (Qwen2-Audio, SenseVoice-Small, SECap train lại trên cùng dữ liệu, và hệ cascade Whisper-m + Qwen2-7B): inference trực tiếp trên test set. MELD và ESD là in-domain, các bộ còn lại là zero-shot (tr. 7, chú thích Bảng VI).

**Bảng số chính** (UA %, nguồn Bảng V/VI/VIII, tr. 8–10)

| Hạng mục | emotion2vec | Emotion2Vec-S | Qwen2-Audio | C²SER explicit | C²SER implicit |
|---|---|---|---|---|---|
| CASIA | 47,58 | 62,95 | 48,17 | 46,62 | 53,33 |
| M3ED | 22,04 | 23,82 | 19,53 | 32,29 | 36,68 |
| MELD | 23,20 | 21,31 | 36,82 | 30,36 | 38,66 |
| ESD | 70,22 | 79,84 | 56,26 | 93,81 | 96,33 |
| EMOVO (Ý) | 41,02 | 42,88 | 35,88 | 37,59 | 41,67 |
| Emo-Emilia | 68,02 | 80,66 | 39,07 | 68,29 | 69,00 |

Ablation trên Emo-Emilia (Bảng VIII, tr. 10), UA: model đầy đủ 69,00; bỏ Whisper 32,07; bỏ Emotion2Vec-S 57,93; bỏ CoT 43,14. Fine-tune C²SER trên MELD trong 6 epoch nâng UA từ 38,66 lên 49,30 (Bảng IX, tr. 10).

Lưu ý: hai cột Emotion2Vec-S/emotion2vec (fine-tune có giám sát theo kiểu EmoBox) và các cột ALM (inference trực tiếp) dùng protocol khác nhau, không so trực tiếp được với nhau (tr. 9).

**Cái gì work, cái gì không, vì sao**
- *Tác giả khẳng định:*
  - Emotion2Vec-S tốt hơn emotion2vec và Emotion2Vec-F trên đa số bộ, rõ nhất ở tiếng Trung và các bộ đa ngôn ngữ (tr. 8–9).
  - Hệ cascade sụp trên các bộ mà âm học quyết định, như ESD và CASIA, vì bước ASR đã bỏ mất paralinguistic (tr. 9).
  - Implicit CoT tốt hơn explicit, nhất là trên M3ED và CASIA, nhờ giảm error propagation. Implicit sinh dưới 10 token, explicit trên 40 token (tr. 10).
  - Cho Qwen2-Audio làm CoT chỉ bằng prompt thì kết quả còn tệ hơn: UA giảm từ 39,07 xuống 32,57 với explicit và 25,79 với implicit (Bảng VII, tr. 10).
  - Disgust và fear đạt accuracy dưới 20% trên Emo-Emilia, do dữ liệu train lệch (tr. 10).
- *Nhận xét của người đọc:*
  - Emotion2Vec-S không thắng ở mọi nơi. Trên MELD nó thua emotion2vec (21,31 so với 23,20), và F1 trên ASVP-ESD cũng thấp hơn (45,63 so với 49,60).
  - Mức tăng lớn trên Emo-Emilia (68,02 lên 80,66) có thể bị thổi phồng. Nhãn của Emo-Emilia được lọc ban đầu bằng emotion2vec (tr. 6), và category loss được train trên dữ liệu có nhãn giao với tập đánh giá (MELD train, phần lớn ESD).
  - Đóng góp của Whisper (ngữ nghĩa) lớn hơn hẳn Emotion2Vec-S trong ablation.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Ý tưởng category-level contrastive loss đơn giản và không đổi kiến trúc. Emotion2Vec-S có thể thay thẳng emotion2vec_base.
- CoT được dựng từ đặc trưng đo được (pitch, energy, rate), nên lý giải của model có căn cứ và diễn giải được.
- Đánh giá rộng: 9 bộ test, có cả zero-shot cross-lingual. Có baseline cascade và SECap train trên cùng dữ liệu.
- Công bố code, checkpoint và test set (tr. 1–2).

**Nhược điểm**
- Disgust và fear rất kém do dữ liệu lệch (tác giả tự nêu, tr. 10, 11).
- Model 7B tốn tài nguyên, cần nén để triển khai (tác giả tự nêu, tr. 11).
- Chưa đánh giá độ nhạy với cách viết prompt (tác giả tự nêu, tr. 11).
- Không đo trực tiếp tỉ lệ hallucination, dù đây là vấn đề trung tâm của bài. Bài chỉ báo UA/WA/F1 (nhận xét của người đọc).
- Nhãn của dữ liệu nội bộ và Emo-Emilia đều sinh bằng emotion2vec + GLM, nên có nguy cơ thiên vị về phía họ emotion2vec (nhận xét của người đọc).
- Protocol EmoBox không nêu rõ speaker-independent. Ablation chỉ làm trên Emo-Emilia và không có ablation riêng cho λ_cate (nhận xét của người đọc).

## 5. Take-away
- Trên dữ liệu có nhãn, thêm supervised/semi-supervised contrastive loss ở mức lớp lên một SSL emotion model có thể tăng mạnh khả năng tách lớp mà không phải đổi kiến trúc.
- Ngữ nghĩa (Whisper) và âm học bổ sung cho nhau. Bỏ phần âm học, hệ cascade thất bại trên dữ liệu acted.
- Muốn LLM dùng được đặc trưng prosody thì có thể rời rạc hoá pitch/energy/rate thành Low/Medium/High theo µ±σ.
- CoT phải được dạy qua training. Chỉ prompt CoT cho một ALM có sẵn thì kết quả còn tệ hơn.
- Kết quả zero-shot của ALM vẫn thấp hơn một SSL model fine-tune in-domain trên nhiều bộ (tr. 9).

## 6. Future work
- *Tác giả đề xuất (tr. 11):* dùng corpus cân bằng và đa dạng hơn; thêm đầu vào đa phương thức như hình ảnh; đánh giá độ nhạy với prompt; nén model hoặc fine-tune chuyên biệt để cân bằng giữa hiệu năng và hiệu quả.
- *Vấn đề mở người đọc thấy:*
  1. Cần metric định lượng cho hallucination trong SER.
  2. Cần kiểm tra Emotion2Vec-S trên ngôn ngữ chưa thấy với protocol speaker-independent nghiêm ngặt.
  3. Ngưỡng µ±σ tính trên toàn corpus bỏ qua chuẩn hoá theo từng speaker, trong khi pitch phụ thuộc mạnh vào người nói.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái dùng trên ViSEC.**
- *Toàn bộ C²SER:* train lại không khả thi trên CPU hay Colab free, vì cần Qwen2-7B cộng Whisper-medium và bài dùng 2 GPU A6000. Inference zero-shot trên Colab chỉ khả thi nếu lượng tử hoá 4-bit, đây là phỏng đoán chưa kiểm chứng. Kể cả chạy được, model chưa thấy tiếng Việt và Whisper chủ yếu đóng góp ngữ nghĩa, nên chỉ đáng làm như một baseline zero-shot tham khảo.
- *Emotion2Vec-S độc lập:* đây là phần đáng thử nhất. Kiến trúc và số chiều feature giống hệt emotion2vec_base (tr. 7), nên nếu repo hoặc HF collection có checkpoint Emotion2Vec-S thì chỉ cần thay checkpoint trong pipeline hiện tại: frozen embedding, trung bình 8 lớp, logistic regression, 5-fold speaker-independent. Phần này chạy được trên CPU. Bài không nói rõ checkpoint Emotion2Vec-S có được phát hành riêng hay không; nhóm cần kiểm tra trên GitHub/HF.

**(b) Ý tưởng cải tiến hoặc đóng góp cho tiếng Việt.**
1. Áp dụng category-level contrastive loss (dạng SupCon) trên ViSEC. Ví dụ: train một projection head nhỏ phía trên embedding emotion2vec đã freeze, dùng contrastive loss với mẫu cùng nhãn làm cặp dương, rồi mới cho qua linear probe. Cách này chạy được trên CPU và là phiên bản rẻ của Emotion2Vec-S. Với lớp sad/angry dễ nhầm, đây là hướng tự nhiên.
2. Ghép thêm đặc trưng prosody tường minh (pitch qua PENN hoặc pyworld, loudness, speaking rate), rời rạc hoá theo µ±σ nhưng chuẩn hoá theo từng speaker. Điều này quan trọng vì một speaker chiếm 42% dữ liệu ViSEC.
3. Thêm nhánh ngữ nghĩa: embedding của Whisper hoặc PhoWhisper encoder, ghép với emotion2vec. Ablation của bài cho thấy riêng Whisper đóng góp rất lớn. Cần lưu ý ViSEC có thể là dữ liệu acted với nội dung trung tính; khi đó lợi ích sẽ thấp, giống trường hợp cascade thất bại trên ESD và CASIA.

## 8. Ghi chú độ tin cậy
- Định dạng in đậm và gạch chân trong Bảng V/VI bị mất khi trích xuất, nên không xác định được ô "best" theo đánh dấu của tác giả. Vài ô bị dính số: ASVP-ESD hàng emotion2vec "48.6058.30" được tách thành 48,60 / 58,30; Emotion2Vec-S "58.8845.63" được tách thành 58,88 / 45,63; MELD C²SER "38.6653.10" được tách thành 38,66 / 53,10, khớp với Bảng IX.
- Bảng II ghi ESD có 3.500 câu và 29,1 giờ, mâu thuẫn với câu "held out 3,500 samples as a separate test set" (tr. 6). Không xác định được con số nào đúng.
- Hình 4–7 (phân bố nhãn, accuracy theo lớp) không có số trong bản text. Các số ">90%" và "<20%" lấy từ lời văn ở tr. 10.
- Số chiều embedding của Emotion2Vec-S không được nêu rõ; chỉ biết là "same feature dimensions" như emotion2vec_base.
- Bài không mô tả cấu hình "w/o CoT" trong ablation (có thể là train chỉ với nhãn).
- Bảng VI có số lạ ở hệ cascade trên ESD (UA 9,22 nhưng WA 64,57). Giữ nguyên như trong text, không giải thích được.
