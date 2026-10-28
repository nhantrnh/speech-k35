# ExHuBERT (Interspeech 2024, CORE A)

- **Paper:** *ExHuBERT: Enhancing HuBERT Through Block Extension and Fine-Tuning on 37 Emotion Datasets*. Shahin Amiriparian et al. (cùng Filip Packań, Maurice Gerczuk, Björn W. Schuller), TU Munich / Univ. Augsburg / Imperial College. arXiv: https://arxiv.org/abs/2406.10275. Model: https://huggingface.co/amiriparian/ExHuBERT
- **Một câu tóm tắt:** Tác giả fine-tune HuBERT Large trên EmoSet++ (37 corpus SER, 15 ngôn ngữ, gộp về 6 lớp arousal×valence), rồi nhân đôi mỗi block encoder (block gốc đóng băng, block bản sao có skip connection và Zero Linear Layer) để transfer sang corpus mới. Trên 6 corpus chưa thấy, UAR trung bình đạt 74.2% (Bảng 2, tr. 4).

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Các corpus SER thường ít mẫu và ít người nói, nên khó huấn luyện mạng lớn trên một corpus duy nhất. Các corpus cũng khác nhau về điều kiện thu âm, kiểu cảm xúc (acted/elicited/natural) và ngôn ngữ (tr. 1).

**Research gap.** Các công trình trước đã cho thấy Transformer pre-trained (W2V2, HuBERT) mạnh cho SER, nhưng chưa ai kiểm tra liệu có học được *một* mô hình chuyển giao tốt từ tập corpus rất không đồng nhất mà không cần domain/corpus adaptation hay không (tr. 1).

**Giải pháp.** (i) Gom EmoSet++: 37 dataset, 150,907 mẫu, 119.5 giờ (tr. 1). (ii) Chọn HuBERT Large, fine-tune multi-corpus kiểu round-robin. (iii) Áp dụng Backbone Block Expansion (BBE), mượn từ LLaMA Pro, để ra ExHuBERT 48 layer. Sau đó chỉ fine-tune các block mới trên corpus đích (tr. 2–3).

## 2. Deep dive

### 2.1 Research gap
- Phần lớn database cảm xúc chỉ có "comparatively few samples or speakers", cản trở việc huấn luyện mạng lớn trên một corpus (tr. 1).
- Các hướng cross/multi-corpus trước đây phải dùng chiến lược đặc biệt như domain adaptation hay adapter transfer learning (EmoNet) (tr. 1).
- Wagner et al. fine-tune W2V2/HuBERT chỉ trên MSP-Podcast. Theo tác giả, "none have investigated" việc học một mô hình duy nhất trên tập database dị biệt mà không cần chiến lược adaptation (tr. 1).

### 2.2 Giải pháp
1. **Gộp nhãn.** 106 lớp cảm xúc gốc được map về 6 lớp = {low, high arousal} × {negative, neutral, positive valence}, dựa trên Russell's Circumplex (tr. 1). Split speaker-independent lấy theo split gốc, hoặc tự dựng, hoặc chia 10%/10% test/val khi không có thông tin speaker (tr. 1–2). Không re-weight hay re-balance dữ liệu (tr. 2).
2. **Chọn backbone.** So sánh 6 Transformer (W2V2 XLS-R 300M/1B, Whisper Medium/Large-v3, HuBERT Large/XLarge), mỗi mô hình gắn một linear head 6 lớp. Fine-tune round-robin trên 26 corpus của EmoSet, mỗi bước một batch từ từng dataset. CNN encoder đóng băng. 3k steps, AdamW, lr 1e-5. Input là waveform 16 kHz; riêng Whisper dùng log-Mel 80/128 bin (tr. 2).
3. **Fine-tune HuBERT Large trên EmoSet++** (round-robin, mỗi dataset đóng góp như nhau) (tr. 2).
4. **BBE.** Nhân đôi từng layer encoder kèm trọng số, chèn bản sao ngay sau layer gốc (24 → 48 layer). Mỗi bản sao có skip connection và một **Zero Linear Layer** (trọng số khởi tạo 0) ở cuối, nên ban đầu đầu ra của bản sao bằng 0. Nhờ vậy, lúc khởi đầu mô hình hành xử y hệt HuBERT gốc. Layer gốc và CNN encoder bị đóng băng; chỉ layer bản sao và classifier head được huấn luyện trên corpus đích (tr. 2, Hình 2 tr. 3).

## 3. Kết quả

- **Dữ liệu:** EmoSet++ có 37 corpus, 15 ngôn ngữ, 150,907 mẫu, 119.5 h; phần lớn mẫu dài 0–5 s (tr. 1–2, Hình 1). Paper chỉ nêu tên 8 corpus trong Bảng 1: EMO-DB (Đức), DEMoS (Ý), EmoFilm, EmotiW-2014, eNTERFACE, IEMOCAP, MELD và **MES (Mandarin Emotional Speech)**. Tác giả có nhắc đến Mandarin, Persian, Urdu (tr. 1). Danh sách đủ 37 corpus nằm trong supp-mat (`supp-mat.pdf` trên HF `amiriparian/ExHuBERT`, Bảng 1), đã kiểm tra ngày 27/10/2026. **Không có corpus tiếng Việt.** Ngôn ngữ thanh điệu gồm tiếng Quan Thoại (CASIA, CVE, MES, ESD) và **tiếng Miến Điện (BES)**. Các corpus còn lại: ABC, AD, DEMoS, DES, EA-ACT, EA-BMW, EA-WSJ, EMO-DB, eNTERFACE, EU-EV, EmoFilm, EmotiW-2014, FAU Aibo, GEMEP, GVESS, IEMOCAP, MELD, PPMMK, SIMIS, SmartKom, SUSAS, TurkishEmo, TESS, EU-EmoSS, CREMA-D, RAVDESS, ShEMO (Ba Tư), SAVEE, URDU, SUBESCO (Bangla), MESD (Tây Ban Nha Mexico), EMOVO (Ý). Sáu corpus đánh giá ngoài EmoSet++: AESI, ASVP-ESD, JL-Corpus, MLEnd, SyntAct (giọng tổng hợp), VIVAE (tr. 3). Paper không nêu kích thước từng corpus.
- **Metric:** UAR (Unweighted Average Recall), tức trung bình recall trên các lớp, chọn vì không thiên vị lớp đông hay thưa (tr. 2). Paper không báo cáo WA.
- **Benchmark/protocol:** Thí nghiệm 1 dùng test partition speaker-independent của các corpus *thuộc* EmoSet/EmoSet++ (Bảng 1). Thí nghiệm 2 fine-tune từng mô hình trên 6 corpus *ngoài* EmoSet++ rồi đo trên "unseen test" (Bảng 2). Baseline gồm W2V2 Emotion (Wagner et al., MSP-Podcast), W2V2 XLS-R, HuBERT Large LS960, HuBERT Large EmoSet++, cùng các ablation ExHuBERT. Paper không ghi rõ cách chia train/test cho 6 corpus ngoài, cũng không nói có speaker-independent hay không.

**Bảng số chính (UAR %)**

| Thiết lập | Avg UAR | Nguồn |
|---|---|---|
| HuBERT Large, fine-tune trên EmoSet (8 corpus) | 62.7 | Bảng 1, tr. 3 |
| W2V2 XLS-R 300M (EmoSet) | 57.1 | Bảng 1, tr. 3 |
| Whisper Medium / Large-v3 (EmoSet) | 42.0 / 41.4 | Bảng 1, tr. 3 |
| HuBERT Large, 83.7% EmoSet++ / full EmoSet++ | 64.9 / 69.7 | Bảng 1, tr. 3 |
| 6 corpus ngoài: W2V2 Emotion / W2V2 XLS-R | 52.1 / 54.7 | Bảng 2, tr. 4 |
| HuBERT Large LS960 / HuBERT Large EmoSet++ | 63.3 / 71.1 | Bảng 2, tr. 4 |
| ExHuBERT Large LS960 (BBE, không có EmoSet++) | 61.3 | Bảng 2, tr. 4 |
| **ExHuBERT Large EmoSet++** (336.68M tham số trainable) | **74.2** | Bảng 2, tr. 4 |
| ExHuBERT Non-Frozen / ExHuBERT XLarge (664.18M) | 66.5 / 42.0 | Bảng 2, tr. 4 |
| Ví dụ từng corpus (MLEnd): HuBERT EmoSet++ 81.4 so với ExHuBERT 80.0 | | Bảng 2, tr. 4 |

**Cái gì work, cái gì không, vì sao**
- *Tác giả nêu:* Pre-train trên dữ liệu cảm xúc nhiều corpus là yếu tố đóng góp lớn nhất: từ 63.3 lên 71.1 trên corpus ngoài, và từ 62.7 lên 69.7 trên corpus trong (tr. 3–4). Mọi corpus trong Bảng 1 đều hưởng lợi, nhưng EmoFilm và MES ngừng tăng sau 5 corpus mới đầu tiên (tr. 3).
- *Tác giả nêu:* BBE chỉ có ích khi backbone đã được fine-tune cho cảm xúc, tức domain shift nhỏ (71.1 → 74.2). Áp BBE lên HuBERT LS960 lại giảm (63.3 → 61.3) (tr. 3–4). Với SyntAct, fine-tune cảm xúc làm giảm điểm (93.7 → 84.6), còn BBE kéo lại lên 93.0. Tác giả *giả thuyết* rằng nếu không có BBE, tri thức pre-train bị ghi đè sớm (tr. 3).
- *Tác giả nêu:* Mở băng layer gốc làm giảm điểm (66.5, thấp hơn cả fine-tune thường). Nhân ba layer thì overfit nặng (42.0) (tr. 4). Pre-train EmoSet++ còn giúp hội tụ nhanh hơn (Hình 3, tr. 4).
- *Nhận xét của người đọc:* Mức +3.1 UAR của BBE không đi kèm độ lệch chuẩn hay số lần chạy lặp lại. Gain cũng không đều giữa các corpus (MLEnd giảm). BBE còn thêm khoảng 25M tham số trainable so với HuBERT EmoSet++, nên phép so sánh chưa cân bằng về dung lượng. Whisper dùng chung một cấu hình huấn luyện (3k steps, lr 1e-5) với các mô hình khác, nên kết quả kém của nó có thể một phần do chưa tune riêng.

**Kết quả theo từng corpus trong supp-mat (UAR %), đáng chú ý cho ngôn ngữ thanh điệu.** Cột "HuBERT Large EmoSet++" so với các model chưa fine-tune cảm xúc:

| Corpus | W2V2 XLS-R 300M / 1B | HuBERT Large | HuBERT Large EmoSet++ |
|---|---|---|---|
| BES (Miến Điện) | 55,0 / 60,0 | 52,5 | **41,2** |
| CASIA (Quan Thoại) | 48,0 / 41,8 | 46,8 | 49,8 (bản +5 corpus: 63,0) |
| CVE (Quan Thoại) | 71,5 / 63,0 | 66,5 | 75,5 |
| MES (Quan Thoại) | 66,3 / 48,8 | 67,5 | 67,5 |

*Nhận xét của người đọc:* fine-tune nhiều corpus giúp mạnh ở phần lớn corpus châu Âu (EMO-DB 90,0 → 99,1; EU-EV 41,1 → 92,8), nhưng với ngôn ngữ thanh điệu thì không ổn định: BES giảm hẳn, CASIA giảm so với bản +5 corpus, MES không tăng. Đây là bằng chứng cho G1 (ngôn ngữ thanh điệu chưa được phục vụ tốt). BES chỉ có ít mẫu nên dao động có thể lớn; paper không báo số mẫu hay độ lệch.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Thu thập multi-corpus quy mô lớn (37 corpus, 15 ngôn ngữ) và công bố model trên HuggingFace.
- BBE đơn giản: khởi đầu không làm đổi hành vi mô hình (zero-init), giữ nguyên tri thức cũ.
- Ablation khá rõ, tách riêng tác dụng của EmoSet++ và của BBE (LS960 so với EmoSet++, frozen so với non-frozen, nhân 2 so với nhân 3).

**Nhược điểm**
- Fine-tune và triển khai tốn tài nguyên, hạn chế dùng trên thiết bị yếu (tác giả tự nêu, tr. 4).
- Chưa có MSP-Podcast và chưa hỗ trợ nhãn liên tục arousal/valence/dominance (tác giả tự nêu, tr. 4).
- Gộp 106 nhãn về 6 lớp arousal×valence làm mất các lớp rời rạc. Muốn dùng cho bài toán 4 lớp thì phải map lại (nhận xét của người đọc).
- Paper không nêu protocol chia dữ liệu cho 6 corpus ngoài, không có error bar hay seed, không có WA (nhận xét của người đọc).
- Danh sách 37 corpus không có trong paper chính, chỉ có trong supp-mat. Trong đó không có tiếng Việt; ngôn ngữ thanh điệu chỉ có Quan Thoại và Miến Điện, và trên Miến Điện model sau fine-tune còn kém XLS-R. Một số chi tiết không khớp nhau, xem mục 8 (nhận xét của người đọc).
- Checkpoint gốc là `hubert-large-ls960-ft`, đã fine-tune ASR tiếng Anh (chú thích 5, tr. 2), nên có thể thiên về tiếng Anh (nhận xét của người đọc).

## 5. Take-away
- Fine-tune trung gian trên dữ liệu cảm xúc (task-adaptive) đáng giá hơn việc tăng kích thước backbone: HuBERT XLarge thua Large (56.0 so với 62.7, Bảng 1).
- Khi transfer sang corpus nhỏ, nên giữ backbone đóng băng và chỉ thêm tham số mới (BBE, adapter). Mở băng toàn bộ hoặc thêm quá nhiều tham số đều làm hại kết quả (Bảng 2).
- Zero-init cho module mới là cách rẻ để fine-tune ổn định.
- Gộp nhãn qua Circumplex (arousal×valence) là cách thực tế để trộn nhiều corpus có bộ nhãn khác nhau.
- Whisper (encoder ASR) kém hẳn W2V2/HuBERT cho SER trong setup này (Bảng 1).

## 6. Future work
- **Tác giả đề xuất (tr. 4):** thêm MSP-Podcast vào EmoSet++, mở rộng ExHuBERT sang dự đoán liên tục arousal/valence/dominance.
- **Vấn đề mở (người đọc):** (1) Chưa rõ ExHuBERT transfer thế nào sang ngôn ngữ thanh điệu ít tài nguyên như tiếng Việt, nơi F0 vừa mang nghĩa từ vựng vừa mang cảm xúc. (2) BBE là phương án nặng (thêm 24 layer); nên so với các cách nhẹ hơn như LoRA/adapter ở cùng số tham số. (3) Bài báo chưa phân tích ảnh hưởng của mất cân bằng corpus và speaker, ví dụ một speaker chiếm phần lớn dữ liệu.

## 7. Liên hệ với đồ án của nhóm

**(a) Có chạy được trên ViSEC không?**
- *Rẻ nhất, khả thi trên CPU:* tải checkpoint từ HuggingFace, dùng ExHuBERT/HuBERT EmoSet++ như **feature extractor đóng băng**. Lấy embedding từng layer (hoặc trung bình các layer, giống thí nghiệm emotion2vec) rồi cho vào logistic regression, giữ nguyên 5-fold speaker-independent để so trực tiếp với baseline UA ≈ 50/53%. Mô hình lớn (24 layer gốc + 24 layer mới) nên trích feature 3.18 h audio trên CPU sẽ chậm nhưng làm được: chỉ cần trích một lần rồi cache. Cũng có thể dùng thẳng head 6 lớp và map về 4 lớp: neutral → neutral valence; angry → high-arousal negative; happy → high-arousal positive; sad → low-arousal negative. Đây là phép đo zero-shot cross-lingual.
- *Fine-tune BBE như paper:* cần huấn luyện 336.68M tham số (Bảng 2), trong khi tác giả dùng RTX-3090 24 GB (tr. 4). Trên Colab free (T4 16 GB) có thể làm được nếu dùng fp16, batch nhỏ và cắt clip ngắn, nhưng 5 fold × 10k steps khó vừa giới hạn phiên. Thực tế hơn là chỉ fine-tune vài block trên cùng, hoặc dùng LoRA.
- Cần kiểm tra model card/code trên HuggingFace (chưa xác minh) để biết cách load lớp BBE tùy biến.

**(b) Ý tưởng đóng góp cho SER tiếng Việt**
- So sánh **emotion2vec+ và HuBERT EmoSet++/ExHuBERT** làm feature đóng băng trên ViSEC. Đây là một benchmark cross-lingual cho tiếng Việt mà paper chưa có.
- **BBE/zero-init adapter nhẹ:** thêm vài block bản sao (hoặc adapter zero-init) trên một backbone đóng băng, huấn luyện trên ViSEC. Nên kèm regularization hoặc chuẩn hóa theo speaker vì speaker chiếm 42% dữ liệu.
- **Trộn corpus kiểu round-robin:** thêm corpus tiếng Quan Thoại (MES/CASIA) hoặc corpus đa ngôn ngữ làm dữ liệu phụ khi fine-tune, rồi đo xem ngôn ngữ thanh điệu có giúp hơn ngôn ngữ không thanh điệu hay không.

## 8. Ghi chú độ tin cậy
- Bảng 1 và 2 trích ra khá sạch, nhưng phần đánh dấu in đậm/tô bóng bị mất nên không kiểm tra được.
- Không khớp nhỏ: phần text ghi Whisper đạt 42.0% và **41.1%** (tr. 2), còn Bảng 1 ghi **41.4**.
- Mục 4.1 nói đánh giá trên "26 corpus của EmoSet" nhưng Bảng 1 chỉ có 8 corpus. Cách hiểu "83.7% EmoSet++ = thêm 5 corpus" (tr. 3) trong khi 37 − 26 = 11 corpus chưa được giải thích. Danh sách 37 corpus đã đối chiếu với supp-mat (27/10/2026). Supp-mat chỉ có 1 bảng UAR và tài liệu tham khảo, không có số mẫu từng corpus.
- Cột "HuBERT XLarge" trong Bảng 1 tôi hiểu là fine-tune trên EmoSet. Thứ tự cột Non-Frozen và XLarge trong Bảng 2 suy ra từ phần text (tr. 3–4).
- Tổng số tham số của ExHuBERT không được nêu, chỉ có số tham số trainable.
- **Bổ sung khi đọc lại (29/10/2026):**
  - Footnote 5–6 (tr. 2) cho thấy baseline HuBERT ở Bảng 1 là checkpoint `hubert-large-ls960-ft`, tức **đã fine-tune cho nhận dạng lời nói**. Whisper được train cùng cấu hình 3.000 bước, lr 1e-5. Kết quả Whisper kém nhất (42%) ngược với EmoBox và SAILER, nơi Whisper-large-v3 mạnh nhất, nên việc chọn HuBERT làm nền chưa được chứng minh chắc chắn.
  - Mức tăng +3,1 UAR của block mở rộng chủ yếu nhờ SyntAct (giọng tổng hợp, +8,4). Bỏ SyntAct thì chỉ còn +2,1 (68,3 → 70,4).
  - Huấn luyện tổng cộng 313 giờ trên một RTX-3090 (tr. 4).
  - Phân tích chéo: `../analysis_top5.md` mục 2.1.
