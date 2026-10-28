# Emo-DNA: Emotion Decoupling and Alignment Learning for Cross-Corpus SER (ACM MM 2023, A\*)

- **Paper:** Jiaxin Ye, Yujie Wei, Xin-Cheng Wen, Chenglong Ma, Zhizhong Huang, Kunhong Liu, Hongming Shan (Fudan University và cộng sự). ACM Multimedia 2023, [doi:10.1145/3581783.3611704](https://doi.org/10.1145/3581783.3611704), arXiv: https://arxiv.org/abs/2308.02190. Code: https://github.com/Jiaxin-Ye/Emo-DNA (có checkpoint).
- **Một câu tóm tắt:** Emo-DNA là phương pháp thích nghi miền không cần nhãn (UDA) cho SER khác bộ dữ liệu. Model có hai encoder riêng: một học đặc trưng cảm xúc, một học đặc trưng "thuộc bộ dữ liệu nào". Loss contrastive đẩy hai loại đặc trưng tách xa nhau. Sau đó đặc trưng cảm xúc được căn chỉnh giữa hai bộ dữ liệu ở cả mức lớp (nhãn giả có ngưỡng thích nghi) lẫn mức toàn bộ (MK-MMD). Trên 30 cặp nguồn → đích, arousal đạt WAR 74,3 so với 60,0 khi không thích nghi.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Train trên một bộ dữ liệu có nhãn (nguồn), chạy trên một bộ dữ liệu khác không có nhãn (đích). Hai bộ khác nhau về ngôn ngữ, văn hoá, người nói, nội dung và quy mô (tr. 1).

**Gap.** Các phương pháp UDA trước chỉ kéo phân bố toàn cục của nguồn và đích lại gần nhau. Tác giả chỉ ra hai lỗi (tr. 2):
1. **Căn chỉnh nhầm (false alignment).** Đặc trưng cảm xúc và đặc trưng bộ dữ liệu (ngôn ngữ, người nói) bị trộn vào nhau, nên kéo hai phân bố lại gần thì cũng kéo luôn phần không liên quan tới cảm xúc.
2. **Lẫn lớp (class confusion).** Căn chỉnh toàn cục không giữ đúng lớp, nên đặc trưng "arousal cao" ở đích có thể bị kéo về phía "arousal thấp" ở nguồn.

**Giải pháp.** Gồm hai phần (tr. 3–5):
- **Tách đặc trưng bằng contrastive.** Hai encoder chung một backbone. Loss đẩy prototype cảm xúc ra xa prototype bộ dữ liệu.
- **Căn chỉnh hai mức.** Mức lớp dùng supervised contrastive trên nhãn giả của đích, chọn bằng ngưỡng thích nghi. Mức bộ dữ liệu dùng MK-MMD.

## 2. Deep dive

### 2.1 Research gap
- Hai nhóm UDA chính là căn chỉnh theo độ đo phân kỳ (MMD, MK-MMD) và học đối kháng (DANN, CDAN). Cả hai đều chỉ khớp phân bố biên mà không tách thông tin cảm xúc ra khỏi thông tin bộ dữ liệu (tr. 1–2).
- Theo tác giả, Emo-DNA là bài đầu tiên gọi tên hai lỗi "căn chỉnh nhầm" và "lẫn lớp" là các yếu tố chính giới hạn SER khác bộ dữ liệu (tr. 2).

### 2.2 Giải pháp (Hình 1, tr. 3; Algorithm 1, tr. 5)
1. **Đầu vào:** 40 hệ số MFCC (librosa). **Không dùng model pretrain SSL** (tr. 5).
2. **Backbone E:** 3 khối CNN 1D (kernel 3, 64 kênh, BN, ReLU, dropout 0,1, max-pool).
3. **Encoder cảm xúc E_e:** TCN gồm 5 khối residual (kernel 2, weight norm thay bằng batch norm). **Encoder bộ dữ liệu E_c:** Bi-LSTM 64 đơn vị ẩn (tr. 4, 6).
4. **Loss cơ bản:** cross-entropy cho cảm xúc, chỉ tính trên nguồn (Eq. 2); cross-entropy nhị phân "nguồn hay đích" cho đặc trưng bộ dữ liệu, tính trên cả hai bộ (Eq. 3).
5. **Contrastive tách đặc trưng (Eq. 4–5):**
   - Mỗi mini-batch tính 4 prototype: cảm xúc nguồn, cảm xúc đích, bộ dữ liệu nguồn, bộ dữ liệu đích. Mỗi prototype là trung bình đặc trưng sau projection head, rồi chuẩn hoá ℓ2.
   - Loss kéo prototype cảm xúc của nguồn và đích lại gần nhau, đồng thời đẩy chúng ra xa prototype bộ dữ liệu. Nhiệt độ τ_p = 0,1.
6. **Nhãn giả với ngưỡng thích nghi (Eq. 6–7):** ngưỡng τ_t là trung bình trượt (EMA) của độ tự tin trung bình trên đích. Ngưỡng bắt đầu ở 1/số lớp và tăng dần khi model tự tin hơn. Chỉ giữ mẫu đích có xác suất cao nhất ≥ τ_t.
7. **Căn chỉnh hai mức (Eq. 8–11):**
   - Mức lớp: supervised contrastive (SCL, τ_s = 0,1) trên tập gộp nguồn + đích có nhãn giả.
   - Mức bộ dữ liệu: MK-MMD giữa đặc trưng cảm xúc của nguồn và đích.
   - L_align = MK-MMD + α₁·SCL, với α₁ = 0,1.
8. **Tổng loss (Eq. 12):** L = L_emotion + L_corpus + L_align + L_decouple. Optimizer RAdam, lr 1e-3, batch 64, mỗi thí nghiệm chạy 3 lần (tr. 6).

## 3. Kết quả

- **Dữ liệu:** 6 bộ ở nhiều ngôn ngữ: CASIA (Trung), EMODB (Đức), EMOVO (Ý), IEMOCAP, RAVDESS, SAVEE (Anh), tạo thành **30 cặp nguồn → đích** (tr. 5–6).
- **Tác vụ:** không phân loại 4 cảm xúc. Nhãn được quy về **hai bài toán nhị phân** theo Geneva Emotion Wheel (Bảng 1, tr. 5):
  - **Arousal:** thấp = boredom, calm, neutral, sad; cao = anger, disgust, fear, happiness, surprise.
  - **Valence:** âm = anger, boredom, disgust, fear, sad; dương = calm, happiness, neutral, surprise.
- **Metric:** WAR (weighted average recall) và F1. Mô tả WAR ở tr. 6 không rõ (xem mục 8).
- **Baseline:** UDA chung (DANN, DAN, JAN, CDAN, BSP) và UDA cho SER (CLSTM, ADDI, DIFL, CAAM). Tất cả dùng cùng đầu vào và encoder (tr. 6).

**Bảng chính, trung bình 30 cặp (Bảng 2–3, tr. 6–7):**

| Phương pháp | Arousal WAR | Arousal F1 | Valence WAR | Valence F1 |
|---|---|---|---|---|
| Không thích nghi (Source Only) | 60,0 ± 0,5 | 62,5 ± 1,4 | 52,1 ± 0,0 | 29,4 ± 0,3 |
| DANN | 61,0 | 69,2 | 52,5 | 47,8 |
| CDAN | 66,8 | 75,9 | 55,3 | 56,0 |
| CAAM (tốt nhất trong baseline SER) | 68,3 | 76,2 | 53,7 | 54,7 |
| **Emo-DNA** | **74,3 ± 0,3** | **79,9 ± 0,4** | **58,6 ± 0,2** | **57,5 ± 0,2** |

**Ablation (Bảng 4, tr. 7):**

| Biến thể | Arousal WAR / F1 | Valence WAR / F1 |
|---|---|---|
| V1 Không thích nghi | 60,0 / 62,5 | 52,1 / 29,4 |
| V2 Bỏ cả tách đặc trưng lẫn căn chỉnh (chỉ thêm encoder bộ dữ liệu) | 60,6 / 66,0 | 54,1 / 49,7 |
| V3 Bỏ L_decouple | 71,5 / 77,7 | 56,8 / 55,8 |
| V4 Bỏ L_align | 64,4 / 69,8 | 56,4 / 56,8 |
| V5 Bỏ toàn bộ phần tách đặc trưng | 65,1 / 72,1 | 55,1 / 50,6 |
| **Đầy đủ** | **74,3 / 79,9** | **58,6 / 57,5** |

**Phân tích thêm:**
- **SCL ghép vào các UDA khác (Bảng 5, tr. 8):** giúp DANN, DAN và JAN, nhưng làm CDAN và BSP giảm ở arousal.
- **Nhãn giả (Bảng 6, tr. 8):**

  | Cách chọn nhãn giả | Arousal WAR | Valence WAR |
  |---|---|---|
  | Không dùng ngưỡng | 63,3 | 53,7 |
  | Ngưỡng cố định 0,9 | 67,5 | 55,5 |
  | Ngưỡng thích nghi | 74,3 | 58,5 |

  Ngưỡng cố định lại cho F1 valence cao hơn (58,3 so với 57,4).

**Cái gì work, cái gì không (tác giả nói):**
- Căn chỉnh mức bộ dữ liệu và mức lớp bổ sung cho nhau. Bỏ phần căn chỉnh (V4) thì arousal giảm gần 10 điểm.
- Tách đặc trưng giúp tránh căn chỉnh nhầm. Hình 3 (UMAP CASIA → EMODB) cho thấy bỏ phần tách thì các cụm cảm xúc vẫn bị trộn.
- Valence khó hơn arousal nhiều. Mọi phương pháp đều ở khoảng 52–59 WAR.

**Diễn giải của người đọc:** Valence của baseline không thích nghi có F1 rất thấp (29,4), cho thấy model gần như đoán một lớp. Vì vậy một phần mức tăng F1 valence đến từ việc model không còn đoán dồn một lớp nữa. Chênh lệch V3 (71,5) với bản đầy đủ (74,3) nhỏ hơn nhiều so với V4 (64,4), nên phần đóng góp lớn nhất là **căn chỉnh hai mức**, còn contrastive tách đặc trưng chỉ thêm khoảng 3 điểm.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Gọi tên rõ hai lỗi của UDA và thiết kế một thành phần riêng cho mỗi lỗi. Ablation tách bạch từng thành phần.
- Đánh giá rộng: 30 cặp nguồn → đích, 4 ngôn ngữ, có độ lệch chuẩn qua 3 lần chạy.
- Model nhỏ (CNN + TCN + Bi-LSTM trên MFCC), chạy được trên CPU. Có code và checkpoint.
- SCL dùng như module cắm thêm được cho UDA khác (Bảng 5).

**Nhược điểm**
- Chỉ làm arousal và valence **nhị phân**, không làm phân loại 4 hoặc 7 cảm xúc. Việc quy cảm xúc về chiều theo Geneva Emotion Wheel là "xấp xỉ thô" **(tác giả tự nêu, tr. 8)**.
- Không dùng model pretrain SSL (wav2vec2, HuBERT). Baseline "không thích nghi" chỉ là CNN-TCN trên MFCC, nên chưa biết mức tăng có còn khi đặc trưng đầu vào đã mạnh hơn **(nhận xét của người đọc)**.
- Không nói cách chọn checkpoint hay hyper-parameter khi đích không có nhãn. Nếu chọn theo kết quả test của đích thì số báo cáo sẽ lạc quan **(nhận xét của người đọc)**.
- Không có kiểm định thống kê giữa các phương pháp. Nhiều chênh lệch trong Bảng 5 chỉ khoảng 1 điểm **(nhận xét của người đọc)**.
- Định nghĩa WAR mơ hồ (xem mục 8) **(nhận xét của người đọc)**.

## 5. Take-away
- Khi chuyển sang bộ dữ liệu hoặc ngôn ngữ mới, **kéo phân bố toàn cục lại gần nhau là chưa đủ**. Phải tách thông tin bộ dữ liệu (ngôn ngữ, người nói, cách thu âm) ra khỏi thông tin cảm xúc trước.
- **Nhãn giả cần ngưỡng tăng dần.** Không có ngưỡng thì nhãn giả nhiễu làm model tệ hơn cả khi không dùng SCL (63,3 so với 64,8 arousal, Bảng 6).
- Arousal chuyển giao giữa ngôn ngữ dễ hơn valence nhiều.

## 6. Future work
- **Tác giả đề xuất:** thêm modality khác và giảm sai lệch khi quy nhãn cảm xúc về chiều (tr. 8).
- **Vấn đề mở (người đọc):** (1) Dùng Emo-DNA trên đặc trưng từ model pretrain thay cho MFCC. (2) Thích nghi sang ngôn ngữ có thanh điệu (bài chỉ có CASIA tiếng Trung, và tiếng Trung chỉ là đích trong 5/30 cặp). (3) Mở rộng sang phân loại nhiều lớp. (4) Có quy trình chọn model không dùng nhãn đích.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC được không?**
- **Chạy nguyên bản:** khả thi trên CPU vì model nhỏ và code có sẵn. Nguồn là các bộ tiếng Anh/Đức đã có trong EmoBox, đích là ViSEC bỏ nhãn. Đánh giá arousal nhị phân trên ViSEC: angry, happy = cao; neutral, sad = thấp. Đây đúng là chỗ ExHuBERT zero-shot sai nhiều nhất (đoán 61% câu là angry, arousal UA 0,579).
- **Phiên bản hợp với nhóm hơn:** thay MFCC bằng embedding ExHuBERT tầng giữa (đã trích sẵn ở script 14). Giữ phần tách đặc trưng và căn chỉnh hai mức. Kết quả so trực tiếp được với "trừ độ lệch" (center_global, arousal 0,614) và linear probe có nhãn (0,718).

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp cho SER tiếng Việt:**
1. **Thay "trừ độ lệch" bằng một phương pháp có cơ sở:** UDA kiểu Emo-DNA không dùng nhãn tiếng Việt. Đây là câu trả lời cho câu hỏi "có cách tổng quát hơn thay vì trừ không".
2. **Encoder "bộ dữ liệu" mở rộng thành encoder "người nói / vùng miền":** ViSEC có nhãn người nói và vùng miền. Nếu tách được đặc trưng giọng vùng miền khỏi đặc trưng cảm xúc thì có thể giảm khoảng cách giữa giọng Nam (0,555) với Bắc/Trung.
3. **Nhãn giả với ngưỡng thích nghi** áp dụng được cho phần dữ liệu tiếng Việt không nhãn (ví dụ dữ liệu VLSP), cho bước self-training.

## 8. Ghi chú độ tin cậy
- **Định nghĩa WAR (tr. 6):** bài viết "WAR uses the class probabilities to balance the recall metric of different classes". Có thể hiểu là recall có trọng số theo tần suất lớp (tức accuracy) hoặc ngược lại. Chưa rõ WAR ở đây tương đương UA hay WA, nên **không so trực tiếp với UA của nhóm**.
- **Mâu thuẫn nhỏ:** Bảng 6 ghi valence của "ngưỡng thích nghi" là 58,5 ± 0,2, trong khi Bảng 2–4 ghi 58,6 ± 0,2.
- Số liệu lấy từ bản arXiv v1 (04/08/2023), chưa đối chiếu với bản ACM DL.
- Repo nói có 30 checkpoint cho mỗi tác vụ (arousal, valence), nhưng phần Releases trên GitHub trống. Chưa thử tải về.
