# PCM: Pitch Contour Model with Transformer Cross-Attention for SER (Interspeech 2025, A)

- **Paper:** Minji Ryu, Ji-Hyeon Hur, Sung Heuk Kim, Gahgene Gweon (Seoul National University). Interspeech 2025, tr. 4353–4357, [doi:10.21437/Interspeech.2025-1233](https://doi.org/10.21437/interspeech.2025-1233). PDF: https://www.isca-archive.org/interspeech_2025/ryu25_interspeech.pdf. Code: https://github.com/snucclab/PCM (4★, có config cho tiếng Anh và tiếng Hàn).
- **Một câu tóm tắt:** PCM trích đường cao độ (pitch contour) bằng Praat, nhúng qua lớp tuyến tính rồi dùng làm **query** của cross-attention trên đặc trưng wav2vec2 (đóng băng). Cách này cho CCC valence tốt nhất trên MSP-Podcast v1.11 (0,627) và IEMOCAP (0,646). Bài còn cho thấy cách nhúng cao độ tốt nhất phụ thuộc vào việc model pretrain có cùng ngôn ngữ với dữ liệu fine-tune hay không.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** SER theo chiều (valence, arousal, dominance) với model pretrain kiểu Transformer (tr. 1).

**Gap.** Các tầng cao của wav2vec2 và HuBERT mang ngữ cảnh tốt nhưng **làm mờ thông tin âm học, nhất là cao độ** (tr. 1, trích [6]). Tâm lý học tiếng nói cho thấy hình dạng đường cao độ quan trọng hơn giá trị tuyệt đối. Bài trước (Thanh et al., ICASSP 2024, chính là bài gốc ViSEC) nhúng cao độ bằng CNN, vốn chỉ nhìn từng đoạn cục bộ nên có thể làm méo hình dạng chung của đường cao độ (tr. 1).

**Giải pháp.** Nhúng **toàn bộ đường cao độ** bằng lớp tuyến tính để giữ hình dạng tổng thể. Kết quả nhúng làm query trong cross-attention, còn đặc trưng wav2vec2 làm key và value (tr. 2).

## 2. Deep dive

### 2.1 Research gap
- Wagner et al. (TPAMI 2023) đã nâng mạnh CCC valence bằng Transformer, nhưng không đưa cao độ vào một cách tường minh (tr. 2).
- Thanh et al. [8] cho thấy cao độ đặc biệt quan trọng với ngôn ngữ có thanh điệu (Trung, Thái, Việt). PCM kiểm tra xem điều đó có đúng với ngôn ngữ **không** thanh điệu (Anh, Hàn) không (tr. 2).

### 2.2 Giải pháp (Hình 1, tr. 2)
1. **(a) Model pretrain:** `wav2vec2-large-robust`, **đóng băng**. Đầu ra Transformer là K, V ∈ R^{seq_len×d} (Eq. 1).
2. **(b) Khối xử lý đường cao độ:**
   - trích cao độ bằng Parselmouth (Praat);
   - chuẩn hoá z-score (tuỳ biến thể) để bớt khác biệt giữa người nói và ngôn ngữ;
   - nhúng hai bước: P′ = W_align·P đưa vector cao độ dài seq_len thành vector d chiều (Eq. 2), rồi Q = W_enc·P′ + b_enc (Eq. 3).
3. **(c) Cross-attention:** Z = softmax(QKᵀ/√d_k)·V (Eq. 4). Cao độ "chọn" phần nào của đặc trưng tiếng nói cần chú ý, mà không đổi cấu trúc của đặc trưng đó.
4. **(d) Hồi quy tuyến tính** từ Z ∈ R^{1×d} ra 3 điểm V-A-D.
5. **Các biến thể (mục 3.2):**
   - **BM:** không có cao độ, chỉ gồm (a) và (d).
   - **PCM-le-norm:** nhúng tuyến tính, có z-score. Đây là model chính.
   - **PCM-le-noNorm:** nhúng tuyến tính, không z-score.
   - **PCM-cnn:** nhúng cao độ bằng CNN.
6. **Huấn luyện (tr. 3):**
   - batch 1, AdamW, lr 1e-5, loss MSE;
   - số epoch: 500 với IEMOCAP, 100 với MVD, 10 với MSP-Podcast;
   - các model khởi tạo từ cùng tham số ngẫu nhiên.

## 3. Kết quả

- **Dữ liệu (Bảng 1, tr. 3):**

  | Bộ dữ liệu | Ngôn ngữ | Train / Val / Test | Cách chia |
  |---|---|---|---|
  | MSP-Podcast v1.11 | Anh | 84.030 / 19.815 / 30.647 | Chia sẵn, theo người nói |
  | IEMOCAP | Anh | 5.766 / 2.103 / 2.170 | Session 1–3 / 4 / 5, theo người nói |
  | MVD | Hàn | 8.000 / 1.000 / 1.000 | Lấy mẫu 10.000 câu, cân bằng theo 4 khoảng điểm. Không nói có chia theo người nói không |

- **Metric:** CCC cho từng chiều V, A, D và trung bình.
- **Đặc điểm cao độ:** Bảng 1 còn báo chênh lệch độ lệch chuẩn cao độ giữa nhóm điểm cao và nhóm điểm thấp. Ví dụ với valence: MSP-Podcast 4,56; IEMOCAP 16,74; MVD 16,01.

**Bảng chính (Bảng 2, tr. 4):**

| Model | MSP-Podcast V / A / D / avg | IEMOCAP V / A / D / avg |
|---|---|---|
| Baseline tốt nhất của bài | Goncalves.a: 0,607 / 0,567 / 0,424 / 0,533 | Srinivasan.a: 0,582 / 0,667 / 0,545 / 0,598 |
| BM (không cao độ) | 0,575 / 0,581 / 0,506 / 0,564 | 0,635 / 0,673 / 0,512 / 0,610 |
| PCM-le-noNorm | **0,627** / 0,581 / 0,506 / **0,571** | 0,640 / 0,740 / **0,557** / **0,646** |
| PCM-le-norm | 0,561 / 0,588 / 0,507 / 0,552 | **0,646** / **0,744** / 0,546 / 0,645 |
| PCM-cnn | 0,512 / **0,621** / **0,536** / 0,556 | 0,563 / 0,709 / 0,507 / 0,593 |

**Tiếng Hàn MVD (CCC V / A / avg):**

| Model | Model pretrain tiếng Anh | Model pretrain tiếng Hàn (`wav2vec2-large-xlsr-korean`) |
|---|---|---|
| BM | 0,508 / 0,499 / 0,504 | 0,562 / 0,477 / 0,520 |
| PCM-le-noNorm | 0,538 / 0,501 / 0,535 | 0,579 / 0,503 / 0,541 |
| PCM-le-norm | 0,560 / 0,509 / 0,520 | **0,594 / 0,512 / 0,553** |
| PCM-cnn | **0,591 / 0,518 / 0,555** | 0,569 / 0,501 / 0,535 |

**Cái gì work, cái gì không (tác giả nói):**
- Thêm cao độ giúp ở mọi bộ dữ liệu so với BM: IEMOCAP avg 0,610 → 0,646; MSP 0,564 → 0,571; MVD 0,504 → 0,555 (tr. 3–4).
- **Chuẩn hoá z-score không phải lúc nào cũng tốt.** MSP-Podcast có cao độ ít thay đổi theo valence, nên chuẩn hoá làm mất thông tin (0,552 so với 0,571). Với IEMOCAP thì gần như không khác (tr. 4).
- **Lệch ngôn ngữ đổi cách nhúng tốt nhất.** Model pretrain tiếng Anh chạy trên tiếng Hàn thì CNN tốt hơn tuyến tính. Model pretrain tiếng Hàn thì tuyến tính tốt hơn. Tác giả liên hệ với việc người học ngoại ngữ khó nghe được ngữ điệu tổng thể nên dựa vào biến thiên cục bộ, và lưu ý Thanh et al. [8] cũng thấy CNN tốt cho tiếng Trung/Thái/Việt với model pretrain tiếng Anh (tr. 4).

**Diễn giải của người đọc:** Mức tăng so với BM không đều: lớn ở IEMOCAP và MVD, nhỏ ở MSP-Podcast. Biến thể tốt nhất cũng đổi theo từng bộ dữ liệu, và bài không có độ lệch chuẩn hay chạy nhiều seed. Vì vậy nhiều chênh lệch 0,01–0,02 CCC chưa chắc có ý nghĩa.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Ý tưởng đơn giản, dễ cắm vào bất kỳ model pretrain nào: chỉ thêm một khối cao độ và một tầng cross-attention, model pretrain giữ nguyên đóng băng.
- Có thí nghiệm về lệch ngôn ngữ giữa lúc pretrain và lúc fine-tune (Anh → Hàn so với Hàn → Hàn). Ít bài SER làm điều này.
- IEMOCAP và MSP-Podcast chia theo người nói. Có code công khai kèm config cho hai ngôn ngữ.

**Nhược điểm**
- Chỉ chạy 1 lần, không có độ lệch chuẩn hay kiểm định. Biến thể tốt nhất đổi theo từng bộ dữ liệu, nên khó nói một cấu hình là tốt nhất **(nhận xét của người đọc)**.
- Chỉ thử ngôn ngữ không thanh điệu (Anh, Hàn) **(tác giả tự nêu phạm vi, tr. 4)**.
- Chi phí huấn luyện lạ: batch 1, IEMOCAP chạy 500 epoch. Bài không nói cách chọn epoch **(nhận xét của người đọc)**.
- Eq. 2 nhân vector cao độ dài seq_len với W_align để ra d chiều, tức chiều dài phải cố định (cắt hoặc pad). Bài không nói rõ cách xử lý câu dài ngắn khác nhau, cũng như cao độ ở đoạn không có tiếng **(nhận xét của người đọc)**.
- MVD chỉ lấy mẫu 10.000 câu và không nói có chia theo người nói không **(nhận xét của người đọc)**.

## 5. Take-away
- **Model pretrain đóng băng vẫn thiếu thông tin cao độ ở tầng cao.** Đưa cao độ vào qua cross-attention tăng CCC valence và arousal mà không cần fine-tune backbone.
- **Chuẩn hoá cao độ nên coi là một tham số cần thử**, không mặc định bật. Hiệu quả phụ thuộc vào việc cao độ thay đổi theo cảm xúc nhiều hay ít trong bộ dữ liệu.
- **Lệch ngôn ngữ giữa lúc pretrain và lúc fine-tune quyết định cách nhúng cao độ.** Model nước ngoài chạy trên ngôn ngữ mới thì nên dùng CNN (đặc trưng cục bộ); model cùng ngôn ngữ thì dùng tuyến tính (hình dạng tổng thể).

## 6. Future work
- **Tác giả đề xuất:** chạy PCM trên nhiều ngôn ngữ hơn để hiểu biểu diễn cao độ giữa các ngôn ngữ (tr. 4).
- **Vấn đề mở (người đọc):** (1) Ngôn ngữ có thanh điệu, nơi cao độ vừa mang nghĩa từ vựng vừa mang cảm xúc. Đường cao độ thô sẽ lẫn cả hai. (2) Tách phần cao độ do thanh điệu khỏi phần do cảm xúc trước khi đưa vào query. (3) Dùng PCM cho phân loại cảm xúc, không chỉ hồi quy theo chiều.

## 7. Liên hệ với đồ án của nhóm

**(a) Chạy hoặc tái sử dụng trên ViSEC được không?**
- **Có, và là hướng nên làm trước.** Thay wav2vec2 bằng ExHuBERT đóng băng (hoặc đang fine-tune), đổi đầu hồi quy V-A-D thành đầu phân loại 4 lớp. Cao độ trích bằng Parselmouth trên ViSEC (5.280 câu) mất vài phút trên CPU. Phần train chạy trên Kaggle như script 17.
- **Dự đoán từ bài:** ExHuBERT là model pretrain tiếng Anh chạy trên tiếng Việt, tức tình huống "lệch ngôn ngữ", nên **PCM-cnn** có thể tốt hơn nhúng tuyến tính. Bài gốc ViSEC (Pitch-fusion, nhánh cao độ CNN) cũng đi theo hướng này và tăng UA từ 61,7 lên 72,7.
- Nên chạy cả 4 biến thể (BM, tuyến tính có/không z-score, CNN), trên cả hai cách chia: theo người nói và theo câu. Đây là một ablation hoàn chỉnh cho phần 30% của rubric.

**(b) Ý tưởng có thể thành cải tiến hoặc đóng góp cho SER tiếng Việt:**
1. **Chuẩn hoá cao độ theo thanh điệu (D4 trong `gaps_and_contributions.md`):** thay z-score theo câu bằng chuẩn hoá theo người nói hoặc theo vùng miền. Hướng xa hơn là trừ đi đường cao độ "chuẩn" của từng thanh trước khi nhúng. Đây là phần PCM chưa làm cho ngôn ngữ có thanh điệu.
2. **Kiểm tra giả thuyết "lệch ngôn ngữ thì nên dùng CNN" trên tiếng Việt:** so ExHuBERT (tiếng Anh) với wav2vec2-base-vi (tiếng Việt), mỗi model chạy cả hai cách nhúng. Đây là bản lặp lại kết quả MVD của PCM trên một ngôn ngữ có thanh điệu.
3. **Kết hợp với phân tích vùng miền:** đo chênh lệch độ lệch chuẩn cao độ giữa các cảm xúc theo từng vùng (giống Bảng 1). Nếu giọng Nam có cao độ ít thay đổi theo cảm xúc hơn thì giải thích được vì sao UA giọng Nam thấp nhất.

## 8. Ghi chú độ tin cậy
- Đã đọc toàn văn PDF từ ISCA Archive (5 trang).
- **Eq. 2–3 mơ hồ về kích thước:** P ∈ R^{seq_len×1} nhưng P′ ∈ R^{d×1}, nghĩa là W_align ∈ R^{d×seq_len} và chiều dài đầu vào phải cố định. Cần xem code để biết họ pad hay cắt.
- Hình 1 vẽ khối "Dimensional alignment" trước "Linear layer", tương ứng W_align và W_enc.
- Kết quả CNN có tốt cho tiếng Trung/Thái/Việt hay không là tác giả **trích lại** từ Thanh et al. [8], PCM không tự kiểm chứng.
- README của repo tự nhận code "có cả nhánh thử nghiệm và ablation, chưa gọn gàng". Chưa chạy thử.
