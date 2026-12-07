# Kế hoạch đổi sang paper đề xuất phương pháp (bản 1, 07/12/2026, chờ duyệt)

Người dùng chọn ngày 07/12: paper phải đề xuất phương pháp, không chỉ kiểm chứng. File này gồm các bài liên quan, phương pháp, các đối chứng, quy tắc kết luận chốt trước, bước chạy thử và chi phí. **Chưa tốn GPU, chưa sửa code.**

## 1. Bài liên quan (agent tra cứu 07/12; mình chưa đọc toàn văn từng bài)

**Đã có, reviewer sẽ nói "không mới":**
- Ghép nhiều encoder SSL cho SER:
  - Atmaja & Sasou 2022/2023;
  - PARROT, HYFuse (Interspeech 2025);
  - Chetia Phukan et al. 2024 (arXiv:2409.14221);
  - các đội đầu cuộc thi SER Interspeech 2025 (MEDUSA, arXiv:2506.09556), ghép 5 model trở lên.
- Không bài nào trong số đó có đối chứng ghép cùng encoder khác seed.
- Học tương quan âm và train chung cả bộ ghép:
  - Liu & Yao 1999;
  - Brown et al. 2005;
  - Webb et al. 2020;
  - Buschjäger et al. 2020.
- **Train chung bộ ghép thường thất bại với model lớn:**
  - Jeffares et al., NeurIPS 2023 (arXiv:2301.11323): các model "thông đồng" (learner collusion), chỉ giả khác nhau trên tập train.
  - Abe et al., TMLR 2024 (arXiv:2302.00704): ép đa dạng làm hại các bộ ghép dung lượng lớn.
  - Kết quả này khớp với ViSEC: bất đồng 34% nhưng không thành mức tăng.
- Chưng cất bộ ghép vào một model:
  - Huang et al., ICASSP 2023;
  - Bijoy et al., Interspeech 2025 (SER đa ngôn ngữ).
  - Vì vậy hướng dự phòng chưng cất chỉ là cải tiến nhỏ.

**Chưa thấy ai làm:**
- Train một encoder SSL để **bổ sung cho một encoder SSL khác loại** trong SER.
- Kiểm xem tính khác loại có thật sự cần không, bằng đối chứng cùng cỡ: cùng cách train nhưng thay "encoder khác loại" bằng "lần chạy khác của cùng encoder".

**Hệ quả cho thiết kế:**
- **Bỏ hướng train chung hai encoder trong cùng một mạng.** Hướng này dễ bị thông đồng, ExHuBERT-large cộng wav2vec2 khó vừa một T4, và tốn gấp 2–3 lần.
- **Chọn hướng tuần tự kiểu boosting:** A đóng băng, B học phần A còn sai.
- Để tránh việc A đã thuộc tập train, tín hiệu của A trên tập train phải là **dự đoán ngoài fold**.

**Cảnh báo trích dẫn:** agent không tìm thấy hai bài đang trích trong draft, [4] "Wang et al. 2022" (arXiv:2211.08237) và [6] "Wu et al. 2023, APSIPA". Phải kiểm lại trước khi dùng.

## 2. Phương pháp đề xuất: train bổ sung theo dự đoán ngoài fold (tên tạm: OOF-residual training)

**Ký hiệu:**
- A = ExHuBERT (masked_mean, 4 epoch), đóng băng, không train lại.
- B = wav2vec2-base: tiếng Việt cho ViSEC, tiếng Anh cho THAI-SER.

**Cách làm, cho fold ngoài k:**
1. **Tín hiệu của A trên tập train** (các câu thuộc fold j ≠ k): lấy log-xác suất ngoài fold z_A(x) từ các file dự đoán A đã có (`exhubert_finetune_pool_masked_mean_last[_seed s]_preds.csv`). Mỗi câu được dự đoán bởi model A_j không train trên câu đó. Không tốn GPU cho A.
2. **Train B trên phần dư của A:**
   - loss = CE(softmax(z_B(x) + α·z_A(x)), y), có trọng số lớp như hiện tại;
   - α = 1 là mặc định;
   - z_A là hằng số theo câu, B nhận đoạn cắt 3 s ngẫu nhiên như cũ.
   - Gradient chỉ lớn ở những câu A sai hoặc chưa chắc, nên B dồn sức vào đó.
3. **Suy luận trên fold k:** z_B(x) + α·z_A^k(x), trong đó z_A^k là dự đoán của A_k, model không train trên fold k. Lúc train và lúc test, z_A đều là dự đoán ngoài mẫu, nên cùng phân phối.
4. **Biến thể kiểu JTT (Just Train Twice):** không cộng logit mà nhân trọng số từng câu với (1 − p_A(y|x))^γ, rồi ghép A và B bằng trung bình xác suất như cũ.

**Giới hạn cần khai trong paper:** cách lấy ngoài fold này không lồng nhau. A_j (j ≠ k) đã thấy fold k khi train. Câu của fold k không trực tiếp vào tập train của B, nhưng chất lượng A_j có chịu ảnh hưởng của fold k. Có hai cách xử lý:
- Ghi rõ là ảnh hưởng gián tiếp.
- Nếu còn quota, chạy bản lồng nhau cho một seed ViSEC để kiểm. Bản này cần train A 20 lần, khoảng 25 giờ GPU.

## 3. Các hệ thống so sánh (mỗi seed, cùng fold, cùng cách tính UA gộp)

| Ký hiệu | Hệ thống | Có sẵn? |
|---|---|---|
| A, B | Từng encoder train riêng | có (ViSEC 5 seed, THAI-SER 3 seed) |
| A⊕B | Trung bình xác suất, train riêng (cách thông thường) | có |
| B⊕B, A⊕A | Ghép hai seed cùng encoder (đối chứng cùng cỡ) | có |
| **A→B** | **Phương pháp: B train trên phần dư ngoài fold của A** | cần chạy |
| **B→B** | **Đối chứng then chốt:** B train trên phần dư ngoài fold của *một seed B khác*; cùng cách train, cùng số model, nhưng không khác loại | cần chạy |
| A→B (JTT) | Biến thể trọng số, nếu bước chạy thử chọn | tuỳ |

**Ba câu hỏi, tương ứng ba phép so:**
1. **Phương pháp có giúp không?** So A→B với A⊕B: cùng hai encoder, cùng số tham số.
2. **Có hơn bản ghép cùng cỡ không?** So A→B với B⊕B.
3. **Có phải nhờ hai encoder khác loại không?** So A→B với B→B: cùng cách train, cùng số model. Đây là chỗ mới so với các bài đã có.

## 4. Quy tắc kết luận (chốt trước khi chạy thật)

- **Nhất quán:** chênh lệch dương ở mọi seed. Với ViSEC, xét trên 3 góc nhìn: toàn bộ, bỏ speaker 0, fold 0/2/3/4.
- **Bootstrap:** theo người nói, KTC 95% (1.000 lần, `default_rng(0)`, mọi hệ thống chung một mẫu). Cận dưới trên toàn bộ dữ liệu phải lớn hơn 0.
- **Áp dụng:** viết "phương pháp hơn X" chỉ khi đạt cả hai điều trên, xét riêng từng câu hỏi 1–3 và riêng từng bộ dữ liệu. Không đạt thì viết "không phân biệt được".
- **Số seed:**
  - ViSEC: seed 42, 1, 2 ở vòng đầu; thêm 3, 4 nếu kịp.
  - THAI-SER: seed 42, 1, 2.
  - Seed của B→B: B seed s học phần dư của B seed s+1, theo vòng (42←1, 1←2, 2←42).
- **Kết quả âm vẫn là kết quả:**
  - Nếu câu 1 đạt mà câu 3 không đạt, paper nói "lợi ích đến từ cách train, không từ việc dùng encoder khác loại". Phát hiện này vẫn mới.
  - Nếu câu 1 không đạt, quay về khung kiểm chứng hiện tại, thêm phương pháp này vào danh sách các cách đã thử.

## 5. Chạy thử trước (sửa 07/12: không chọn cấu hình bằng dữ liệu)

**Cấu hình chính chốt trước, không chọn qua chạy thử:** MODE=resid, α = 1. Đây là dạng boosting chuẩn: cộng logit, không có tham số tự chọn.
- Lý do không chọn bằng dữ liệu: tập validation của fold 1, seed 42 chỉ có 295 câu (16 người nói). Sai số chuẩn của UA trên đó khoảng ±0,025, lớn hơn mức tăng đang tìm (khoảng 0,01). Chọn giữa 3 cấu hình trên tập này gần như là chọn theo nhiễu, và làm tăng số lối rẽ phân tích.
- JTT (γ = 1) chỉ chạy nếu còn quota, báo cáo là biến thể phụ. Không dùng nó để thay cấu hình chính khi cấu hình chính thất bại.

**Chạy thử chỉ để kiểm, không để chọn:** ViSEC, seed 42, fold 1, SCORE=val. Hai lượt: B thường (ALPHA=0) và A→B (α = 1), khoảng 1 giờ T4. Đạt nếu cả hai điều sau đúng:
- loss hữu hạn và giảm qua các epoch;
- UA của B, phần z_B tách ra trên validation, không sụp về mức đoán (> 0,35), và UA validation của bản ghép A→B không thấp hơn A⊕B thường quá 0,05.
Không đạt thì dừng tìm lỗi, chưa chạy thật.

**Đã kiểm trên CPU (07/12, LIMIT=40, 1 epoch):**
- Script 53 với ALPHA=0 cho đúng loss và UA như script 19 (1,398 / 0,250).
- JTT với GAMMA=0 cho đúng loss thường (1,398).
- Hai chế độ resid và jtt, đối tác ExHuBERT hoặc wav2vec2 seed khác, và SCORE=val đều chạy được.
- File đối tác thiếu dự đoán ngoài fold thì script dừng ngay trước khi train.

**THAI-SER, vấn đề cần giải trước khi chạy:** theo cách chia tách tình huống, 3.640 câu ứng tác không thuộc tập test của fold nào. Vì vậy chúng không có dự đoán ngoài fold của A trong các file hiện có.
- Câu ứng tác thuộc session nhóm s, phần tình huống c chỉ nằm ngoài tập train của fold s và fold c. Model A_s và A_c chưa thấy câu đó, nên dự đoán được ngoài mẫu.
- Nhưng checkpoint THAI-SER không được lưu, nên phải chạy lại ExHuBERT có lưu trọng số (SAVE_FOLDS), khoảng 6 giờ mỗi seed.
- Quyết định sau khi có kết quả ViSEC.

## 6. Chi phí và lịch

| Việc | GPU (T4) |
|---|---|
| Chạy thử, mục 5 | ~1 giờ |
| ViSEC: A→B và B→B × 3 seed × 5 fold (wav2vec2-base, ~9 epoch) | ~20–25 giờ |
| THAI-SER: A→B và B→B × 3 seed × 5 fold (+ chạy lại ExHuBERT có lưu checkpoint để lấy dự đoán ngoài fold cho câu ứng tác, mục 5) | ~35 + 18 giờ |
| (tuỳ) ViSEC seed 3, 4; bản ngoài fold lồng nhau 1 seed | ~15 + 25 giờ |

Tổng phần bắt buộc khoảng 60 giờ, tức khoảng 1 tuần với 2 tài khoản.

| Thời gian | Việc |
|---|---|
| 07–10/12 | Viết code (script 53 + hook loss trong `finetune_common.py`), kiểm trên CPU, chạy thử nhỏ |
| 11–13/12 | Chạy thử fold 1, chốt cấu hình |
| 14–24/12 | Chạy thật ViSEC + THAI-SER |
| 25–31/12 | Phân tích theo mục 4 |
| 01/01–09/02 | Viết lại paper theo kết quả, review, LaTeX, nộp |

## 7. Rủi ro

- **Phương pháp có thể không hơn A⊕B:** 5 cách ghép đã thử đều không hơn. Ước khả năng có kết quả dương khoảng 30–40%. Mục 4 đã định trước cách viết cho cả hai trường hợp.
- **THAI-SER gần trần** (UA khoảng 0,92), nên khó thấy mức tăng. ViSEC (UA khoảng 0,60) là bộ chính.
- **A và B không cùng cỡ:** A khoảng 300M tham số, B khoảng 95M, nên B→B nhỏ hơn A→B. Paper phải ghi số tham số. Phép so chính (câu 1) có cùng tham số.
