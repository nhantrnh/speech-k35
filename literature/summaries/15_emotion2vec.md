# emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation (Findings of ACL 2024)

- **Paper:** Ziyang Ma, Zhisheng Zheng, Jiaxin Ye, Jinchao Li, Zhifu Gao, Shiliang Zhang, Xie Chen (SJTU, Fudan, CUHK, Alibaba). Findings of ACL 2024, tr. 15747–15760, [ACL Anthology](https://aclanthology.org/2024.findings-acl.931/). arXiv: https://arxiv.org/abs/2312.15185. Code, checkpoint, đặc trưng trích sẵn: https://github.com/ddlBoJack/emotion2vec.
- **Venue:** Findings of ACL không có hạng CORE riêng. ACL (bản chính) là A\*. Một phân tích trích dẫn của [KInIT](https://kinit.sk/sk/?p=33704) cho thấy bài ở Findings được trích dẫn ngang các venue thấp hơn một bậc, tức khoảng hạng A. **Nhóm ghi rõ điều này, không tự gán hạng A\*.**
- **Một câu tóm tắt:** emotion2vec là model tự học biểu diễn cỡ base (94M), pretrain tiếp từ data2vec 2.0 trên 262 giờ giọng nói cảm xúc tiếng Anh **không nhãn**. Model kết hợp loss mức khung (frame) và loss mức câu, theo kiểu chưng cất trực tuyến thầy–trò. Chỉ cần thêm lớp tuyến tính, model đã vượt mọi model tự học biểu diễn cùng cỡ và lớn hơn trên IEMOCAP. Đây là model nền mặc định của nhiều bài SER sau đó, kể cả EmoBox, CARE và ExHuBERT ở phần so sánh.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Cần một biểu diễn giọng nói chung cho mọi tác vụ cảm xúc, dùng được khi chỉ thêm một lớp nhẹ, không cần fine-tune model lớn (tr. 1).

**Gap.**
- Các model tự học biểu diễn (wav2vec 2.0, HuBERT, WavLM) được pretrain trên giọng đọc trung tính, nên không hoàn toàn hợp với cảm xúc.
- Fine-tune thì tốn kém, và kết luận phụ thuộc vào từng bộ dữ liệu.
- Vesper (model riêng cho cảm xúc) chỉ được thiết kế cho SER, chưa chứng minh dùng được cho nhiều tác vụ (tr. 1).

**Giải pháp.** Pretrain tiếp trên dữ liệu cảm xúc không nhãn, với hai mục tiêu cùng lúc:
- **mức câu**: học cảm xúc chung của cả câu;
- **mức khung**: học chi tiết theo thời gian.

Cách học là chưng cất trực tuyến: model "thầy" là trung bình trượt (EMA) của model "trò" (tr. 2–3).

## 2. Deep dive

### 2.1 Research gap
- Có hai loại mục tiêu tự học: mục tiêu ngoại tuyến (HuBERT, WavLM dùng K-means) và mục tiêu trực tuyến (data2vec). data2vec chỉ có loss mức khung, còn CA-DINO chỉ có loss mức câu. emotion2vec ghép cả hai (tr. 2).

### 2.2 Giải pháp (Hình 1, tr. 3)
1. **Thầy và trò** có cùng kiến trúc: CNN 7 lớp trích đặc trưng (50 Hz) + 12 tầng Transformer (768 chiều). Thầy nhận đầu vào nguyên vẹn; mục tiêu là **trung bình 8 tầng trên cùng** của thầy (Eq. 3). Trò nhận đầu vào bị che (mỗi khung có xác suất 0,5 làm điểm bắt đầu, che 5 khung liên tiếp), cộng thêm token câu học được (Eq. 4).
2. **Loss mức câu** (Eq. 5–7): MSE giữa trung bình theo thời gian của thầy và của token câu. Có ba cách tạo token câu: một token, một cụm token (chunk), hoặc trung bình toàn bộ khung. Dùng cụm token.
3. **Loss mức khung** (Eq. 8): MSE trên các khung bị che, giống mô hình ngôn ngữ che từ.
4. **Tổng loss** L = L_khung + α·L_câu, với α = 1. Thầy cập nhật bằng EMA, τ tăng tuyến tính từ 0,999 lên 0,99999 (Eq. 9–10).
5. **Khởi tạo** từ data2vec 2.0 (LibriSpeech 960 giờ). **Dữ liệu pretrain** 262 giờ tiếng Anh: IEMOCAP, MELD, MEAD, CMU-MOSEI, MSP-Podcast. 100 epoch trên 4 GPU A10, mỗi epoch khoảng 37 phút (tr. 3–4).
6. **Cách đánh giá:** model đóng băng, phía sau là 2 lớp tuyến tính (hidden 256) theo chuẩn SUPERB.

## 3. Kết quả

- **IEMOCAP 4 lớp** (gộp excited vào happy, Bảng 2): leave-one-session-out 5 fold, validation là 20% tập train.

| Model (đóng băng + tuyến tính) | Tham số | WA |
|---|---|---|
| WavLM-base / data2vec 2.0 | ~94M | 65,94 / 68,58 |
| WavLM-large | 317M | 70,03 |
| Vesper-12 | 164M | 70,70 |
| DST (model chuyên SER, 22,78M tham số phía sau) | — | 71,80 |
| **emotion2vec** | 94M | **71,79** (UA 72,69, Bảng 8) |
| emotion2vec\* (dùng chung fold cho validation và test) | 94M | 74,48 |
| emotion2vec (leave-one-speaker-out 10 fold) | 94M | 72,94 (\*: 77,64) |

- **Tiếng Anh khác** (Bảng 3, UA): MELD 28,03; RAVDESS 82,86; SAVEE 82,30. data2vec 2.0 lần lượt là 26,10 / 80,80 / 82,94.
- **9 ngôn ngữ khác** (Bảng 4, UA). emotion2vec vượt data2vec 2.0 ở cả 9 bộ, nhưng **thường chỉ 1–4 điểm**:

| Bộ | Ngôn ngữ | emotion2vec | data2vec 2.0 |
|---|---|---|---|
| EmoDB | Đức | 84,85 | 83,07 |
| EMOVO | Ý | 62,97 | 61,27 |
| M3ED | Quan Thoại | 26,98 | 24,12 |
| CaFE | Pháp | 75,26 | 72,98 |
| ShEMO | Ba Tư | 66,04 | 62,03 |

- **Tác vụ khác:** cảm xúc trong bài hát, dự đoán cảm xúc trong hội thoại, sentiment. Đều tốt hơn các model tự học biểu diễn (Bảng 5–7).

**Ablation (Bảng 8–11, IEMOCAP, UA):**

| Thay đổi | UA |
|---|---|
| Khởi tạo ngẫu nhiên | 62,71 |
| Khởi tạo từ data2vec | 70,93 |
| Khởi tạo từ data2vec 2.0 | 72,69 |
| Chỉ loss mức câu | **25,0** (không học được) |
| Chỉ loss mức khung | 71,61 |
| Cả hai loss | 72,69 |
| Cách tạo token câu: một token / cụm token / trung bình khung | 71,07 / **72,69** / 71,52 |
| α = 0 / 0,1 / 1 / 10 | 71,61 / 72,16 / 72,84 / 71,37 |

**Cái gì work, cái gì không (tác giả nói):**
- Khởi tạo từ model đã pretrain là bắt buộc: ngẫu nhiên thì giảm khoảng 10 điểm.
- Loss mức khung là chính. Loss mức câu thêm khoảng 1 điểm, và dùng riêng thì không học được.

**Diễn giải của người đọc:** Phần lớn sức mạnh đến từ **(1) khởi tạo data2vec 2.0 và (2) pretrain tiếp trên dữ liệu cảm xúc** với loss mức khung. Đóng góp riêng của ý tưởng mới (loss mức câu) chỉ khoảng +1,1 UA, chạy 1 lần.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Gọn, rẻ khi dùng: 94M tham số, đóng băng, chỉ train lớp tuyến tính. Có checkpoint và đặc trưng trích sẵn.
- Đánh giá rộng: 13 bộ dữ liệu, 10 ngôn ngữ, 4 loại tác vụ.
- Ablation rõ cho khởi tạo, loss và trọng số.

**Nhược điểm**
- **IEMOCAP và MELD có trong dữ liệu pretrain** (Bảng 1), tuy không có nhãn. Kết quả chính trên IEMOCAP vì vậy có lợi thế trong miền so với các model so sánh **(nhận xét của người đọc)**.
- **Các số có dấu \*** dùng cùng một fold cho validation và test, tức chọn model theo tập test. Tác giả nói làm vậy "để so công bằng với các bài khác cũng làm thế". Đây là số lạc quan, không nên trích làm kết quả chính **(nhận xét của người đọc)**.
- **9 bộ ngôn ngữ khác, RAVDESS và SAVEE được chia ngẫu nhiên theo câu** (10 fold, 80/10/10, tr. 4). Không chia theo người nói, nên cùng người nói có ở cả train và test. Trên ViSEC, cách chia này làm số cao hơn khoảng 10 điểm **(nhận xét của người đọc)**.
- Chỉ pretrain trên tiếng Anh; ngôn ngữ thanh điệu duy nhất được thử là Quan Thoại (M3ED, UA 26,98) **(nhận xét của người đọc)**.
- Chạy 1 lần, không có độ lệch chuẩn; mức hơn data2vec 2.0 ở nhiều bộ chỉ 1–2 điểm **(nhận xét của người đọc)**.

## 5. Take-away
- **Pretrain tiếp trên giọng nói cảm xúc không nhãn** là cách rẻ để có biểu diễn tốt cho SER. Không cần nhãn, chỉ cần dữ liệu đúng miền.
- **Lấy trung bình nhiều tầng** làm mục tiêu và làm biểu diễn tốt hơn chỉ dùng tầng cuối. Kết quả này khớp với linear probe của nhóm: trung bình 8 tầng tốt hơn tầng cuối.
- Khi trích số của emotion2vec để so sánh, phải dùng **bản không có dấu \*** và ghi rõ cách chia dữ liệu.

## 6. Future work
- **Tác giả:** bản emotion2vec+ (trên GitHub) mở rộng dữ liệu bằng nhãn giả quy mô lớn (khoảng 42.526 giờ cho bản large, theo model card), nhưng không nằm trong bài báo này.
- **Vấn đề mở (người đọc):** (1) Pretrain tiếp trên giọng nói tiếng Việt không nhãn (ví dụ dữ liệu ASR tiếng Việt) để xem có giảm lệch arousal không. (2) Đánh giá theo người nói trên các bộ không phải tiếng Anh.

## 7. Liên hệ với đồ án của nhóm

**(a) Đã dùng trong đồ án:** emotion2vec+base là baseline của nhóm (script 07). Linear probe trên ViSEC, chia theo người nói:

| Model | UA |
|---|---|
| emotion2vec+base, tầng 8 | 0,502 |
| emotion2vec+base, trung bình 8 tầng | 0,529 |
| ExHuBERT, linear probe | 0,545 |
| ExHuBERT, fine-tune | 0,595 (thắng emotion2vec ở cả 5/5 fold) |

**(b) Ý tưởng cho tiếng Việt:**
1. **Pretrain tiếp kiểu emotion2vec trên giọng nói tiếng Việt không nhãn.** Đây là cách chuyển ngôn ngữ không cần nhãn, bổ sung cho hướng thích nghi miền của Emo-DNA. Chi phí cao (bài gốc dùng khoảng 60 giờ GPU A10), nên chỉ làm nếu dư quota.
2. **So sánh công bằng với các bài trước:** báo số emotion2vec trên ViSEC theo cả hai cách chia (theo câu và theo người nói), giống đã làm với ExHuBERT.

## 8. Ghi chú độ tin cậy
- Đọc từ bản arXiv v1 (23/12/2023); bản ACL Anthology có thể khác chút về số.
- Bảng 2 trích ra bị dính cột. Thứ tự hai cặp dòng emotion2vec (gạch dưới là leave-one-speaker-out) suy ra từ chú thích bảng.
- UA của emotion2vec trên IEMOCAP lấy từ Bảng 8–9 (72,69), vì Bảng 2 chỉ có WA.
- Số trích dẫn: OpenAlex ghi 156 (29/10/2026); các nguồn khác có thể cao hơn.
