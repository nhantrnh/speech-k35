# Câu hỏi vấn đáp dự kiến

Dành cho cả nhóm khi trình bày hoặc khi thầy hỏi về báo cáo. Mỗi câu trả lời ngắn, kèm mục trong [report_full.pdf](report_full.pdf) để mở ra khi cần. Số liệu lấy từ báo cáo bản ngày 25/11/2026.

## Dữ liệu và cách đánh giá

**1. Vì sao chia theo người nói mà không chia theo câu như các bài trước?**
- Chia theo câu thì cùng một người nói có ở cả train và test, nên model có thể nhận ra người nói thay vì cảm xúc.
- Nhóm đo được điều này: một baseline chỉ đoán "cảm xúc hay gặp nhất của người nói này", không nghe âm thanh, đạt UA 0,453 khi chia theo câu, nhưng chỉ 0,25 (bằng đoán bừa) khi chia theo người nói.
- ExHuBERT fine-tune: 0,694 khi chia theo câu, 0,595 khi chia theo người nói. Bỏ speaker 0 thì chênh 6,2 điểm.
- Mục 3a.3.

**2. Vì sao số của nhóm (0,60) thấp hơn các bài đã công bố (72–77)?**
- Các bài đó chia theo câu hoặc không nói rõ cách chia. Khi chia theo câu giống họ, nhóm đạt 69,4.
- Phần còn chênh (3–8 điểm) vì họ fine-tune toàn bộ model tiếng Việt tới 30 epoch, nhóm chỉ train 4 epoch phần mở rộng của ExHuBERT.
- Mục 1.6, 3a.3.

**3. UA là gì, sao không dùng accuracy?**
- UA là trung bình recall của 4 lớp, nên mỗi lớp có trọng số như nhau dù số câu khác nhau. Đoán bừa đạt 0,25.
- Accuracy bị lớp đông kéo lên; ViSEC có speaker 0 chiếm 42% dữ liệu và 58% số câu angry.
- Mục 0.3.

**4. Speaker 0 ảnh hưởng thế nào?**
- Speaker 0 có 2.217 câu (42% dữ liệu) và nằm một mình trong fold 0. Fold này luôn có UA thấp nhất (ExHuBERT 0,516, so với 0,615 trên những người còn lại).
- Vì vậy nhóm báo cáo cả UA trung bình fold, UA gộp, và UA bỏ speaker 0.
- Mục 0.3, 4.1.

**5. Khoảng tin cậy tính thế nào?**
- Bootstrap theo người nói, 1.000 lần: lấy mẫu có hoàn lại 147 người nói, mỗi người đưa toàn bộ câu của họ vào, tính chênh lệch UA gộp của hai hệ thống trên cùng mẫu. KTC 95% là phân vị 2,5% và 97,5%.
- Mục 0.3; code `code/scripts/20_compare_finetune.py`.

## Model và ablation

**6. Vì sao chọn ExHuBERT để phân tích sâu?**
- Là model pretrain hướng cảm xúc, đã học 37 bộ dữ liệu, có code và trọng số công khai.
- Nhóm đã có phân tích zero-shot và E1 cho model này. Khi dùng đơn lẻ thì ngang wav2vec2-vi (0,595 so với 0,599), không phải mạnh nhất.
- Mục 2.2, Phần 4.

**7. Vì sao ghép ExHuBERT với wav2vec2 tiếng Việt?**
- Hai model ngang nhau về UA nhưng khác bản chất (một bên học cảm xúc bằng tiếng Anh, một bên học tiếng Việt), và sai ở các câu khác nhau: 11,5% câu chỉ ExHuBERT đúng, 13,5% chỉ wav2vec2-vi đúng.
- Kết quả: UA 0,622, hơn ExHuBERT +0,032 UA gộp [+0,012; +0,043], thắng 5/5 fold.
- Đối chứng: ghép với wav2vec2 tiếng Anh chỉ được +0,007 [−0,008; +0,021]. Trong thiết lập này, encoder tiếng Việt hữu ích hơn encoder tiếng Anh cùng kiến trúc khi ghép. Không nói "chứng minh do ngôn ngữ": hai checkpoint còn khác nhau ở dữ liệu và quy trình pretrain.
- Lấy trung bình xác suất vì không có trọng số nào phải chỉnh theo tập test.
- **Nói rõ:** quyết định ghép được đưa ra sau khi thấy kết quả, nên đây là phân tích bổ sung.
- Mục 3a.7.

**8. Nhánh cao độ có giúp không? Tiếng Việt có thanh điệu mà?**
- Không có ý nghĩa thống kê: biến thể tốt nhất +0,005 [−0,005; +0,023].
- Khớp với E1: lệch "kích động" chủ yếu do độ dài câu và người nói, thanh điệu chỉ góp một phần.
- Biến thể tốt nhất chuẩn hoá cao độ theo người nói, dùng mọi câu test của người đó (không dùng nhãn), nên không hoàn toàn độc lập với tập test.
- Mục 3a.4, 3a.5.

**9. Pretrain tiếng Việt có giúp không?**
- Có: cùng kiến trúc wav2vec2-base, bản tiếng Việt hơn bản tiếng Anh +0,044 UA gộp [+0,008; +0,062], thắng 5/5 fold.
- Mục 3a.6.

**10. Model sai chủ yếu ở đâu?**
- Happy yếu nhất (recall khoảng 0,42–0,45), hay bị đoán thành neutral.
- Khoảng 61–63% lỗi là nhầm mức kích động.
- Câu ≤ 1,5 giây khó nhất (ExHuBERT UA 0,543).
- Model tự tin quá mức: ECE 0,178; ghép model giảm còn 0,089.
- Mục 4.1.

**11. Phát hiện về phần đệm là gì? Có làm sai các kết quả không?**
- Câu ngắn hơn 3 giây được đệm số 0 rồi lấy trung bình cả frame đệm. Với trọng số pretrain, vector gộp của wav2vec2-vi chỉ còn cosine 0,08–0,31 so với khi không đệm.
- Mọi model trong các so sánh đều đệm giống nhau, nên **so sánh vẫn công bằng**; chỉ mức tuyệt đối có thể bị kéo xuống.
- Code sửa (truyền mask, không đệm) và 17 test CPU đã có; mức tăng UA thật chưa đo vì cần chạy lại GPU.
- Mục 4.3, 4.5.

## App

**12. Vì sao app mặc định emotion2vec mà không phải ExHuBERT, model có UA cao hơn?**
- Trên ghi âm thật của nhóm, ExHuBERT sai cả 2 câu có nhãn và rất tự tin (0,67 angry cho câu vui; 0,82 happy cho câu buồn); emotion2vec đúng cả 2.
- Giải thích khả dĩ: ExHuBERT fine-tune cả encoder trên clip phim nên học cả đặc điểm riêng của ViSEC; emotion2vec giữ nguyên encoder.
- **Nói rõ:** mới có 2 câu có nhãn, đây là dấu hiệu, chưa phải kết luận. UA trong báo cáo là UA trên ViSEC.
- Mục 3b.2, 3b.6.

**13. App xử lý im lặng và câu ngắn thế nào?**
- Cửa sổ có dưới 40% khung có tiếng nói thì không chấm, vì mỗi cửa sổ được chuẩn hoá riêng nên tiếng ồn sẽ bị khuếch đại.
- Câu ngắn hơn cửa sổ được chấm nguyên trạng, không đệm. Trên 304 câu ngắn của speaker 2 và 15: không đệm 0,616, đệm như lúc train 0,585, chưa kết luận được cách nào tốt hơn.
- Mục 3b.6.

**14. Model của app khác model trong bảng kết quả thế nào?**
- Bảng kết quả là model đánh giá 5 fold (4 epoch, chọn epoch theo validation).
- Model app train trên mọi người nói trừ speaker 2 và 15 (dùng làm câu mẫu), 3 epoch, không có validation, giữ epoch cuối.
- Mục 3b.2.

## Giới hạn (nên tự nói trước khi bị hỏi)

- Mỗi cấu hình chỉ chạy 1 seed.
- Chỉ một bộ dữ liệu, một người nói chiếm 42%.
- Ghép model là phân tích sau khi thấy kết quả.
- App mới thử trên 3 ghi âm thật.
- Mục 5.1.
