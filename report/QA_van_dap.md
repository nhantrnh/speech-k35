# Câu hỏi vấn đáp dự kiến

Dành cho cả nhóm khi trình bày hoặc khi thầy hỏi. Mỗi câu trả lời ngắn, kèm mục trong [report_full.pdf](report_full.pdf) để mở ra khi cần. Số liệu theo **bản sửa 30/11/2026**. Các câu đánh dấu ★ là câu mà 5 lượt chấm thử (vai giảng viên, 29/11) đều hỏi.

## Dữ liệu và cách đánh giá

**1. Vì sao chia theo người nói mà không chia theo câu như các bài trước?**
- Chia theo câu thì cùng một người nói có ở cả train và test, nên model có thể nhận ra người nói thay vì cảm xúc.
- Một baseline chỉ đoán "cảm xúc hay gặp nhất của người nói này", không nghe âm thanh, đạt UA 0,453 khi chia theo câu, nhưng chỉ 0,25 khi chia theo người nói.
- ExHuBERT: chia theo câu cao hơn +0,117 UA gộp; bỏ speaker 0 vẫn còn +0,062.
- Mục 3a.3.

**2. ★ Fold 0 chỉ có speaker 0. Mức 0,516 → 0,708 của speaker 0 là do "đã nghe giọng người này" hay do có thêm dữ liệu train?**
- Lẫn cả hai. Khi chia theo người nói, model của fold 0 chỉ train trên 2.590 câu (496 câu angry); chia theo câu thì mỗi fold train trên khoảng 3.800 câu.
- Vì vậy nhóm lấy +0,062 (bỏ speaker 0) làm ước lượng chính; speaker 0 giải thích tối đa 47% chênh lệch.
- Mục 0.3, 3a.3.

**3. Vì sao số của nhóm (0,60) thấp hơn các bài đã công bố (72–77)?**
- Các bài đó chia theo câu hoặc không nói rõ cách chia. Khi chia theo câu giống họ, nhóm đạt 0,694.
- Phần còn chênh có thể do họ fine-tune toàn bộ model tới 30 epoch; nhóm chỉ train phần mở rộng của ExHuBERT tối đa 4 epoch. Không cùng fold, không cùng seed nên chênh dưới khoảng 2 điểm không đủ để so.
- Mục 1.6, 3a.3, 5.2.

**4. UA trung bình fold và UA gộp khác nhau thế nào?**
- UA trung bình fold: mỗi fold nặng như nhau, speaker 0 chiếm 1/5. UA gộp: tính trên mọi câu, speaker 0 chiếm 42%. Ví dụ ExHuBERT 0,595 (trung bình fold) và 0,576 (gộp).
- Bảng ghi UA trung bình fold; chênh lệch giữa hai hệ thống luôn là UA gộp.
- Mục 0.3.

**5. ★ Chỉ 1 seed thì lấy gì để chắc kết quả không phải nhiễu?**
- Với bản 1 seed thì không chắc được. KTC bootstrap theo người nói chỉ đo độ bất định khi gặp người nói mới, không đo độ dao động khi train lại. Và 5/5 fold thắng chỉ cho p = 0,0625.
- Vì vậy nhóm đã chạy lại các so sánh chính với 3 seed (mục 4.5). Độ dao động giữa các seed cùng cỡ hiệu ứng: wav2vec2-vi đi từ 0,577 đến 0,611.
- Mục 0.3, 4.5, 5.1.

## Model và ablation

**6. Mô tả chính xác cách ExHuBERT mở rộng HuBERT.**
- Mỗi tầng encoder được nhân đôi **cùng trọng số**. Cuối mỗi tầng bản sao có một Zero Linear Layer khởi tạo bằng 0, nên lúc đầu đầu ra giống hệt model gốc. Khi fine-tune, tầng gốc giữ nguyên, chỉ train tầng bản sao.
- Đầu ra 6 ô: 2 mức kích động × 3 mức cảm xúc.
- Mục 1.4 [1], 2.2.

**7. Vì sao chọn ExHuBERT để phân tích sâu?**
- Là model pretrain hướng cảm xúc, đã học 37 bộ dữ liệu, có code và trọng số công khai.
- Khi dùng đơn lẻ, ExHuBERT ngang wav2vec2-vi (chênh +0,018 [−0,022; +0,036]), không phải mạnh nhất.
- Mục 2.2, 3a.6, Phần 4.

**8. ★ So với wav2vec2-vi thì bản ghép chỉ hơn +0,014, KTC chứa 0. Vì sao lấy ExHuBERT làm mốc?**
- Bản nộp 15/11 so với ExHuBERT là chưa đúng; mốc đúng là model đơn tốt hơn. Bản sửa báo cả hai: +0,032 so với ExHuBERT, +0,014 [−0,001; +0,041], 4/5 fold so với wav2vec2-vi. Ở 1 seed thì chưa kết luận được.
- Chạy 3 seed: bản ghép hơn model đơn tốt hơn ở cả 3 seed (+0,003 / +0,016 / +0,022). Nhưng so với bản ghép 2 seed của chính wav2vec2-vi thì chỉ hơn +0,004, khoảng tin cậy chứa 0 (câu 9).
- Mục 3a.7, 4.5.

**9. ★ Ghép hai seed của cùng một model thì được bao nhiêu? Mức tăng có phải chỉ do lấy trung bình?**
- So với lần chạy tốt hơn, ghép hai seed cùng ExHuBERT hoặc cùng wav2vec2-vi trông như không tăng (+0,000). Nhưng mốc đó bị lệch: khi hai lần chạy ngang nhau, lần tốt hơn chỉ là lần may mắn hơn.
- So với một lần chạy trung bình, ghép 2 seed wav2vec2-vi đã tăng +0,009. So thẳng hai bản ghép cùng cỡ (5 seed): ExHuBERT + wav2vec2-vi chỉ hơn 2 seed wav2vec2-vi +0,004 [−0,004; +0,021].
- **Trả lời thẳng:** chưa tách được. Phần lớn mức tăng có thể chỉ là tác dụng của lấy trung bình hai model; phần do khác encoder nhỏ, khoảng tin cậy chứa 0.
- Thêm: validation được rút theo seed nên hai seed cùng model train trên tập người nói hơi khác nhau. Đây là phân tích hậu kiểm. Mục 4.5; `code/results/ensemble_vs_ensemble.md`.

**10. Ghép với wav2vec2 tiếng Việt có tốt hơn ghép với tiếng Anh không?**
- Ở 1 seed có vẻ có (+0,032 so với +0,007, đều so với ExHuBERT). Nhưng ở 3 seed, so với model tốt hơn, hai cặp tăng tương đương (+0,014 và +0,012). Không kết luận encoder tiếng Việt quan trọng hơn khi ghép.
- Mục 3a.7, 4.5.

**11. Tỉ lệ bất đồng 32% và oracle 71% có chứng minh hai model bổ sung cho nhau không?**
- Không. Cặp ExHuBERT + wav2vec2-en bất đồng còn nhiều hơn (38%) và oracle gần bằng (0,706), nhưng ghép cặp đó ở 1 seed gần như không tăng. Oracle là accuracy khi biết nhãn, không đạt được.
- ECE giảm khi ghép cũng một phần là cơ học (lấy trung bình làm độ tin cậy giảm); cặp với tiếng Anh cũng giảm ECE.
- Mục 4.1, 4.4.

**12. Pretrain tiếng Việt có giúp không?**
- wav2vec2-base pretrain 13.000 giờ tiếng Việt hơn bản 960 giờ tiếng Anh +0,044 [+0,008; +0,062], thắng 5/5 fold.
- Không tách được riêng ngôn ngữ: hai checkpoint khác cả lượng dữ liệu (khoảng 13,5 lần), miền và quy trình pretrain.
- Mục 3a.6.

**13. Pitch-fusion báo nhánh cao độ tăng khoảng 11 điểm trên ViSEC, nhóm ra khoảng 0. Giải thích?**
- Pitch-fusion chia 80/10/10 theo câu và dùng model nền khác; nhóm chia theo người nói, gắn cao độ vào ExHuBERT. Hai kết quả không so trực tiếp được.
- Nhóm chưa kiểm module có thật sự dùng cao độ không (ví dụ xáo trộn F0 lúc test) và chưa train lâu hơn 4 epoch, nên "không cải thiện" chưa loại trừ khả năng nhánh này chưa học đủ.
- Bản tốt nhất chuẩn hoá cao độ theo người nói bằng toàn bộ âm thanh người nói test (không nhãn): transductive.
- Mục 1.6, 1.7, 3a.5.

**14. E1 có chứng minh thanh điệu làm model nghe thành "kích động" không?**
- Không. Chênh lệch giữa các ngôn ngữ chỉ có ở đoạn 3 giây (tiếng Việt − tiếng Anh +0,10); nghe nguyên câu thì gần 0 (+0,004 [−0,015; +0,022]). Mỗi ngôn ngữ do người đọc khác nhau thu âm.
- E1 đo model zero-shot. Sau fine-tune, ExHuBERT đoán 49,6% câu kích động cao, gần tỉ lệ thật 51,0%.
- Mục 3a.4, 4.2.

**15. Tầng 7 và "trung bình 8 tầng" của emotion2vec được chọn thế nào?**
- Chọn sau khi nhìn kết quả trên chính 5 fold test, nên là số lạc quan; mức chênh 2,8 điểm nhỏ hơn độ lệch chuẩn theo fold. Báo cáo ghi đây là dấu hiệu, chưa chắc chắn. Muốn chắc cần cross-validation lồng nhau.
- Mục 2.1, 3a.1.

## Phân tích sâu (Phần 4)

**16. Model sai chủ yếu ở đâu?**
- Happy yếu nhất (recall 0,42), hay bị đoán thành neutral (31%) hoặc angry (19%).
- 61% lỗi là nhầm mức kích động, nhưng nếu sai ngẫu nhiên thì đã là 67%, nên lỗi không tập trung ở trục kích động.
- Speaker 0 thấp vì happy và neutral (recall 0,33 và 0,42), còn angry vẫn 0,70.
- Mục 4.1.

**17. ★ Câu ngắn yếu có phải do phần đệm không?**
- Chưa thấy bằng chứng ở mức UA. Câu ≤ 1,5 giây có UA thấp nhất (0,543), nhưng gần một nửa là của speaker 0; bỏ speaker 0 thì chỉ kém câu 1,5–3 giây −0,015 [−0,060; +0,029].
- wav2vec2-vi bị phần đệm làm lệch biểu diễn nhiều hơn mà ở câu ngắn lại tốt hơn ExHuBERT (0,560 so với 0,543).
- Sửa phần đệm, chạy 3 seed: không tăng nhất quán.
- Mục 4.2, 4.5.

**18. Phép thử cosine ở 4.3 chứng minh được gì?**
- Chứng minh phần đệm làm biểu diễn của câu ngắn **khác đi** (wav2vec2-vi: cosine 0,08–0,31). Chưa chứng minh biểu diễn **kém đi**: chỉ 3 câu, trọng số pretrain chưa fine-tune.
- Model card ExHuBERT yêu cầu đệm đủ 3 giây, nên với đầu phân loại gốc, bản đệm mới là đầu vào giống lúc train.
- Mục 4.3.

**19. Chọn epoch theo validation có tác dụng không?**
- Chưa trả lời được. Tương quan giữa các fold (−0,06 và −0,68) chỉ cho biết fold nào khó hơn. Phép thử đúng là so trong từng fold giữa epoch được chọn và epoch cố định, nhưng không lưu UA test từng epoch. Các lần chạy 3 seed dùng số epoch cố định.
- Mục 4.2.

**20. Ghép đặc trưng, stacking, router có hơn trung bình xác suất không?**
- Không. Ghép đặc trưng − trung bình xác suất: −0,001 / +0,006 / −0,016. Stacking, router, trung bình có trọng số: không hơn. Chuẩn hoá theo người nói còn kém rõ (khoảng −0,07).
- Mục 4.5.

## App

**21. Vì sao app mặc định emotion2vec (v1) mà không phải ExHuBERT (v2), model có UA cao hơn?**
- Bằng chứng yếu: trên 2 ghi âm thật có nhãn, v2 sai cả 2 và rất tự tin; v1 đúng câu 76, còn câu 75 gần như hoà (happy 0,281, neutral 0,267, sad 0,260). Nhãn chưa được người thứ hai kiểm.
- Giải thích khả dĩ, chưa kiểm: v2 giữ nguyên 24 tầng gốc nhưng train 24 tầng mở rộng trên ViSEC, đủ lớn để học cả đặc điểm riêng của ViSEC; v1 chỉ học một bộ phân loại tuyến tính.
- Chưa so v1 với v2 trên 304 câu của speaker 2 và 15.
- Mục 3b.2, 3b.6.

**22. ★ Demo: im lặng hay tiếng quạt thì app ra gì?**
- Sau khi sửa (29/11): không có cửa sổ nào đạt ngưỡng tuyệt đối thì app báo "Không phát hiện tiếng nói". Tab thời gian thực không chấm những giây đầu chỉ có tiếng ồn nhỏ.
- Giới hạn: đây là lọc theo năng lượng, tiếng ồn to hơn −42 dBFS vẫn bị chấm như tiếng nói.
- Mục 3b.3, 3b.6, Phụ lục B.

**23. Model của app khác model trong bảng kết quả thế nào?**
- Bảng kết quả là model đánh giá 5 fold (tối đa 4 epoch, chọn epoch theo validation).
- Model app train trên mọi người nói trừ speaker 2 và 15 (4.920 câu), 3 epoch, không có validation, giữ epoch cuối.
- Mục 3b.2.

## Giới hạn (nên tự nói trước khi bị hỏi)

- Phần 2 đến 4.4 chỉ 1 seed; chỉ các so sánh ở 4.5 có 3 seed, và vẫn là phân tích hồi cứu.
- Một bộ dữ liệu; một mã người nói chiếm 42%, chưa xác minh là một người.
- Ghép model là quyết định sau khi thấy kết quả.
- App mới thử trên 3 ghi âm thật, 2 có nhãn.
- Mục 5.2.
