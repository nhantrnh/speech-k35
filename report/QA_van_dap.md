# Câu hỏi vấn đáp dự kiến

Dành cho cả nhóm khi trình bày hoặc khi thầy hỏi. Mỗi câu trả lời ngắn, kèm mục trong [report_full.pdf](report_full.pdf) để mở ra khi cần. Số liệu theo **bản sửa 30/11/2026**; câu 24–30 thêm sau lượt rà ngày 30/11. Các câu đánh dấu ★ là câu mà 5 lượt chấm thử (vai giảng viên, 29/11) đều hỏi.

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
- Chia theo câu, 0,694 vẫn thấp hơn 72,7 (Pitch-fusion) và 77,4 (EmoDim) khoảng 3–8 điểm. Phần còn chênh có thể do họ fine-tune toàn bộ model tới 30 epoch; nhóm chỉ train phần mở rộng của ExHuBERT tối đa 4 epoch. Khác fold, khác seed, khác model nên không kết luận được bên nào tốt hơn; chỉ nói được là cách chia giải thích phần lớn khoảng cách (+0,099 theo trung bình fold).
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
- Khi dùng đơn lẻ, ExHuBERT ngang wav2vec2-vi (chênh +0,018 [-0,022; +0,036]), không phải mạnh nhất.
- Mục 2.2, 3a.6, Phần 4.

**8. ★ So với wav2vec2-vi thì bản ghép chỉ hơn +0,014, KTC chứa 0. Vì sao lấy ExHuBERT làm mốc?**
- Bản nộp 15/11 so với ExHuBERT là chưa đúng; mốc đúng là model đơn mạnh hơn. Bản sửa báo cả hai: +0,032 so với ExHuBERT, +0,014 [-0,001; +0,041], 4/5 fold so với wav2vec2-vi. Ở 1 seed thì chưa kết luận được.
- Chạy 3 seed: bản ghép hơn model đơn mạnh hơn ở cả 3 seed (+0,003 / +0,016 / +0,022). Nhưng so với bản ghép 2 seed của chính wav2vec2-vi thì chỉ hơn +0,004, khoảng tin cậy chứa 0 (câu 9).
- Mục 3a.7, 4.5.

**9. ★ Ghép hai seed của cùng một model thì được bao nhiêu? Mức tăng có phải chỉ do lấy trung bình?**
- So với lần chạy tốt hơn, ghép hai seed cùng ExHuBERT hoặc cùng wav2vec2-vi trông như không tăng (+0,000). Nhưng mốc đó bị lệch: khi hai lần chạy ngang nhau, lần tốt hơn chỉ là lần may mắn hơn.
- So với một lần chạy trung bình, ghép 2 seed wav2vec2-vi đã tăng +0,009. So thẳng hai bản ghép cùng cỡ (5 seed): ExHuBERT + wav2vec2-vi chỉ hơn 2 seed wav2vec2-vi +0,004 [-0,004; +0,021].
- Theo quy tắc chốt trước ngày 29/11 (trước khi xem seed 3, 4), đại lượng Δ = mức tăng khi ghép khác encoder - mức tăng khi ghép cùng encoder là +0,010 [+0,004; +0,024], qua quy tắc. Nhưng Δ so với model mạnh hơn trong cặp, mốc này bị lệch có lợi cho ghép khác encoder. Kết luận: khác encoder giúp thêm, nhưng ít (+0,004 đến +0,010), độ lớn chưa chắc.
- **Trả lời thẳng:** phần lớn mức tăng có thể chỉ do lấy trung bình hai model. Phần do khác encoder có nhưng nhỏ: +0,010 theo quy tắc chốt trước (5 seed, KTC không chứa 0), +0,004 khi so hai bản ghép cùng cỡ (hậu kiểm, KTC chứa 0).
- Thêm: validation được rút theo seed nên hai seed cùng model train trên tập người nói hơi khác nhau. Đây là phân tích hậu kiểm. Mục 4.5.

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
- Nói đúng mức: với cách gắn cao độ đã thử, trong 4 epoch, không thấy tăng. Chưa nói được cao độ vô ích với tiếng Việt, vì chưa tách cao độ do thanh điệu khỏi cao độ do cảm xúc.
- Mục 1.6, 1.7, 3a.5.

**14. E1 có chứng minh thanh điệu làm model nghe thành "kích động" không?**
- Không. Chênh lệch giữa các ngôn ngữ chỉ có ở đoạn 3 giây (tiếng Việt - tiếng Anh +0,10); nghe nguyên câu thì gần 0 (+0,004 [-0,015; +0,022]). Mỗi ngôn ngữ do người đọc khác nhau thu âm.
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
- Chưa thấy bằng chứng ở mức UA. Câu ≤ 1,5 giây có UA thấp nhất (0,543), nhưng gần một nửa là của speaker 0; bỏ speaker 0 thì chỉ kém câu 1,5–3 giây -0,015 [-0,060; +0,029].
- wav2vec2-vi bị phần đệm làm lệch biểu diễn nhiều hơn mà ở câu ngắn lại tốt hơn ExHuBERT (0,560 so với 0,543).
- Sửa phần đệm, chạy 3 seed: không tăng nhất quán.
- Mục 4.2, 4.5.

**18. Phép thử cosine ở 4.3 chứng minh được gì?**
- Chứng minh phần đệm làm biểu diễn của câu ngắn **khác đi** (wav2vec2-vi: cosine 0,08–0,31). Chưa chứng minh biểu diễn **kém đi**: chỉ 3 câu, trọng số pretrain chưa fine-tune.
- Model card ExHuBERT yêu cầu đệm đủ 3 giây, nên với đầu phân loại gốc, bản đệm mới là đầu vào giống lúc train.
- Mục 4.3.

**19. Chọn epoch theo validation có tác dụng không?**
- Chưa trả lời được. Tương quan giữa các fold (-0,06 và -0,68) chỉ cho biết fold nào khó hơn. Phép thử đúng là so trong từng fold giữa epoch được chọn và epoch cố định, nhưng không lưu UA test từng epoch. Các lần chạy 3 seed dùng số epoch cố định.
- Mục 4.2.

**20. Ghép đặc trưng, stacking, router có hơn trung bình xác suất không?**
- Không. Ghép đặc trưng - trung bình xác suất: -0,001 / +0,006 / -0,016. Stacking, router, trung bình có trọng số: không hơn. Chuẩn hoá theo người nói còn kém rõ (khoảng -0,07).
- Mục 4.5.

## App

**21. Vì sao app mặc định emotion2vec (v1) mà không phải ExHuBERT (v2), model có UA cao hơn?**
- Bằng chứng yếu: trên 2 ghi âm thật có nhãn, v2 sai cả 2 và rất tự tin; v1 đúng câu 76, còn câu 75 gần như hoà (happy 0,281, neutral 0,267, sad 0,260). Nhãn chưa được người thứ hai kiểm.
- Giải thích khả dĩ, chưa kiểm: v2 giữ nguyên 24 tầng gốc nhưng train 24 tầng mở rộng trên ViSEC, đủ lớn để học cả đặc điểm riêng của ViSEC; v1 chỉ học một bộ phân loại tuyến tính.
- Trên 304 câu ViSEC của speaker 2 và 15 (app chưa thấy): v2 hơn v1 (UA 0,616 so với 0,540), nhưng sai mà rất chắc chắn ở 9,5% số câu, v1 chỉ 1,3%. Cùng kiểu lỗi với ghi âm thật.
- Hiệu chỉnh nhiệt độ (T = 2,23) đưa số câu sai mà rất chắc chắn của v2 trên 304 câu này về 0%. Từ 30/11 app có chế độ "v2 hiệu chỉnh độ tin cậy" và chế độ "ghép v1 + v2" (trung bình xác suất). Bản ghép đạt UA 0,660 trên 304 câu, cao hơn cả v1 (0,540) và v2 (0,616), nhưng cách ghép được chọn sau khi xem chính 304 câu này.
- Chưa đổi mặc định vì chưa đo trên ghi âm thật. Hiệu chỉnh nhiệt độ không sửa được 2 câu ghi âm thật mà v2 đoán sai, chỉ làm v2 bớt tự tin. Cần một tập ghi âm thật có nhãn để chọn mặc định.
- Mục 3b.2, 3b.6, 4.6.

**22. ★ Demo: im lặng hay tiếng quạt thì app ra gì?**
- Sau khi sửa (29/11): không có cửa sổ nào đạt ngưỡng tuyệt đối thì app báo "Không phát hiện tiếng nói". Tab thời gian thực không chấm những giây đầu chỉ có tiếng ồn nhỏ.
- Giới hạn: đây là lọc theo năng lượng, tiếng ồn to hơn -42 dBFS vẫn bị chấm như tiếng nói.
- Mục 3b.3, 3b.6, Phụ lục B.

**23. Model của app khác model trong bảng kết quả thế nào?**
- Bảng kết quả là model đánh giá 5 fold (tối đa 4 epoch, chọn epoch theo validation).
- Model app train trên mọi người nói trừ speaker 2 và 15 (4.920 câu), 3 epoch, không có validation, giữ epoch cuối.
- Mục 3b.2.

## Câu hỏi bổ sung (rà ngày 30/11)

**24. ★ Phần 4 rốt cuộc cải tiến được gì cho ExHuBERT?**
- Về UA, chưa có cải tiến nào được chứng minh: nhánh cao độ ≈ 0 (3a.5); thay bằng wav2vec2-vi là đổi model và chỉ nói được là "không kém" (4.5); bản ghép hơn model đơn +0,014 qua 3 seed, nhưng chưa tách được khỏi tác dụng của việc lấy trung bình hai model (4.5).
- Cải tiến đo được là **độ tin cậy**: hiệu chỉnh nhiệt độ, chọn T trên người nói khác, giảm ECE của ExHuBERT 0,178 → 0,090 và số câu sai với độ tin cậy > 0,8 từ 14,6% xuống 6,1%; UA không đổi. Đây đúng là lỗi khiến app không dùng v2 làm mặc định.
- Mục 4.5, 4.6.

**25. Chia theo câu thì các câu cùng một clip hay cùng cảnh có bị lộ sang tập test không?**
- Có thể. ViSEC không có mã clip hay mã cảnh trong metadata (chỉ có mã người nói, giới tính, vùng miền), nên nhóm không kiểm được.
- Vì vậy mức +0,062 (bỏ speaker 0) có thể gồm cả lộ theo người nói lẫn lộ theo cảnh. Chia theo người nói không khử được lộ theo cảnh nếu một cảnh có nhiều người nói.
- Mục 3a.3.

**26. Speaker 0 chiếm 42% số câu. Bootstrap theo người nói khi đó đo được gì?**
- Mỗi lần rút 147 người nói có hoàn lại, xác suất speaker 0 không được rút là (146/147)^147 ≈ 0,37. Vậy khoảng 37% số lần rút không có speaker 0, các lần khác có thể có nó 2–3 lần, nên UA gộp nhảy mạnh và KTC rộng.
- KTC vì vậy phần lớn phản ánh độ bất định do speaker 0. Đó là lý do nhóm báo thêm số khi bỏ speaker 0 và khi bỏ fold 1, và ở 4.5 dùng quy tắc theo dấu qua các seed thay vì KTC.
- Mục 0.3, 4.5.

**27. Vì sao chưa kiểm speaker 0 là một người hay nhiều người?**
- Chưa làm. Cách kiểm: trích speaker embedding (ví dụ ECAPA) cho 2.217 câu rồi gom cụm, hoặc nghe thử một mẫu.
- Mã người nói còn chỗ khác lạ: speaker 25 và 63 mang cả hai nhãn giới tính; speaker 15, 26, 28, 34, 38, 113 mang nhiều vùng miền. Chia theo người nói chỉ sạch khi mã người nói đúng.
- Mục 0.2, 5.2.

**28. "wav2vec2-vi hơn ExHuBERT" có phải chỉ do train nhiều epoch hơn?**
- Không loại trừ được. Ở 4.5, wav2vec2 train 9 epoch, ExHuBERT 4. Chênh lệch dương ở cả 5 seed (+0,030 / +0,018 / +0,000 / +0,031 / +0,021) nhưng KTC từng seed chứa 0 trừ seed 3, và seed 2 chỉ +0,0002.
- Nói đúng mức: model pretrain tiếng Việt **không kém** model hướng cảm xúc trên ViSEC.
- Mục 3a.6, 4.5.

**29. Phần 1: quy tắc chọn bài có khách quan không?**
- Hạng venue và năm là tiêu chí khách quan. Hai bài phần A chọn theo bằng chứng ngoài (hướng của đội dẫn đầu Interspeech 2025 Challenge, hướng tăng nhanh). Ba bài phần B chọn theo điểm P + A + R viết trước khi tính, có script tính lại (`literature/scripts/08_score_directions.py`).
- Điểm yếu tự nhận: R (hướng có nhắm vào lỗi đã thấy trên ViSEC hay không) được gán sau khi nhóm đã thấy lỗi, và nhiều hướng có A = R = 1 nên thứ hạng giữa chúng chủ yếu do P.
- EmoDim không có toàn văn mở; nhóm chỉ phân tích ở mức thông tin công khai và ghi rõ điều đó.
- Mục 1.1–1.3, 1.6.

**30. Vì sao app v1 dùng tầng cuối (UA 0,502) mà không dùng trung bình 8 tầng (0,529)?**
- Trung bình 8 tầng được chọn sau khi nhìn kết quả trên chính các fold test, và mức chênh nhỏ hơn độ lệch chuẩn theo fold, nên chưa chắc nó tốt hơn (3a.1).
- Tầng cuối là đầu ra mặc định của emotion2vec, giữ app đơn giản. Đổi sang trung bình 8 tầng là việc dễ nếu muốn, nhưng cần chọn tầng bằng cross-validation lồng nhau trước.
- Mục 2.1, 3a.1, 3b.2.

**31. ★ Nhóm đề xuất gì mới?**
- Không có phương pháp mới. Ba cải tiến đều là kỹ thuật có sẵn: lấy trung bình xác suất hai model, nhánh cao độ theo PCM [4], hiệu chỉnh nhiệt độ (Guo et al., ICML 2017 [24]).
- Đóng góp là áp dụng và kiểm chứng đúng cách trên ViSEC: chia theo người nói, đo mức chênh so với chia theo câu, nhiều seed, và đối chứng ghép cùng model để thấy phần lớn mức tăng của bản ghép có thể chỉ do lấy trung bình.
- Mục 0.4, 4.7.

**32. Quy tắc "dương ở mọi seed" với 3 seed có chặt không?**
- Không chặt. Không có khác biệt thật thì 3 seed cùng dương với xác suất khoảng 1/8 mỗi góc nhìn, và ba góc nhìn tương quan với nhau.
- Vì vậy nhóm chỉ coi đó là điều kiện cần; kết luận còn dựa vào độ lớn và đối chứng. Ví dụ wav2vec2-vi - ExHuBERT qua quy tắc nhưng seed 2 chỉ +0,0002, nên chỉ nói "không kém".
- Mục 4.5.

## Giới hạn (nên tự nói trước khi bị hỏi)

- Phần 2 đến 4.4 chỉ 1 seed; chỉ các so sánh ở 4.5 có 3 seed, và vẫn là phân tích hồi cứu.
- Một bộ dữ liệu; một mã người nói chiếm 42%, chưa xác minh là một người.
- Ghép model là quyết định sau khi thấy kết quả.
- App mới thử trên 3 ghi âm thật, 2 có nhãn.
- Mục 5.2.
