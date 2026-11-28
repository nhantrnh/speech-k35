# Kế hoạch sửa báo cáo đồ án trước hạn 30/11/2026

Nguồn: 5 bản chấm độc lập của bản nộp 15/11 (commit `36eae49`), mỗi bản đóng vai một giảng viên. Điểm ước lượng: 7,5–8,2/10, trung bình khoảng 7,8. Phần 4 mất điểm nhiều nhất (1,2–1,4/2).

Đánh dấu mức độ: **N** = nặng, **V** = vừa, **Nh** = nhẹ. Cột "Ai" là người đọc duyệt phần đó; phần sửa do Claude làm, mọi thay đổi để ở working tree cho đến khi Nhân duyệt.

## Trạng thái (29/11, cuối ngày)

- **Đã sửa:** toàn bộ nhóm A, B, C, D, E trừ các mục ghi dưới; đã qua một vòng chấm lại bởi 3 giảng viên ảo mới (Phần 1: 2,6/3; Phần 2–5: 1,75 + 2,5 + 1,5; chủ tịch hội đồng: 8,3/10) và sửa tiếp các lỗi họ tìm ra.
- **Còn thiếu:** họ tên đầy đủ và MSSV ở trang đầu (Q4); PDF toàn văn Pitch-fusion (Q3, hiện chỉ tóm tắt từ abstract và repo); đo UA của app v1 trên 304 câu speaker 2/15 và chạy lại script 24 (cần embedding emotion2vec và model, máy hiện tại không có); mở repo (Q2, Nhân làm).
- **Phát hiện ở vòng chấm lại, ảnh hưởng cả bài báo:** đối chứng "ghép hai seed của cùng encoder" chỉ ra +0,000 với ExHuBERT và wav2vec2-vi; với wav2vec2-en thì +0,015 / +0,006 / +0,014, ngang mức ghép ExHuBERT + en. Qua 3 seed, wav2vec2-vi hơn ExHuBERT (+0,030 / +0,018 / +0,000).
- Báo cáo bản sửa: 49 trang (Phần 1 khoảng 15 trang). Có thể cắt thêm nếu cần.

## Quyết định cần Nhân chốt trước

| # | Câu hỏi | Đề xuất |
|---|---|---|
| Q1 | Có đưa kết quả chạy sau ngày nộp (3 seed, gộp frame đúng, đối chứng ghép cùng encoder, ghép đặc trưng) vào Phần 4 không? | **Có.** Chúng biến mục 4.5 "cải tiến đề xuất, chưa chạy" thành cải tiến đã chạy và kiểm chứng, và trả lời thẳng câu hỏi số 1 của hội đồng |
| Q2 | Cho thầy xem repo bằng cách nào? File model v2 (674 MB) để đâu? | Thêm thầy làm collaborator hoặc nộp zip. **Không mở public**, vì báo cáo sẽ chứa số của paper Interspeech (bình duyệt ẩn danh) |
| Q3 | PDF bài Pitch-fusion (ICASSP 2024) | Nhân lấy qua thư viện trường. Không có thì chỉ sửa được câu chữ ở 1.6–1.7 |
| Q4 | Họ tên đầy đủ, MSSV, phân công ở trang đầu | Nhân gửi |
| Q5 | Hạn 30/11 lúc mấy giờ, nộp những file gì (PDF báo cáo, slide, code)? | Nhân xác nhận |

## A. Số liệu và mốc so sánh (Phần 2, 3a)

| ID | Mức | Vấn đề | Cách sửa | Ai |
|---|---|---|---|---|
| A1 | N | Bản ghép chỉ được so với ExHuBERT (model yếu hơn). So với wav2vec2-vi chỉ +0,014 [−0,001; +0,041], 4/5 fold | Báo cả hai mốc. Bỏ "cải tiến duy nhất có ý nghĩa thống kê". So recall với cả hai model thành phần. Sửa ở 0.4, 3a.7, 3a.8, 4.4, slide 8/12/13 | Quang |
| A2 | N | Chỉ 1 seed, không có đối chứng ghép 2 seed của cùng một model | Nếu Q1 = có: thêm kết quả 3 seed (ghép − model mạnh hơn: +0,003 / +0,016 / +0,022; ghép cùng encoder: +0,000) | Quang |
| A3 | V | Dùng "có ý nghĩa thống kê" với 1 seed; 5/5 fold chỉ cho p = 0,0625; nhiều fold thắng chỉ hơn 0,001–0,003 | Đổi thành "KTC theo người nói không chứa 0 (1 seed)", ở 3a.5–3a.7 | Quang |
| A4 | V | Tiếng Việt và tiếng Anh khác cả lượng dữ liệu (13.000 giờ so với 960 giờ). Mục 4.4 tính "+0,044" là cải tiến của ExHuBERT, nhưng so với ExHuBERT chỉ +0,018 [−0,022; +0,036] | Viết lại 3a.6, 3a.8, 4.4. Sửa câu "encoder tiếng Việt hữu ích hơn" thêm ngày 25/11 (kết quả 3 seed bác câu này) | Quang |
| A5 | V | Fold 0 chỉ có speaker 0 và train trên khoảng nửa dữ liệu; câu "phần lớn chênh lệch do speaker 0" (thật ra tối đa khoảng 47%) | Ghi ở 0.3. Ở 3a.3 lấy mức 6,2 điểm (bỏ speaker 0) làm ước lượng chính, nêu biến gây nhiễu. Sửa slide 6 | Quang |
| A6 | V | Tầng tốt nhất của probe được chọn trên chính các fold test | Ghi rõ là chọn trên test, bỏ chữ "tốt nhất" làm kết luận ở 2.1 và 3a.1 | Vỹ |
| A7 | V | Chênh lệch lúc dùng trung bình fold, lúc dùng UA gộp (+6,6 ở 2.2) | Thống nhất theo quy ước 0.3; nếu cần thì ghi cả hai | Vỹ |
| A8 | V | "Do thanh điệu": chỉ đúng khi cắt đoạn 3 giây; nghe nguyên câu thì vi − en gần bằng 0; VIVOS 51,6% so với 57,0% | Sửa 3a.4, 4.2, slide 7; bỏ câu nối "khớp với E1 / EmotionThinker" ở 3a.5 | Quang |
| A9 | Nh | "Happy bị đoán thành neutral nhiều nhất" (thật ra neutral → happy nhiều hơn; số lấy từ cấu hình baseline) | Đổi thành "nhầm qua lại", ghi rõ cấu hình | Vỹ |
| A10 | Nh | Nhánh cao độ: chưa kiểm module có dùng F0 không; bản chuẩn hoá theo người nói là transductive | Thêm câu giới hạn (QA câu 8 đã có) | Quang |

## B. Phần 4 (phân tích sâu ExHuBERT)

| ID | Mức | Vấn đề | Cách sửa | Ai |
|---|---|---|---|---|
| B1 | N | Mục 4.1 dùng ma trận nhầm lẫn của bản ghép; số theo giới tính không ghi model, còn lẫn speaker 0; 61% lỗi nhầm kích động chưa so với mức ngẫu nhiên 67% | Dùng ma trận của ExHuBERT (bản ghép chỉ là cột so sánh); thêm số khi bỏ speaker 0; so với mức 2/3 | Quang |
| B2 | N | Mục 4.2 "Vì sao" chủ yếu là giả thuyết; 3/4 nguyên nhân bị dữ liệu của nhóm làm yếu | Viết lại, mỗi nguyên nhân ghi rõ "đã kiểm / bị bác / chưa kiểm": speaker 0 (theo từng lớp ở fold 0), E1 (bỏ đối với model đã fine-tune), chọn epoch (tương quan giữa các fold không trả lời được), phần đệm (phân tầng theo người nói; wav2vec2-vi là bằng chứng ngược) | Quang |
| B3 | V | "Điểm yếu phần đệm đã được xác nhận"; "vẫn so sánh công bằng" | Đổi thành "phát hiện cơ chế, chưa đo được tác động lên UA"; thêm ý model card yêu cầu đệm đủ 3 s; câu "công bằng" chỉ giữ cho cặp w2v2-vi/en | Quang |
| B4 | V | Mục 4.5: các cải tiến chưa chạy | Nếu Q1 = có: báo kết quả đã chạy (sửa phần đệm +0,004, không nhất quán; ghép đặc trưng không hơn trung bình xác suất; stacking/router không hơn) | Quang |
| B5 | V | Oracle 71% là accuracy, không phải UA; cặp ghép với w2v2-en cũng có oracle khoảng 70,6% mà ghép vô ích; ECE giảm là cơ học (cặp en cũng giảm 0,178 → 0,121) | Ghi rõ; không dùng oracle và ECE làm bằng chứng hai model bổ sung cho nhau | Quang |

## C. Phần 1 (tổng quan tài liệu)

| ID | Mức | Vấn đề | Cách sửa | Ai |
|---|---|---|---|---|
| C1 | N | Khoảng trống 3 mâu thuẫn với chính bảng 1.6 (Pitch-fusion +11 điểm trên ViSEC); Pitch-fusion không được tóm tắt | Viết lại thành "chưa kiểm khi chia theo người nói; nhóm đo được khoảng 0 (3a.5)"; tóm tắt Pitch-fusion theo template (cần Q3) | Nhân |
| C2 | N | EmoDim: nhận không đọc được bài nhưng vẫn kết luận "không công bố cách chia"; sai tên tác giả thứ ba | "Repo không có file chia; bài báo chưa kiểm tra được"; kiểm tên tác giả qua Crossref | Nhân |
| C3 | N | Sai kiến trúc ExHuBERT: tầng bản sao được nhân cả trọng số, chỉ Zero Linear Layer khởi tạo bằng 0; đầu ra là 2 mức kích động × 3 mức cảm xúc | Sửa 1.4 [1], take-away, 2.2 | Nhân |
| C4 | V | Viết "PCM: cao độ giúp nhiều" (thật ra 2/3 biến thể thua mốc trên MSP-Podcast); "EmotionThinker và Whisper mâu thuẫn" (thật ra do khác giao thức) | Sửa nhận xét 4 ở 1.5 | Nhân |
| C5 | V | Bảng SOTA: EmotionThinker 9 lớp chứ không phải "IEMOCAP 4 lớp"; số của SALMONN là UAR/WF1, bản 7B cao hơn 13B, có dấu # | Ghi rõ metric, số lớp, cách chia, nguồn | Nhân |
| C6 | V | Take-away gán cho bài gốc điều bài không thử (SAILER: KL; emotion2vec: trung bình nhiều tầng) | Tách "bài chứng minh" khỏi "nhóm tự quan sát" | Nhân |
| C7 | V | Quy tắc P + A + R thực chất là đếm số bài; R chấm sau khi thấy lỗi; Emo-DNA (2023) nằm ngoài khung 2024–2026; SAILER cần transcript | Nói rõ hạn chế; thống nhất khung năm | Nhân |
| C8 | V | "Bài có số cao nhất (EmotionThinker)" trái với bảng 1.5; 1.1 viết "model có sẵn đều train trên ngôn ngữ khác" trong khi có wav2vec2-vi | Sửa câu | Nhân |
| C9 | Nh | Bảng độ mạnh bằng chứng: Emo-DNA là transductive; PCM chưa rõ có tách người nói không | Đổi dấu và ghi chú | Nhân |
| C10 | Nh | Số nhỏ: EmotionThinker trung bình 68,89 (không phải trung bình 4 bộ), RAVDESS thua BLSP-Emo; Emo-DNA WAR và F1 ngược nhau; "hạng 2/93"; SAILER tự mâu thuẫn ">95%"; thiếu mục template (PCM, SAILER, emotion2vec); hạng Q1 của Information Sciences (tra SJR) | Sửa từng chỗ | Nhân |
| C11 | Nh | "5 nguồn" ở 1.1 so với "4 nguồn" ở slide 4; 8 truy vấn Semantic Scholar lỗi 429 không được nhắc | Thống nhất số nguồn; thêm một câu | Nhân |

## D. App (Phần 3b)

| ID | Mức | Vấn đề | Cách sửa | Ai |
|---|---|---|---|---|
| D1 | N | "v2 fine-tune cả encoder" (thật ra giữ nguyên 24 tầng gốc) | Sửa 3b.6 và viết lại phần giải thích | Vỹ |
| D2 | N | "Cửa sổ ExHuBERT phải ≥ 3 giây", nhưng code chấm cả đoạn ngắn hơn; tab thời gian thực chấm cửa sổ 1–2 s | Mô tả đúng hành vi của code (hoặc sửa code), ở 3b.4 | Vỹ |
| D3 | N | Không cửa sổ nào đủ tiếng thì app chấm hết, nên tiếng ồn hay im lặng vẫn ra cảm xúc; ngưỡng ở tab thời gian thực tính từ chính đoạn đã nghe | Code: báo "không thấy tiếng nói"; dùng ngưỡng tuyệt đối. Thử trên âm thanh giả | Vỹ |
| D4 | N | Model mặc định được chọn dựa trên 2 câu, câu 75 gần như hoà (0,28/0,27/0,26) | Tính UA của v1 trên 304 câu speaker 2/15 (CPU, embedding có sẵn) để so với v2 (0,616); ghi rõ ai gán nhãn câu thu thật | Vỹ |
| D5 | V | Script 24 ghi cửa sổ bị bỏ thành "angry"; "bỏ im lặng không đổi kết quả" sai với câu 75; "cả 9 cửa sổ" thực chất chỉ khoảng 2 quan sát độc lập | Sửa code (ghi "-"); sửa câu chữ; chạy lại script 24 nếu nạp được model | Vỹ |
| D6 | V | Số 0,21 / 0,57 ở 3b.4 và slide 9 không có nguồn; độ trễ "±1 s" chưa đo; làm mượt 3 điểm không được mô tả | Thêm nguồn hoặc bỏ số; mô tả bước làm mượt | Vỹ |
| D7 | V | `strict=False` không kiểm tra khoá thiếu khi nạp model v2 | Kiểm tra cả khoá thiếu | Vỹ |
| D8 | Nh | App có 3 chế độ, báo cáo nói 2; "cảm xúc tổng" tính khác nhau giữa v1 và v2; recall angry 17% lấy từ sai model; tab thời gian thực: chunk rỗng gây lỗi, cách nhận dạng int16, phần đuôi file, micro cần HTTPS | Sửa câu chữ và các lỗi nhỏ trong code | Vỹ |
| — | — | Giới hạn độ dài file | Đã sửa ngày 25/11 (cắt ở 120 s) | — |

## E. Tái lập, trích dẫn, trình bày

| ID | Mức | Vấn đề | Cách sửa | Ai |
|---|---|---|---|---|
| E1 | N | Repo private nên cả 30 link đều 404; model v2 chỉ có link Drive gửi trong nhóm chat | Theo Q2; link trỏ vào tag `submitted-2026-11-15` hoặc tag bản sửa thay vì `blob/main` | Nhân |
| E2 | V | Một danh mục tài liệu duy nhất ở cuối bài; [7][8][10][11] không được trích; Phần 2–5 không có trích dẫn; thiếu VIVOS, FLEURS, HuBERT, wav2vec 2.0, wav2vec2-base-vi, ViP-VL, VLSP 2025, MEDUSA, Praat | Làm lại danh mục và trích dẫn | Nhân |
| E3 | V | README: phiên bản Python, ghim thư viện, thiếu script 18–24, lệnh tạo lại model v2 (`FINAL=1 EPOCHS=3`), script nào cần GPU, cách chạy offline | Bổ sung (kiểm bản README đã sửa ngày 25/11) | Vỹ |
| E4 | Nh | PDF không có hình nào | Thêm ma trận nhầm lẫn, sơ đồ pipeline, ảnh chụp app (có sẵn biểu đồ trong `report/build/charts/`) | Vỹ |
| E5 | Nh | Trang đầu thiếu họ tên đầy đủ, MSSV, phân công | Theo Q4 | Nhân |
| E6 | Nh | Thuật ngữ không thống nhất: neutral, UA/UAR, "hiệu chỉnh", gọi E1 và mục chia dữ liệu là "ablation" | Thống nhất toàn bài | Nhân |
| E7 | Nh | Speaker 0 lúc là "một người", lúc "chưa xác minh"; slide 2 viết "gần như tiết lộ nhãn" | Thống nhất | Nhân |
| E8 | V | Phần 5 chưa có thảo luận (N6); việc còn treo Q9 (kiểm tra fold 0 trong script 04, 07) | Viết phần thảo luận; kiểm Q9 | Nhân |
| E9 | — | Slide: đồng bộ mọi chỗ sửa ở trên (slide 2, 4, 6, 7, 8, 9, 12, 13) | Script dựng slide không chạy được trên máy mới (thiếu Node và skill ở máy cũ), nên sửa thẳng `slides.pptx` rồi xuất PDF | Nhân |

## Lịch làm (đến hạn 30/11)

| Khi | Việc | Kết quả để duyệt |
|---|---|---|
| 29/11 sáng | Tag bản nộp. Tính lại trên CPU mọi số cho A1–A8, B1–B5, D4 | Bảng số mới, đối chiếu với số cũ |
| 29/11 trưa–chiều | Sửa Phần 0, 2, 3a, 4, 5 (nhóm A, B, E8) | Diff `report/report.md` |
| 29/11 chiều–tối | Sửa Phần 1 (nhóm C); làm lại danh mục tài liệu (E2) | Diff `literature/report_part1_papers.md` |
| 29/11 tối | Sửa code app và script 24, thử trên âm thanh giả (D3, D5, D7, D8); sửa 3b (D1–D6); README (E3) | Diff code và kết quả thử |
| 30/11 sáng | Dựng lại PDF (cài `pypandoc_binary` vào `.venv`); sửa slide (E9); thêm hình (E4) | `report_full.pdf`, `slides.pdf` |
| 30/11 trưa | Chấm lại bằng 2–3 giảng viên ảo mới trên bản sửa; sửa những gì còn sót | Danh sách lỗi còn lại |
| 30/11 chiều | Nhóm đọc lần cuối; Nhân duyệt; commit; nộp | Bản nộp |

Không cần GPU. Hàng đợi Kaggle của paper vẫn chạy song song; đồ án dùng 3 seed đã có, không chờ seed 3, 4.
