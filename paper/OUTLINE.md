# Dàn ý bản nháp paper (bản 2, 29/11/2026: ViSEC + THAI-SER)

Thay bản 1 (28/11, chỉ ViSEC). Cập nhật theo hai bản review bên ngoài ngày 28–29/11 và kết quả ở [PILOT_AB.md](PILOT_AB.md), [PLAN_C.md](PLAN_C.md). Khung: Interspeech 2027, 4 trang nội dung + 2 trang tài liệu tham khảo, ẩn danh.

## Câu hỏi và câu chuyện

**Câu hỏi:** *How robust is the complementarity between emotion-oriented and language-specific speech representations across tonal-language SER datasets, and how much can single-seed evaluation obscure it?*

**Hai bộ dữ liệu, hai vai trò:**
- **ViSEC (tiếng Việt):** nghiên cứu **hồi cứu có kiểm soát**. Một số quyết định (số epoch, thiết kế fusion) được đưa ra sau khi đã thấy kết quả seed 42 và fold 1, nên không gọi là xác nhận. Một người nói chiếm 42% dữ liệu.
- **THAI-SER (tiếng Thái):** **phép kiểm tra xác nhận**. Protocol (lọc dữ liệu, fold, số epoch, tiêu chí) chốt và commit trước khi chạy (PLAN_C, 29/11). 160 diễn viên, không có người nói áp đảo.

**Đóng góp (động từ "investigate/evaluate", không "propose"):**
1. Ghép ExHuBERT với encoder pretrain theo ngôn ngữ hơn encoder mạnh hơn một cách nhất quán qua seed và các góc nhìn, và **hơn hẳn ensemble hai seed của cùng encoder** (+0,014 so với +0,000 trên ViSEC). Kiểm tra lại trên THAI-SER.
2. Cách ghép đơn giản nhất (trung bình xác suất) là đủ: concatenation + MLP, stacking, router và chuẩn hoá theo người nói không hơn trong thiết lập này.
3. Độ lệch do seed cùng cỡ các hiệu ứng; seed pilot của ViSEC cho ba kết luận bị đảo khi thêm seed, và KTC bootstrap theo người nói của một seed không bắt được điều này.

**Câu kết luận phải viết đúng mức (theo review):**
- "consistently improves across the evaluated seeds and sensitivity views", **không** "statistically significant".
- Quy tắc "dương ở mọi seed trên cả 3 góc nhìn" gọi là **consistency criterion**, không phải kiểm định.
- KTC: *conditional on the trained checkpoints and the fixed fold assignment; they do not capture training or design variability.*
- Fusion: *under our setting, concatenation-based fusion gives no measurable advantage over probability averaging*; không kết luận về gated/attention fusion (không thử).
- Không gộp hai bộ dữ liệu thành một UA.

## Bố cục và độ dài

| Mục | Trang | Nội dung |
|---|---|---|
| Abstract | 0,2 | Câu hỏi, hai bộ dữ liệu, 3 đóng góp kèm số |
| 1. Introduction | 0,55 | SER ngôn ngữ ít tài nguyên; ghép SSL đã có (Wang 2022, Atmaja & Sasou 2023, PARROT 2025, Wu 2023), nên đóng góp nằm ở **độ tin cậy của kết luận**; định nghĩa thực nghiệm của tính bổ sung; 3 đóng góp |
| 2. Related work | 0,4 | Ghép nhiều encoder SSL cho SER; SER tiếng Việt và tiếng Thái; độ lệch do seed trong SER/speech; danh sách EmoSet++ (vì sao không dùng các bộ phổ biến) |
| 3. Setup | 0,85 | 3.1 Hai bộ dữ liệu (bảng nhỏ: số câu, người nói, phân bố; speaker 0 ở ViSEC; lọc THAI-SER theo paper gốc); vì sao fold 0 của ViSEC chỉ có speaker 0 (42% > 20% một fold). 3.2 Encoder: checkpoint, lớp train/đóng băng, số tham số, xử lý câu < 3 s; nói rõ hai encoder không fine-tune cùng mức. 3.3 Gộp frame (ngắn). 3.4 Ghép: trung bình xác suất (chính), concatenation trên encoder đóng băng (in-sample) và độ nhạy trên người nói chưa thấy, gọi đúng tên hai điều kiện; B3r = cùng checkpoint. 3.5 Protocol: UA gộp, ba góc nhìn, bootstrap ghép cặp theo người nói, seed thay đổi gì, quy tắc nhất quán |
| 4. Results | 1,35 | 4.1 Tính bổ sung mức dự đoán, hai bộ dữ liệu, **có đối chứng ensemble cùng encoder** (trung tâm). 4.2 Seed: kết luận từ một seed so với nhiều seed (Hình 1), cả hai bộ. 4.3 Fusion đặc trưng và các cách ghép khác (ngắn, kết quả âm). 4.4 Mức tăng đến từ đâu: tỉ lệ bất đồng, sửa đúng so với làm sai, phân bố theo người nói. 4.5 Gộp frame (1/4 trang, kết quả âm) |
| 5. Discussion, limitations | 0,4 | Mức tăng nhỏ là hiệu của hai dòng lớn; ViSEC hồi cứu, THAI-SER xác nhận; số seed; chỉ một cặp encoder; THAI-SER thiếu encoder base tiếng Thái; nhãn ViSEC không nhất quán |
| 6. Conclusion | 0,15 | |

## Bảng và hình (main text)
| | Nội dung | Nguồn |
|---|---|---|
| Bảng 1 | UA gộp từng hệ thống (encoder đơn, trung bình xác suất, ensemble hai seed cùng encoder), theo seed, mean ± SD; **cột toàn bộ và cột fold 0, 2, 3, 4 đặt cạnh nhau** (theo review); hai khối ViSEC / THAI-SER | `step5_seed_*.csv`, THAI-SER (chưa có) |
| Bảng 2 | Các cặp so sánh chính: chênh lệch theo seed, mean ± SD, số seed có KTC > 0, kết luận theo quy tắc nhất quán | như trên + `pilot_ab_pairs.csv` |
| Hình 1 | Chênh lệch từng seed + KTC (đã có cho ViSEC: [fig1](figures/fig1_seed_differences.png)); thêm THAI-SER | script 32 |
| Hình 2 | Sửa đúng / làm sai và thay đổi ma trận nhầm lẫn khi ghép | `error_analysis_*.csv` |

## Đưa xuống phụ lục hoặc bỏ khỏi bản 4 trang
- Đối chứng wav2vec2 tiếng Việt so với tiếng Anh: **kết quả sơ bộ** (seed 1, 2 đã chạy xong, sẽ có 3 seed); không đưa vào abstract, không claim nhân quả về ngôn ngữ.
- Phân tích theo giới tính (hậu kiểm, nhãn không nhất quán ở 8 người nói).
- Bảng đầy đủ B0–B4, H-ex, H-vi, B3r; recall theo lớp kèm KTC.
- Số đo cosine của phần đệm: một câu trong 3.3 hoặc 4.5.

## Việc còn thiếu trước khi viết bản đầy đủ
| Việc | Trạng thái |
|---|---|
| ViSEC seed 3, 4 (B0, B0', B1, B2) | đang chạy trên Kaggle |
| ViSEC wav2vec2-en seed 1, 2 | xong; cần tính B3-en, trích đặc trưng cho B4-en |
| Ensemble hai seed cùng encoder: chốt cách báo cáo (cặp seed nào, mốc nào) **trước khi** có seed 3, 4 | cần chốt |
| THAI-SER: tải dữ liệu, kiểm tra pipeline (probe, xáo nhãn, nghe thử), rồi 3 seed | code đang viết |
| Wu et al. 2023 (PDF), trích dẫn ViSEC, THAI-SER, ExHuBERT, wav2vec2, HuBERT, các checkpoint | cần PDF từ người dùng |
| Xác nhận hạn Interspeech 2027 và template | cần kiểm tra trang chính thức |
| Nhóm tự viết lại theo giọng của mình; mục khai báo dùng AI | trước khi nộp |
