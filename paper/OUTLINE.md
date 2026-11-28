# Dàn ý bản nháp paper (28/11/2026)

Dựa trên kết quả ở [PROPOSAL.md](PROPOSAL.md) mục 5.3–5.7. Khung 4 trang + tài liệu tham khảo (khổ Interspeech/workshop speech). Câu chốt của mỗi phần viết sẵn bằng tiếng Anh để đưa thẳng vào bản nháp.

## Tên và câu chuyện

**Tên đề xuất:** *Emotion-Oriented and Vietnamese-Pretrained Speech Representations Are Complementary, but Single-Seed Evaluation Can Hide It*
(tên cũ trong PROPOSAL vẫn dùng được: *Investigating Complementarity Between Emotion-Oriented and Vietnamese-Pretrained Speech Representations for Speaker-Independent Emotion Recognition*)

**Câu chuyện, 4 ý (theo 3 seed):**
1. Ghép ExHuBERT với wav2vec2-base-vi hơn model đơn mạnh hơn khoảng 1–1,5 điểm UA, ở mức dự đoán (B3 − B2 = +0,014 ± 0,010) và mức embedding (B4 − H-vi = +0,012 ± 0,004); dương ở mọi seed, khi bỏ speaker 0 và trên 4 fold không dùng để chọn cấu hình.
2. Trung bình xác suất là đủ: trên cùng checkpoint encoder đóng băng, concatenation + MLP không hơn (B4 − B3r = −0,004 ± 0,011).
3. Sửa phần đệm thay đổi biểu diễn rõ (nhất là encoder group norm) nhưng không đổi UA một cách nhất quán sau fine-tune, và không đổi kết luận về tính bổ sung.
4. Độ lệch do seed (SD tới 0,017) cùng cỡ các hiệu ứng; chỉ với seed 42, ba kết luận đã có thể bị viết ngược (sửa phần đệm giúp; tính bổ sung biến mất khi gộp frame đúng; không có tính bổ sung ở mức embedding).

**Insight mục tiêu cũ** ("tính bổ sung nhạy với cách gộp frame") **không được ủng hộ**; paper nói thẳng điều này.

## Abstract (≈ 200 từ)
Bài toán → hai loại pretrain → protocol theo người nói, 5 fold, 3 seed, bootstrap theo người nói → 4 ý trên kèm số → thông điệp phương pháp.

## 1. Introduction (≈ 0,6 trang)
- SER tiếng Việt ít dữ liệu; encoder SSL tiếng Việt (wav2vec2-base-vi) và encoder hướng cảm xúc (ExHuBERT) có sẵn; câu hỏi tự nhiên là chúng có bổ sung nhau không.
- Ghép model SSL cho SER đã có nhiều (Wang 2022, PARROT 2025, Atmaja & Sasou 2023), kể cả ghép encoder cảm xúc với encoder một ngôn ngữ, nên **không** tuyên bố ghép là mới.
- Điều còn thiếu: (i) so trung bình xác suất với fusion đặc trưng trên **cùng** checkpoint; (ii) ảnh hưởng của phần đệm/gộp frame; (iii) báo cáo bất định theo người nói và theo seed tách riêng; (iv) ngôn ngữ có thanh điệu, chia theo người nói.
- Định nghĩa thực nghiệm: *We operationalize complementarity as a measurable improvement from combining representations beyond the stronger individual encoder, under matched speaker-independent evaluation.*
- Đóng góp (3 gạch đầu dòng, động từ "investigate/evaluate", không "propose").

## 2. Related work (≈ 0,4 trang)
- Ghép nhiều encoder SSL cho SER: Wang 2022 (gated), PARROT, Atmaja & Sasou 2023.
- SER tiếng Việt: ViSEC và các baseline của nó.
- Đánh giá theo người nói, độ lệch do seed trong SER (nếu tìm được 1–2 bài).
- **Thiếu:** Wu et al. APSIPA 2023 (cần PDF), trích dẫn ViSEC, ExHuBERT, wav2vec2, HuBERT, checkpoint `nguyenvulebinh/wav2vec2-base-vi`.

## 3. Experimental setup (≈ 0,9 trang)
- **Dữ liệu:** ViSEC, 5.280 câu, 147 người nói, 4 lớp. Speaker 0 chiếm 2.217 câu (42%); 35 người nói chỉ có 1 lớp; nhãn giới tính/giọng không nhất quán ở 8 người nói.
- **Fold:** 5 fold theo người nói; fold 0 = speaker 0. 15% người nói train làm validation, rút theo seed.
- **Encoder và gộp frame:** ExHuBERT (layer norm) với `attention_mask` + masked mean; wav2vec2-base-vi (group norm) chạy từng câu không đệm. Mốc cũ: trung bình trên câu đã đệm.
- **Hệ thống:** bảng ID B0, B1, B0', B2, B2', B3, H-*, B4, B3r (rút gọn từ PROPOSAL §4).
- **Fusion đặc trưng:** encoder fold đóng băng; z-score; MLP 1 lớp ẩn; 1 epoch chốt trên fold 1 seed 42; train trên người nói train (chính) và người nói validation (độ nhạy). Đối chứng H-vi, H-ex train y hệt.
- **Protocol thống kê:** UA gộp; bootstrap theo người nói 1.000 lần; 3 góc nhìn (toàn bộ, bỏ speaker 0, fold 0/2/3/4); 3 seed; quy tắc "A hơn B" chốt trước (§3.6). Ghi rõ đây là mô tả độ nhất quán, không phải kiểm định.

## 4. Results (≈ 1,4 trang)
- **4.1 Padding and pooling.** Bảng 1 (UA theo seed, mean ± SD). B1 − B0 +0,012 ± 0,007 (có xu hướng); B2 − B0' +0,004 ± 0,014 (đổi dấu). Một câu về số đo cosine ở bước 1 (biểu diễn thay đổi nhưng UA không theo).
- **4.2 Complementarity at the prediction level.** B2' − B0' và B3 − B2, cả hai qua quy tắc. **Hình 1:** chênh lệch theo từng seed, 3 góc nhìn, có KTC (cho thấy seed 42 nằm ở đâu).
- **4.3 Feature-level fusion.** Bảng 2: B4, H-vi, B2r, B3r theo seed; B4 − H-vi, B4 − B2r, B4 − B3r, H-vi − B2r; dòng độ nhạy.
- **4.4 Where the gain comes from.** Recall theo lớp (bớt đoán sang "sad"); bất đồng 34% và oracle 0,70–0,73; sửa/làm sai ~400/~350 câu; lợi ích phân bố trên nhiều người nói, không ở speaker 0. Giới tính chỉ một câu, ghi là hậu kiểm.
- **4.5 Vietnamese vs English encoder.** Chỉ seed 42 (xem "Khoảng trống" dưới).

## 5. Discussion and limitations (≈ 0,4 trang)
- Mức tăng nhỏ (1–1,5 điểm) và là hiệu của hai dòng lớn (sửa ~400, làm sai ~350), nên một seed không đủ.
- Fusion đặc trưng không hơn: thông tin bổ sung đã có trong dự đoán; một MLP trên vector gộp không khai thác thêm. Không thử gated/cross-attention (lý do ghi rõ).
- Giới hạn: 3 seed; 1 bộ dữ liệu; một cặp encoder; speaker 0; epoch chốt trên fold 1; đặc trưng in-sample ở phương án chính; nhãn giới tính/giọng không sạch.

## 6. Conclusion (≈ 0,15 trang)

## Bảng và hình (tối đa 2 bảng + 2 hình cho 4 trang)
| | Nội dung | Nguồn |
|---|---|---|
| Bảng 1 | Hệ thống × seed (UA gộp, mean ± SD, bỏ spk 0, fold 0/2/3/4) | `step5_seed_systems.csv` |
| Bảng 2 | Các cặp chính: chênh lệch theo seed, mean ± SD, quy tắc 3.6 (gồm cả B4) | `step5_seed_pairs.csv`, `step5_fusion_seed_pairs.csv` |
| Hình 1 | Chênh lệch từng seed + KTC cho B1−B0, B2−B0', B3−B2, B4−H-vi, B4−B3r | như trên |
| Hình 2 | Thay đổi recall theo lớp hoặc ma trận nhầm lẫn B3r − B2r | `error_analysis_classes.csv` |

## Khoảng trống cần quyết trước khi viết
1. **Đối chứng tiếng Anh chỉ có seed 42** (B3-en, B4-en). Đóng góp "encoder tiếng Việt hữu ích hơn encoder tiếng Anh cùng kiến trúc" hiện dựa trên 1 seed. Hai lựa chọn: (a) chạy wav2vec2-en seed 1, 2 (~10 giờ GPU, quota tuần sau) rồi trích đặc trưng; (b) hạ xuống thành kết quả phụ, ghi "1 seed".
2. **Wu et al. APSIPA 2023:** cần PDF trước khi viết related work.
3. **Hội nghị đích và khổ giấy** (quyết định độ dài, LaTeX template).
