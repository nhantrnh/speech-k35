# Proposal paper (bản nháp 6, 25/11/2026)

**Hướng:** nghiên cứu thực nghiệm về tính bổ sung giữa biểu diễn hướng cảm xúc (ExHuBERT) và biểu diễn pretrain tiếng Việt cho SER tiếng Việt, đánh giá theo người nói. **Không** đề xuất phương pháp fusion mới.

**Tên tạm:** *Investigating Complementarity Between Emotion-Oriented and Vietnamese-Pretrained Speech Representations for Speaker-Independent Emotion Recognition*

**Câu hỏi nghiên cứu:** *Does emotion-oriented pretraining provide information complementary to language-specific acoustic pretraining under speaker-independent evaluation, and how much of the gain survives when temporal representations are aggregated correctly?* Câu hỏi có ba lớp:
1. **Tính bổ sung:** hai loại pretrain có thật sự bổ sung thông tin cho nhau không?
2. **Tính đúng của biểu diễn theo thời gian:** kết quả có bị ảnh hưởng bởi phần đệm và cách gộp frame không?
3. **Tổng quát hoá:** lợi ích có còn khi đánh giá trên người nói chưa thấy không?

**Định nghĩa "tính bổ sung" (theo nghĩa thực nghiệm):** *We operationalize complementarity as a measurable improvement from combining representations beyond the stronger individual encoder, under matched speaker-independent evaluation.* Paper **không** tuyên bố hai biểu diễn mã hoá hai nguồn thông tin độc lập. Mỗi loại bằng chứng chỉ cho biết một điều:

| Bằng chứng | Điều nó thực sự cho biết |
|---|---|
| Hai model sai ở các câu khác nhau | Hai model có hành vi dự đoán khác nhau |
| Trung bình xác suất hơn model mạnh hơn | Kết hợp **dự đoán** có ích |
| Fusion đặc trưng hơn trung bình xác suất | Bộ phân loại khai thác được **kết hợp embedding** tốt hơn |
| Đối chứng tiếng Anh cùng kiến trúc | Encoder tiếng Việt hữu ích hơn **một** encoder tiếng Anh cùng kiến trúc trong bài toán này |

Phân tích lỗi theo lớp và theo người nói dùng để **giải thích** mức cải thiện, không để chứng minh cơ chế.

**Insight mục tiêu (nếu dữ liệu ủng hộ):** *the apparent complementarity between emotion-oriented and language-specific speech representations is sensitive to temporal aggregation and speaker composition.* Đây là câu chuyện của paper, không phải "ghép hai model và tăng UA".

**Giới hạn của bằng chứng hiện có:**
- Hai model sai ở những câu khác nhau **không đồng nghĩa** biểu diễn của chúng bổ sung thông tin cho nhau.
- Trung bình xác suất tốt hơn từng model **không chứng minh** fusion ở mức đặc trưng tốt hơn.
- Fusion đặc trưng tốt hơn trung bình xác suất cũng **chưa tự chứng minh** tính bổ sung theo nghĩa cơ chế. Cần xem cùng lúc kết quả fusion, ablation và phân tích lỗi theo lớp và theo người nói.
- Mọi kết luận chỉ giới hạn trong cặp encoder, bộ dữ liệu, protocol và cấu hình đã thử.

*Thay đổi ở bản nháp 6 (theo review bản 5):* định nghĩa tính bổ sung theo nghĩa thực nghiệm; xử lý fold 1 như fold đã tham gia chọn cấu hình; quy tắc qua seed chuyển thành mô tả độ nhất quán, không phải kiểm định; đối chứng tiếng Anh diễn đạt theo "hữu ích hơn", không theo nhân quả về ngôn ngữ; thêm seed trước B5/B6.

*Thay đổi ở bản nháp 5 (so với bản 4, 01/11):* đổi tên và câu hỏi theo hướng nghiên cứu thực nghiệm; sửa các chênh lệch thành chênh lệch UA gộp (khớp với KTC); thêm đối chứng ghép với wav2vec2 tiếng Anh và kết quả bước 2; B1/B2 dùng `masked_mean` làm biến thể chính; thêm quy tắc gộp kết quả qua seed, báo cáo theo fold và theo lớp, bảng kịch bản kết luận; bỏ B7.

## 1. Tín hiệu sơ bộ (chia theo người nói, cùng fold, 1 seed)

| Tín hiệu | Mức chắc chắn | Ghi chú |
|---|---|---|
| wav2vec2-base-vi hơn wav2vec2-base-en: +0,044 UA gộp [+0,008; +0,062], thắng 5/5 fold | Khá chắc | Pretrain đúng ngôn ngữ có ích |
| Trung bình xác suất ExHuBERT + wav2vec2-vi: UA 0,622, +0,032 UA gộp so với ExHuBERT [+0,012; +0,043], thắng 5/5 fold | Có tiềm năng | 11,5% câu chỉ ExHuBERT đúng, 13,5% câu chỉ wav2vec2-vi đúng. Quyết định ghép đưa ra sau khi thấy kết quả |
| **Đối chứng:** ExHuBERT + wav2vec2-**en**, cùng cách ghép: +0,007 [−0,008; +0,021], thắng 3/5 fold | Có tiềm năng | Trong thiết lập này, ghép với encoder tiếng Việt hữu ích hơn ghép với encoder tiếng Anh cùng kiến trúc. Chưa phải bằng chứng nhân quả về ngôn ngữ. Cũng tính sau khi thấy kết quả ([diagnose_exhubert_w2v2en.txt](../code/results/diagnose_exhubert_w2v2en.txt)) |
| Câu ≤ 1,5 giây có UA thấp nhất (ExHuBERT 0,543, so với 0,594 cho câu 2–3 giây) | Cần kiểm tra | Có thể do phần đệm, cũng có thể câu ngắn vốn khó hơn |
| Model app, 304 câu < 3 giây của speaker 2 và 15: không đệm 0,616, đệm như lúc train 0,585; B − A = −0,032 [−0,075; +0,010] | Yếu | 2 người nói, KTC theo câu nên còn lạc quan ([short_ua_A_vs_B.csv](../code/results/short_ua_A_vs_B.csv)) |
| **Bước 2, fold 1:** attention pooling **không hơn** mean pooling (ExHuBERT 0,633 so với 0,657; wav2vec2-vi 0,613 so với 0,623) | Tín hiệu âm, 1 fold | Một fold có khoảng 40 người nói; chưa thử `masked_mean` |

**Các tín hiệu trên lấy từ lượt chạy cũ (chọn epoch theo validation, đệm như cũ). Kết quả theo protocol mới ở mục 5.3; sau khi sửa phần đệm, ghép không còn hơn rõ model đơn mạnh hơn.**

**Phân tích sơ bộ, không đưa vào bảng kết quả chính.** Nếu chọn đúng model cho từng câu thì đạt 71%. Con số này giả định đã biết nhãn đúng, nên chỉ là *oracle upper bound*.

## 2. Đóng góp dự kiến

1. **Representation complementarity:** an empirical investigation, under the operational definition above, of whether combining emotion-oriented and Vietnamese-pretrained speech representations improves speaker-independent Vietnamese SER beyond the stronger encoder; the comparison with an architecture-matched English-pretrained encoder examines whether the Vietnamese-pretrained encoder provides greater utility in this setting.
2. **Temporal representation validity:** a controlled analysis of how zero-padding and frame pooling change utterance representations and downstream results, described per encoder configuration (layer-norm vs group-norm feature extractor), and of whether conclusions about fusion survive correct aggregation. The cosine measurements so far (3 utterances, pretrained weights) are diagnostic only; B1/B2 test whether the effect reaches UA.
3. **Reproducible speaker-independent evaluation:** speaker-grouped folds, per-fold and per-class reporting, a separate account of speaker-sampling and training (seed) uncertainty, and the influence of one dominant speaker.

**Cách diễn đạt:**
- Dùng "investigate/evaluate", **không dùng "develop"/"propose"**, vì các kỹ thuật (concatenation, gating, cross-attention, masked pooling) đều đã có.
- Phát hiện về phần đệm gắn với **cấu hình** encoder, không gắn với tên model: encoder dùng group norm ở phần trích đặc trưng (`feat_extract_norm=group`, ví dụ checkpoint `nguyenvulebinh/wav2vec2-base-vi`) bị ảnh hưởng nặng; encoder dùng layer norm (ExHuBERT) thì mask sửa được hoàn toàn. Ghi rõ checkpoint đã thử.
- Kết quả âm vẫn có giá trị nếu protocol chặt và có phân tích vì sao (mục 4.1).

## 3. Protocol

### 3.1 Chỉ số và cách báo cáo

| Vai trò | Chỉ số |
|---|---|
| **Chính** | UA gộp trên toàn bộ dự đoán out-of-fold |
| Phụ | UA trung bình 5 fold (mỗi fold trọng số ngang nhau) |
| **Theo fold** | UA của từng fold và **chênh lệch giữa hai hệ thống ở từng fold**, không chỉ số fold thắng |
| **Theo lớp** | Recall từng lớp, đặc biệt angry (fold 0 có 39% angry, các fold khác khoảng 20%) |
| Speaker 0 | UA riêng speaker 0; UA gộp bỏ speaker 0 |
| So sánh 2 model | Chênh lệch UA gộp; KTC 95% bằng paired bootstrap theo người nói (mục 3.6) |
| Độ ổn định | Mean ± SD qua 3 seed (5 nếu còn quota); chênh lệch giữa hai phương pháp **trên cùng seed** |
| **Bỏ fold đã dùng để chọn** | UA gộp và chênh lệch trên fold 0, 2, 3, 4 (bỏ fold 1, mục 3.3) |

- Mọi bảng báo cáo đủ các dòng trên, kể cả khi chúng cho kết luận khác nhau. Không chọn chỉ số theo kết quả đẹp.
- **Hai nguồn bất định được trình bày riêng:**
  - KTC bootstrap theo người nói đo bất định do **tập người nói quan sát được**, với dự đoán out-of-fold đã có. Nó không phản ánh bất định do cách chia fold hay do quá trình train.
  - Độ lệch qua 3 seed đo bất định do **train** (khởi tạo, thứ tự batch, chọn validation).

### 3.2 Fold và speaker 0
- Fold chia bằng StratifiedGroupKFold theo người nói, ghi cố định trong `code/results/folds_visec.csv`.
- Speaker 0 có 2.217 câu (42% dữ liệu), đủ 4 lớp, giữ 58% số câu angry. Vì chia theo người nói, **speaker 0 luôn nằm một mình trong fold 0**.
- ExHuBERT: UA riêng speaker 0 là 0,516; UA gộp bỏ speaker 0 là 0,615.
- **Rủi ro chính của thiết kế:** UA gộp chịu ảnh hưởng rất lớn từ một người nói. Mọi kết luận "hơn" phải kiểm tra thêm: mức tăng có còn ở UA bỏ speaker 0 và ở các fold 1–4 không. Nếu mức tăng chỉ có ở speaker 0, kết luận ghi đúng như vậy.
- **Giới hạn external validity:** chỉ có một bộ dữ liệu tiếng Việt có nhãn công khai đủ lớn. Paper nêu rõ giới hạn này; chưa có bộ thứ hai để đánh giá chéo.

### 3.3 Chọn epoch (chốt trước khi chạy thí nghiệm chính)
- UA validation gần như không dự báo được UA test: tương quan −0,06 với ExHuBERT, −0,68 với wav2vec2-vi. Validation chỉ có 16–21 người nói. Vì vậy dùng **số epoch cố định**, không chọn checkpoint theo validation.
- **Số epoch đã chốt ở bước 2 (01/11), theo UA validation của fold 1:**
  - ExHuBERT: **4 epoch** (validation 0,547 ở cả 4 và 6 epoch; chọn số nhỏ hơn).
  - wav2vec2-base-vi: **9 epoch** (validation 0,562 so với 0,537 ở 6 epoch).
  - **Hạn chế thật, không chỉ là ghi chú:** lượt chạy thử này có in UA test của fold 1, và người chọn đã nhìn thấy số đó. Kết quả fold 1 vì vậy **không còn hoàn toàn độc lập** với quá trình chọn cấu hình.
  - **Cách xử lý:**
    - Giữ nguyên số epoch đã chốt, để không tiếp tục điều chỉnh theo test.
    - Trong mọi bảng, đánh dấu fold 1 là fold đã tham gia chọn cấu hình.
    - Báo cáo thêm UA gộp và chênh lệch trên **4 fold còn lại (0, 2, 3, 4)**, nơi test chưa được dùng để chọn gì. Kết luận chính phải đứng được trên 4 fold này.
    - Độ nhạy ±1 epoch đo trên 4 fold này.
    - Nếu còn thời gian: chọn epoch bằng validation lồng (nested), độc lập với mọi fold test.
- Từ đây **không đổi số epoch sau khi xem kết quả test**. Mọi fold, seed và biến thể pooling/fusion của cùng encoder dùng chung số epoch đó.
- Module fusion (encoder đóng băng) có số epoch riêng, chốt bằng cùng quy tắc trên fold 1 trước khi chạy 5 fold.
- Nếu còn quota: độ nhạy ±1 epoch cho cấu hình chính.

### 3.4 Baseline nhãn theo người nói (khi so với các bài chia theo câu)
- **Speaker-identity-based label-prior baseline**: mỗi câu test được đoán bằng lớp nhiều nhất của người nói đó trong **nhãn train**; người nói chưa thấy thì dùng lớp phổ biến nhất của train. Không dùng nhãn test.
- Chia theo câu: UA 0,453 ± 0,011; bỏ speaker 0 còn 0,529. Chia theo người nói: UA = 0,25.

### 3.5 Các bài liên quan
- Bài gốc ViSEC (ICASSP 2024) chia theo câu, 80/10/10. ViP-VL ghi 5 fold, không nói chia theo gì. EmoDim không công bố cách chia.
- **Ghép nhiều model pretrain cho SER đã có người làm.** Hai bài gần nhất đã đọc toàn văn (25/11, ghi chú: [related_work_notes.md](related_work_notes.md)); các bài còn lại mới đọc tóm tắt:
  - [Wang et al. 2022, arXiv 2211.08237](https://arxiv.org/abs/2211.08237): gộp Allosaurus, wav2vec, GE2E, BYOL, MFCC bằng multi-gating; IEMOCAP, EmoDB, CaFE chia ngẫu nhiên. Không có encoder cảm xúc, encoder theo ngôn ngữ, đối chứng ngôn ngữ, trung bình xác suất hay phân tích phần đệm.
  - [Atmaja & Sasou, APSIPA 2023, arXiv 2309.11014](https://arxiv.org/abs/2309.11014) (đọc toàn văn 25/11): **trùng nhiều nhất.** Lấy trung bình dự đoán của 9 encoder đóng băng, gồm một wav2vec2 **đã fine-tune cho cảm xúc** và các XLS-R **đã fine-tune riêng cho tiếng Anh hoặc Tây Ban Nha**; chia theo người nói; hồi quy emotion share. Không có đối chứng cùng kiến trúc khác ngôn ngữ, không so các cách ghép, không nhắc phần đệm.
  - [PARROT, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/phukan25e_interspeech.html): ghép hai model SSL đóng băng (Mamba và Transformer, tiếng Anh hoặc MMS) bằng Hadamard + optimal transport; baseline duy nhất là concatenation; CREMA-D, EMO-DB, MESD, 5 fold không nói chia theo người nói. Không có encoder cảm xúc, đối chứng ngôn ngữ, trung bình xác suất hay phân tích phần đệm. Trên MESD không fusion nào hơn model đơn.
  - Wu et al., *Investigation of ensemble of self-supervised models for speech emotion recognition*, APSIPA ASC 2023, tr. 988–995. **Chưa đọc được** (chỉ có trên IEEE Xplore); cần tải PDF thủ công.
  - [HuMP-CAT, arXiv 2501.10408](https://arxiv.org/html/2501.10408v1): HuBERT + MFCC + prosody, cross-attention.
  - [Phukan et al., Interspeech 2024](https://arxiv.org/abs/2402.01579): biểu diễn cận ngôn ngữ cho SER ngoài tiếng Anh.
- **Kết quả đọc toàn văn (25/11):** cả Wang et al. 2022 và PARROT đều **không** trả lời câu hỏi của paper: không có encoder fine-tune cho cảm xúc, không có encoder riêng cho một ngôn ngữ, không có đối chứng ngôn ngữ, không đánh giá theo người nói, không so với trung bình xác suất, không nhắc phần đệm hay mask. **Sau khi đọc thêm Atmaja & Sasou 2023: đóng góp 1 phải thu hẹp.** Ghép (kể cả lấy trung bình dự đoán) encoder cảm xúc với encoder chuyên ngôn ngữ, đánh giá theo người nói, **đã có**. Điểm mới còn lại: (1) đối chứng cùng kiến trúc, chỉ khác ngôn ngữ pretrain; (2) trung bình xác suất so với fusion đặc trưng trên cùng checkpoint đóng băng; (3) ảnh hưởng của phần đệm và cách gộp frame; (4) tiếng Việt có thanh điệu, báo cáo theo fold, lớp và người nói lớn. **Trùng lặp phải ghi nhận:** ghép model pretrain đóng băng cho SER, trung bình dự đoán, concatenation, gated fusion. Chi tiết: [related_work_notes.md](related_work_notes.md). Còn Wu et al. 2023 chưa đọc.
- Điểm mới dự kiến (sau bước 2b): đối chứng tiếng Anh cùng kiến trúc; so sánh trung bình xác suất với fusion đặc trưng trên cùng checkpoint; tách được tác dụng của phần đệm và cách gộp frame; tiếng Việt, đánh giá theo người nói. Bản thân việc ghép encoder cảm xúc với encoder theo ngôn ngữ **không** còn là điểm mới.

### 3.6 Khoảng tin cậy và quy tắc kết luận
**Bootstrap theo người nói (mỗi seed):**
1. Gộp dự đoán out-of-fold của A và B trên cùng tập câu.
2. Lặp 1.000 lần: lấy mẫu **có hoàn lại** 147 người nói; đưa **toàn bộ câu** của mỗi người được chọn vào mẫu; tính UA(A), UA(B) và chênh lệch **trên cùng mẫu**.
3. KTC 95% là phân vị 2,5% và 97,5%.

- Đại lượng ước lượng: UA theo trọng số câu. Không dùng UA theo trọng số người nói, vì 35 người nói chỉ có 1 lớp.
- Code: [20_compare_finetune.py](../code/scripts/20_compare_finetune.py), [diagnose_preds.py](../code/scripts/diagnose_preds.py).

**Báo cáo qua seed (chốt trước):**
- Với mỗi cặp so sánh, báo cáo:
  - chênh lệch UA gộp của **từng seed**;
  - **mean ± SD của chênh lệch** qua các seed (bất định do train);
  - KTC bootstrap theo người nói của từng seed, gọi đúng tên là **bất định theo tập người nói**, không phải kiểm định độ ổn định qua seed.
- Hai nguồn bất định không được gộp thành một phép kiểm định. Số seed có KTC không chứa 0 chỉ được dùng như **mô tả độ nhất quán**, ghi rõ đó không phải kiểm định thống kê.
- Cách viết kết luận: "A hơn B" chỉ khi chênh lệch dương ở mọi seed trên cả ba góc nhìn: toàn bộ câu, 4 fold không dùng để chọn cấu hình (mục 3.3), và UA bỏ speaker 0 (code 29, 30, 33 cài đúng ba góc này; câu chữ sửa ngày 29/11 cho khớp code); kèm đủ các con số trên để người đọc tự đánh giá. Trường hợp khác viết là "có xu hướng" hoặc "không khác biệt", kèm số.
- Số seed: 3 là tối thiểu do giới hạn GPU; **5 seed** cho cấu hình chính nếu còn quota. Paper ghi rõ 3 seed chưa đủ để nói nhiều về độ ổn định.
- Không chọn seed tốt nhất để phân tích sâu; phân tích lỗi dùng seed 42 (seed của mọi kết quả hiện có), ghi rõ.
- Trước khi có đủ seed, mọi kết luận ghi là "1 seed, tạm thời".

## 4. Ablation

Mỗi cặp so sánh chỉ đổi **một** yếu tố. Mọi dòng dùng cùng fold, cùng số epoch đã chốt (mục 3.3).

| ID | Encoder | Gộp frame | Fusion | Trả lời câu hỏi | Ưu tiên |
|---|---|---|---|---|---|
| B0 | ExHuBERT | trung bình (đệm, như cũ) | — | mốc | Rất cao |
| B0' | wav2vec2-base-vi | trung bình (đệm, như cũ) | — | mốc | Rất cao |
| B1 | ExHuBERT | `masked_mean` (mask, chỉ frame thật) | — | B1 so với B0: sửa phần đệm có giúp? | Rất cao |
| B2 | wav2vec2-base-vi | `masked_mean` (không đệm) | — | B2 so với B0': hiệu quả có nhất quán giữa hai cấu hình norm? | Rất cao |
| B2' | B0 + B0' | như B0, B0' | trung bình xác suất | mốc fusion (0,622), chạy lại theo số epoch mới | Cao |
| B3 | B1 + B2 | như B1, B2 | trung bình xác suất | B3 so với B2': sửa phần đệm có giúp khi ghép? | Cao |
| B4 | ExHuBERT + wav2vec2-vi (đóng băng, từ B1, B2) | như B1, B2 | concatenation + MLP | B4 so với B3: fusion đặc trưng có hơn trung bình xác suất? | Rất cao |
| B4-en | ExHuBERT + wav2vec2-**en** | như B4 | như B4 | đối chứng: encoder tiếng Việt có hữu ích hơn encoder tiếng Anh cùng kiến trúc khi ghép? | Cao |
| B5 | như B4 | như B4 | gated fusion | B5 so với B4: fusion thích nghi có hơn? | Trung bình |
| B6 | như B4 | như B4 | cross-attention | B6 so với B4: tương tác giữa hai biểu diễn có cần? | Trung bình |
| B1a, B2a | như B1, B2 | attention có mask | — | attention có hơn `masked_mean`? | Thấp (bước 2 cho tín hiệu âm) |

**Ghi chú:**
- **`masked_mean` là biến thể chính của B1/B2**, vì nó chỉ sửa phần đệm, đúng một yếu tố. Attention pooling (B1a/B2a) thêm tham số mới và đã cho tín hiệu âm ở bước 2, nên chỉ chạy nếu còn quota.
- **B2', B3 không tốn GPU train thêm:** chỉ ghép dự đoán.
- **B4-en** cần wav2vec2-base-en chạy lại theo protocol mới (cùng cách xử lý phần đệm như B2). Thiếu dòng này thì không tách được "encoder tiếng Việt" khỏi "thêm một encoder bất kỳ".
- **Giới hạn của B4-en:** hai checkpoint khác nhau không chỉ ở ngôn ngữ mà còn ở dữ liệu pretrain (độ lớn, chất lượng), quy trình pretrain và chất lượng biểu diễn âm học nói chung. Vì vậy B4 hơn B4-en chỉ cho phép viết: *the Vietnamese-pretrained encoder provides greater utility than an architecture-matched English-pretrained counterpart in this Vietnamese SER setting*. Không viết "chứng minh lợi ích đến từ ngôn ngữ".
- **Bỏ B7 (encoder tiếng Việt lớn hơn).** PhoWhisper và wav2vec2-large-vi có mục tiêu pretrain khác nhau; thêm vào làm paper trả lời thêm câu hỏi về kiến trúc thay vì tập trung vào tính bổ sung. Để dành cho bài sau.
- **Xử lý phần đệm** (theo kết quả bước 1, mục 5.1):
  - ExHuBERT (layer norm): truyền `attention_mask`, chỉ gộp trên frame thật.
  - wav2vec2 (group norm): **không đệm**; mỗi câu chạy forward riêng, cộng dồn gradient.
  - Số frame hợp lệ tính bằng `_get_feat_extract_output_lengths`. Không thêm VAD.
- **Fusion, phương án A (chính):** đóng băng encoder đã fine-tune của B1 và B2 ở từng fold, chỉ train module fusion và đầu phân loại. B3 và B4 dùng **cùng checkpoint encoder**, nên B4 − B3 phản ánh tác dụng của fusion đặc trưng, không lẫn với tác dụng của việc train chung. Lưu checkpoint từng fold (khoảng 0,7 GB mỗi fold với ExHuBERT) trên Kaggle output.
- **Thiết kế B4 chốt trước khi có kết quả (26/11):**
  - Đặc trưng: vector gộp mà đầu phân loại của checkpoint từng fold nhìn thấy (ExHuBERT: đầu ra projector, `masked_mean`; wav2vec2: last hidden state, không đệm), chạy nguyên câu như lúc test ([26_extract_fold_features.py](../code/scripts/26_extract_fold_features.py)). Script dừng nếu fold test không ra lại dự đoán của bước 3.
  - Đầu fusion ([27_fusion.py](../code/scripts/27_fusion.py)): z-score theo từng encoder, nối lại, Linear(d, 256) – ReLU – Dropout 0,3 – Linear(256, 4); cross-entropy có trọng số lớp, AdamW (lr 1e-3, weight decay 1e-2), batch 64, seed 42.
  - **Đối chứng bắt buộc:** cùng loại đầu nhưng chỉ một encoder (H-ex, H-vi, H-en), train y hệt. B4 − H-vi tách tác dụng của việc ghép khỏi tác dụng của việc train lại đầu. B3 tính lại từ xác suất của **cùng** checkpoint fp16 (B3r).
  - So sánh chính: B4 − B3r (fusion đặc trưng so với trung bình xác suất), B4 − B2r và B4 − H-vi (so với model đơn mạnh hơn), B4 − B4-en.
  - **Dữ liệu train đầu fusion:** kết quả chính dùng câu của **người nói train** của fold (phương án A ban đầu; đặc trưng là in-sample vì encoder đã fine-tune trên chính các câu này, nên có thể thiên về encoder khớp train nhất). **Phân tích độ nhạy** dùng **người nói validation** (15%, 191–473 câu mỗi fold, encoder chưa thấy). Báo cáo cả hai, bất kể kết quả.
  - Số epoch: chốt một lần trên UA validation fold 1 (`SELECT=1`, không in số test), dùng chung cho mọi đầu, mọi fold và cả hai cách chọn dữ liệu train.
- **Fusion, phương án B:** fine-tune chung hai encoder. Chỉ làm nếu phương án A có tín hiệu; báo cáo tách riêng.
- **Căn frame:** hai encoder cùng phần conv đầu vào (bước 320 mẫu, khoảng 20 ms); câu 1,5 giây cho 74 frame ở cả hai. Cross-attention không cần nội suy.

### 4.1 Kịch bản kết quả và kết luận được phép viết

| Kết quả | Kết luận có thể bảo vệ |
|---|---|
| B1/B2 tốt hơn B0/B0' | Cách gộp frame có ảnh hưởng đáng kể trong cấu hình thử nghiệm |
| B1/B2 không hơn B0/B0' | Model fine-tune đã thích nghi với kiểu đệm cũ; sửa phần đệm không đổi kết luận so sánh |
| B4 tốt hơn B3 | Fusion đặc trưng có lợi hơn trung bình xác suất **trong thiết lập này** |
| B4 không hơn B3 | Fusion đặc trưng phức tạp hơn chưa chứng minh được lợi ích |
| B4 hơn B4-en rõ | Encoder tiếng Việt hữu ích hơn encoder tiếng Anh cùng kiến trúc khi ghép, trong thiết lập này (không phải kết luận nhân quả về ngôn ngữ) |
| B5/B6 không hơn B4 | Tương tác thích nghi chưa có giá trị bổ sung so với concatenation |
| Mức tăng chỉ có ở speaker 0 | Cải thiện phụ thuộc mạnh vào phân phối của một người nói |
| Mức tăng chỉ có ở fold 1 | Không kết luận được, vì fold 1 đã tham gia chọn cấu hình (mục 3.3) |
| Mức tăng mất đi sau khi sửa phần đệm (B3 không hơn **model đơn mạnh hơn**, ở bước 3 là B2) | Tính bổ sung bề ngoài nhạy với cách gộp frame: ủng hộ insight mục tiêu |
| B4 hơn model đơn mạnh hơn (B2) | Có tính bổ sung theo định nghĩa thực nghiệm (mục đầu), ở mức kết hợp embedding |
| B4 không hơn B2 | Trong thiết lập này chưa có bằng chứng về tính bổ sung, kể cả ở mức đặc trưng |

- Theo định nghĩa ở đầu, tính bổ sung luôn được đo so với **model đơn mạnh hơn** của cặp (theo UA gộp, cùng cấu hình gộp frame). So với model yếu hơn chỉ cho biết ghép không làm hại. Bản nháp 6 ghi "B3 không hơn B1" là sai; sửa 26/11 sau khi bước 3 cho thấy B2 mạnh hơn B1.
| Fusion không hơn ensemble | Hai model sai ở các câu khác nhau, nhưng chưa có bằng chứng rằng kết hợp ở mức đặc trưng khai thác được điều đó |

## 5. Thứ tự làm và điểm dừng

### 5.1 Kết quả bước 1 (CPU, 01/11)
- ExHuBERT: `feat_extract_norm=layer`, `do_stable_layer_norm=True`. wav2vec2-base-vi: `feat_extract_norm=group`. Phần conv đầu vào giống hệt nhau.
- Model nhỏ, trọng số ngẫu nhiên: số frame theo công thức khớp thực tế (74); ExHuBERT có mask thì frame thật không đổi; wav2vec2-vi có mask vẫn lệch 0,38 vì group norm tính thống kê trên cả phần đệm.
- Trọng số pretrain thật, 3 câu ViSEC 1,28–1,47 giây đệm lên 3 giây. Cosine với vector của câu không đệm ([padding_cosine.csv](../code/results/padding_cosine.csv), script [22_padding_cosine.py](../code/scripts/22_padding_cosine.py)):

| Encoder | Đệm, trung bình mọi frame (code cũ) | Đệm, trung bình frame thật | Đệm + mask, trung bình frame thật |
|---|---|---|---|
| ExHuBERT | 0,49 / 0,87 / 0,97 | 0,54 / 0,88 / 0,99 | **1,000** |
| wav2vec2-base-vi | **0,08 / 0,18 / 0,31** | 0,58 / 0,79 / 0,82 | 0,89 / 0,96 / 0,96 |

- Số đo dùng trọng số **pretrain**; model fine-tune đã train cùng kiểu đệm nên có thể đã thích nghi một phần. Chỉ B1/B2 mới cho biết UA đổi bao nhiêu.

### 5.2 Kết quả bước 2 (GPU, 01/11, fold 1, attention pooling)

| Encoder | Epoch | UA validation | UA test fold 1 | Mean pooling cũ, fold 1 |
|---|---|---|---|---|
| ExHuBERT | 4 | 0,547 | 0,633 | 0,657 |
| ExHuBERT | 6 | 0,547 | 0,609 | |
| wav2vec2-vi | 6 | 0,537 | 0,623 | 0,623 |
| wav2vec2-vi | 9 | 0,562 | 0,613 | |

- Kernel Kaggle `speech-k35-s2-*` (tài khoản nguyennn2501, nguyennn251). File dự đoán chưa đưa vào repo.
- Hệ quả: chốt số epoch (mục 3.3); attention pooling xuống ưu tiên thấp; `masked_mean` thành biến thể chính.

### 5.3 Kết quả bước 3 (GPU, 25–26/11, 5 fold, seed 42, tạm thời)

> **Đã được bước 5 (3 seed, mục 5.5) sửa lại.** Seed 42 hoá ra là seed mà wav2vec2-vi + `masked_mean` (B2) mạnh bất thường; các kết luận dưới đây chỉ đúng cho seed 42.

Kernel Kaggle `speech-k35-s3-f{0..4}` (tài khoản A, tài khoản B), một kernel một fold, khoảng 16 giờ GPU. Mọi job trả về mã 0. Dự đoán: `code/results/*_last_preds.csv`; bảng: [step3_systems.csv](../code/results/step3_systems.csv), [step3_pairs.csv](../code/results/step3_pairs.csv); script [25_step3_compare.py](../code/scripts/25_step3_compare.py). Checkpoint từng fold của B1, B2 và wav2vec2-en nằm trong output của các kernel trên.

**Kiểm tra:** các cấu hình theo cách cũ cho lại gần đúng số cũ (UA gộp B0 0,577 so với 0,576; B0' 0,594 so với 0,594; wav2vec2-en 0,551 so với 0,550; B2' 0,606 so với 0,608), dù lần trước chọn epoch theo validation còn lần này giữ epoch cuối.

| Hệ thống | UA gộp [KTC 95%] | UA TB fold ± SD | Fold 0 / 1* / 2 / 3 / 4 | Bỏ spk 0 | Fold 0, 2, 3, 4 |
|---|---|---|---|---|---|
| B0 ExHuBERT, đệm | 0,577 [0,547; 0,631] | 0,592 ± 0,044 | 0,516 / 0,624 / 0,610 / 0,619 / 0,592 | 0,611 | 0,570 |
| B1 ExHuBERT, `masked_mean` | 0,581 [0,548; 0,643] | 0,602 ± 0,048 | 0,521 / 0,625 / 0,642 / 0,618 / 0,603 | 0,622 | 0,575 |
| B0' wav2vec2-vi, đệm | 0,594 [0,569; 0,634] | 0,600 ± 0,039 | 0,545 / 0,621 / 0,602 / 0,648 / 0,584 | 0,614 | 0,588 |
| B2 wav2vec2-vi, không đệm | **0,611** [0,586; 0,651] | 0,619 ± 0,041 | 0,561 / 0,650 / 0,607 / 0,665 / 0,614 | 0,634 | 0,604 |
| wav2vec2-en, không đệm | 0,551 [0,513; 0,612] | 0,572 ± 0,057 | 0,475 / 0,598 / 0,579 / 0,625 / 0,582 | 0,597 | 0,542 |
| B2' = B0 + B0' | 0,606 [0,572; 0,660] | 0,620 ± 0,050 | 0,536 / 0,650 / 0,633 / 0,663 / 0,619 | 0,641 | 0,599 |
| B3 = B1 + B2 | **0,614** [0,582; 0,669] | 0,630 ± 0,046 | 0,549 / 0,646 / 0,651 / 0,659 / 0,644 | 0,650 | 0,609 |
| B3-en = B1 + wav2vec2-en | 0,593 [0,553; 0,655] | 0,615 ± 0,060 | 0,515 / 0,668 / 0,625 / 0,652 / 0,613 | 0,640 | 0,580 |

\* Fold 1 đã tham gia chọn số epoch (mục 3.3).

| So sánh | Chênh lệch UA gộp [KTC 95%] | Bỏ spk 0 | Fold 0, 2, 3, 4 | Chênh lệch từng fold (0 / 1* / 2 / 3 / 4) |
|---|---|---|---|---|
| B1 − B0 (sửa phần đệm, layer norm) | +0,004 [−0,007; +0,025] | +0,011 [−0,006; +0,030] | +0,005 [−0,006; +0,027] | +0,004 / +0,001 / +0,032 / −0,001 / +0,011 |
| B2 − B0' (sửa phần đệm, group norm) | **+0,018 [+0,006; +0,031]** | +0,020 [+0,003; +0,037] | +0,016 [+0,002; +0,032] | +0,015 / +0,029 / +0,005 / +0,018 / +0,030 |
| B2' − B0' (ghép so với model mạnh hơn, đệm) | +0,013 [−0,000; +0,037] | +0,027 [+0,012; +0,040] | +0,011 [−0,001; +0,036] | −0,009 / +0,029 / +0,031 / +0,015 / +0,035 |
| B3 − B2 (ghép so với model mạnh hơn, không đệm) | **+0,003 [−0,010; +0,032]** | +0,016 [−0,001; +0,033] | +0,005 [−0,008; +0,035] | −0,011 / −0,004 / +0,044 / −0,006 / +0,030 |
| B3 − B1 (ghép so với model yếu hơn) | +0,033 [+0,017; +0,042] | +0,028 [+0,014; +0,044] | +0,034 [+0,017; +0,044] | +0,029 / +0,021 / +0,009 / +0,041 / +0,041 |
| B3 − B2' (sửa phần đệm, khi ghép) | +0,008 [−0,002; +0,021] | +0,009 [−0,005; +0,024] | +0,010 [−0,000; +0,026] | +0,013 / −0,004 / +0,018 / −0,004 / +0,025 |
| B3 − B3-en (bạn ghép vi so với en) | +0,021 [−0,004; +0,033] | +0,010 [−0,008; +0,028] | +0,029 [+0,011; +0,037] | +0,034 / −0,022 / +0,026 / +0,007 / +0,031 |
| B2 − wav2vec2-en (pretrain vi so với en) | +0,060 [+0,025; +0,077] | +0,038 [+0,021; +0,059] | +0,062 [+0,018; +0,078] | +0,085 / +0,051 / +0,028 / +0,040 / +0,032 |

**Đọc kết quả (1 seed, tạm thời):**
- **Phần đệm:** sửa phần đệm giúp encoder group norm (wav2vec2-vi: +0,018, dương ở cả 5 fold, còn khi bỏ speaker 0 và trên fold 0, 2, 3, 4), gần như không đổi với encoder layer norm (ExHuBERT: +0,004, KTC chứa 0). Khớp với số đo cosine ở 5.1. Theo lớp, B2 tăng recall happy (+0,10) và sad (+0,06), giảm neutral (−0,07).
- **Tính bổ sung (trung bình xác suất):** khi còn đệm, ghép hơn model mạnh hơn +0,013 (sát 0). Sau khi sửa phần đệm, model đơn wav2vec2-vi mạnh lên và ghép chỉ còn hơn +0,003, dương ở 2/5 fold. Theo định nghĩa thực nghiệm, trung bình xác suất **chưa cho thấy tính bổ sung** sau khi gộp frame đúng. Mức +0,033 so với ExHuBERT chỉ cho biết ghép không làm hại. Đây là kịch bản "tính bổ sung bề ngoài nhạy với cách gộp frame" (4.1), nhưng cần seed để chắc.
- **Ghi chú về con số cũ:** "+0,032 so với ExHuBERT" ở mục 1 (và trong báo cáo môn) là so với model yếu hơn; so với wav2vec2-vi thì bản cũ chỉ hơn khoảng +0,014.
- **Đối chứng tiếng Anh:** pretrain tiếng Việt hơn tiếng Anh rõ ở model đơn (+0,060). Khi làm bạn ghép với ExHuBERT, bản tiếng Việt hơn bản tiếng Anh +0,021, chỉ có KTC không chứa 0 trên fold 0, 2, 3, 4; chưa đủ để viết "hữu ích hơn".
- **Hệ quả cho các bước sau:** B4 phải so với B2 (model đơn mạnh hơn), không chỉ với B3. Câu hỏi "ghép có hơn wav2vec2-vi đơn không" quyết định paper nghiêng về kết quả dương hay âm, nên bước 5 cần seed cho B1, B2 trước tiên.

### 5.4 Kết quả bước 4 (26/11, fusion trên encoder đóng băng, seed 42, tạm thời)

> **Đã được bước 5 (3 seed, mục 5.5) sửa lại.** Seed 42 hoá ra là seed mà wav2vec2-vi + `masked_mean` (B2) mạnh bất thường; B4 so với B2 dưới đây vì vậy cũng chỉ đúng cho seed 42. Qua 3 seed, B4 **hơn** B2r và H-vi theo quy tắc 3.6 nhưng vẫn không hơn B3r (mục "B4 qua 3 seed" ở 5.5).

- Đặc trưng: kernel `speech-k35-s4-feat-a` (tài khoản A, fold 0–2) và `speech-k35-s4-feat-b` (tài khoản B, fold 3–4), khoảng 1,5 giờ GPU. Cả 15 lần nạp checkpoint (3 encoder × 5 fold) đều tái lập dự đoán test của bước 3: argmax khớp ≥ 99,87%, xác suất lệch tối đa 0,006. B1r, B2r, B3r tính lại từ checkpoint fp16: 0,581 / 0,612 / 0,614 (bước 3: 0,581 / 0,611 / 0,614).
- Số epoch đầu fusion: chốt trên UA validation fold 1 (295 câu, 16 người nói), không xem số test. Cả B4 và H-vi đều tốt nhất ở **epoch 1** (0,587 và 0,583); đường validation gần như phẳng và nhiễu (B4: 0,587 → 0,551 sau 10 epoch). Dùng 1 epoch cho mọi đầu, mọi fold và cả hai cách chọn dữ liệu train, đúng quy tắc đã chốt. Với dữ liệu validation (191–473 câu) thì 1 epoch chỉ là 3–8 bước cập nhật, nên phân tích độ nhạy có thể bị train thiếu.
- Script: [27_fusion.py](../code/scripts/27_fusion.py), [28_step4_compare.py](../code/scripts/28_step4_compare.py); bảng [step4_pairs.csv](../code/results/step4_pairs.csv); dự đoán `code/results/fusion_*_preds.csv`.

| Hệ thống (UA gộp) | Train đầu trên người nói train (chính) | Trên người nói validation (độ nhạy) |
|---|---|---|
| H-ex / H-vi / H-en (một encoder) | 0,575 / 0,607 / 0,538 | 0,577 / 0,586 / 0,553 |
| **B4** = ExHuBERT ⊕ wav2vec2-vi | **0,613** | 0,595 |
| B4-en = ExHuBERT ⊕ wav2vec2-en | 0,574 | 0,590 |
| Mốc: B2r (wav2vec2-vi, đầu của bước 3) / B3r (trung bình xác suất) | 0,612 / 0,614 | như cột bên |

| So sánh (chênh lệch UA gộp [KTC 95%]) | Toàn bộ | Bỏ spk 0 | Fold 0, 2, 3, 4 | Số fold thắng |
|---|---|---|---|---|
| **B4 − B3r** (fusion đặc trưng so với trung bình xác suất) | −0,001 [−0,012; +0,005] | −0,003 | +0,000 | 2/5 |
| **B4 − B2r** (so với model đơn mạnh hơn) | +0,002 [−0,012; +0,030] | +0,012 | +0,005 | 2/5 |
| **B4 − H-vi** (so với đầu một encoder train y hệt) | +0,007 [−0,005; +0,023] | +0,008 [−0,008; +0,026] | +0,012 [+0,002; +0,030] | 3/5 |
| B4 − H-ex | +0,038 [+0,015; +0,045] | +0,025 | +0,040 | 5/5 |
| B4 − B4-en | +0,039 [+0,011; +0,053] | +0,024 | +0,047 | 5/5 |
| H-vi − B2r (chỉ train lại đầu) | −0,005 [−0,014; +0,013] | +0,004 | −0,007 | 2/5 |
| *Độ nhạy:* B4 − B3r | −0,020 [−0,038; −0,006] | −0,022 | −0,023 | 1/5 |
| *Độ nhạy:* B4 − H-vi | +0,008 [−0,001; +0,027] | +0,015 [+0,001; +0,030] | +0,007 | 5/5 |
| *Độ nhạy:* B4 − B4-en | +0,005 [−0,011; +0,027] | +0,007 | +0,008 | 3/5 |

**Đọc kết quả (1 seed, tạm thời):**
- **Fusion đặc trưng không hơn trung bình xác suất** (B4 − B3r ≈ 0 ở mọi cách tính) và **không hơn model đơn mạnh hơn** (B4 − B2r = +0,002, thắng 2/5 fold). Theo bảng 4.1: trong thiết lập này chưa có bằng chứng về tính bổ sung, kể cả ở mức kết hợp embedding.
- Có một **tín hiệu nhỏ, chưa chắc**: so với đầu một encoder train y hệt, B4 hơn +0,007 (chính) và +0,008 (độ nhạy, dương ở cả 5 fold). KTC trên toàn bộ dữ liệu đều chứa 0; chỉ một trong ba cách tính của mỗi phương án loại được 0. Cần seed mới nói được.
- **B4 − B4-en lớn (+0,039) nhưng chủ yếu phản ánh model đơn:** H-vi hơn H-en +0,069, nên ghép với encoder mạnh hơn thì kết quả mạnh hơn. Không đọc thành "tính bổ sung phụ thuộc ngôn ngữ". Ở phương án độ nhạy, chênh lệch chỉ còn +0,005.
- Train đầu trên người nói validation kém hơn hẳn (B4 0,595 so với 0,613), đúng như lo ngại về dữ liệu ít; không đổi kết luận.
- ~~Theo quy tắc ở 5.6, bước 6 (B5 gated, B6 cross-attention) không chạy, vì B4 không có tín hiệu so với B2/B3.~~ Kết luận này chỉ dựa trên seed 42; quyết định bước 6 xem lại sau 3 seed (5.5, 5.6).

### 5.5 Kết quả bước 5 (27/11, B0, B0', B1, B2 với seed 42, 1, 2)

- Kernel `speech-k35-s5-seed1-f*` (tài khoản A) và `speech-k35-s5-seed2-f*` (tài khoản B), một kernel một fold, khoảng 30 giờ GPU. 40/40 job trả về mã 0. Checkpoint từng fold của B1, B2 (seed 1, 2) nằm trong output của các kernel này.
- Seed đổi khởi tạo đầu phân loại, thứ tự batch **và** người nói validation (nên đổi cả tập train).
- Script [29_seeds_compare.py](../code/scripts/29_seeds_compare.py); bảng [step5_seed_systems.csv](../code/results/step5_seed_systems.csv), [step5_seed_pairs.csv](../code/results/step5_seed_pairs.csv).

| Hệ thống | UA gộp seed 42 / 1 / 2 | Mean ± SD | Bỏ spk 0 (mean) | Fold 0, 2, 3, 4 (mean) |
|---|---|---|---|---|
| B0 ExHuBERT, đệm | 0,577 / 0,558 / 0,559 | 0,565 ± 0,011 | 0,607 | 0,554 |
| B1 ExHuBERT, `masked_mean` | 0,581 / 0,571 / 0,577 | 0,576 ± 0,005 | 0,616 | 0,569 |
| B0' wav2vec2-vi, đệm | 0,594 / 0,583 / 0,588 | 0,588 ± 0,005 | 0,613 | 0,582 |
| B2 wav2vec2-vi, không đệm | **0,611** / 0,588 / 0,577 | 0,592 ± **0,017** | 0,625 | 0,584 |
| B2' = B0 + B0' | 0,606 / 0,601 / 0,603 | 0,603 ± 0,003 | 0,640 | 0,595 |
| B3 = B1 + B2 | 0,614 / 0,604 / 0,599 | 0,606 ± 0,008 | 0,645 | 0,599 |

| So sánh (chênh lệch UA gộp) | Seed 42 / 1 / 2 | Mean ± SD | Dương ở | KTC > 0 ở | Theo quy tắc 3.6 |
|---|---|---|---|---|---|
| B1 − B0 (sửa phần đệm, layer norm) | +0,004 / +0,012 / +0,018 | +0,012 ± 0,007 | 3/3 (bỏ spk 0: 2/3) | 1/3 | có xu hướng |
| B2 − B0' (sửa phần đệm, group norm) | +0,018 / +0,005 / −0,011 | +0,004 ± 0,014 | 2/3 | 1/3 | không khác biệt |
| B3 − B2' (sửa phần đệm, khi ghép) | +0,008 / +0,003 / −0,003 | +0,002 ± 0,006 | 2/3 | 0/3 | không khác biệt |
| **B2' − B0'** (ghép so với model mạnh hơn, đệm) | +0,013 / +0,018 / +0,014 | **+0,015 ± 0,003** | 3/3, cả bỏ spk 0 và fold 0, 2, 3, 4 | 2/3 (bỏ spk 0: 3/3) | **hơn** |
| **B3 − B2** (ghép so với model mạnh hơn, không đệm) | +0,003 / +0,016 / +0,022 | **+0,014 ± 0,010** | 3/3, cả bỏ spk 0 và fold 0, 2, 3, 4 | 2/3 | **hơn** |
| B3 − B1 (ghép so với model yếu hơn) | +0,033 / +0,033 / +0,022 | +0,030 ± 0,006 | 3/3 | 3/3 | hơn |
| B2 − B1 (wav2vec2-vi so với ExHuBERT, không đệm) | +0,030 / +0,018 / +0,000 | +0,016 ± 0,015 | 3/3 (seed 2: +0,0002) | 0/3 | qua quy tắc nhưng sát 0; viết "có xu hướng" |

**Đọc kết quả (3 seed):**
- **Kết luận của seed 42 về tính bổ sung bị đảo.** Ghép bằng trung bình xác suất **hơn model đơn mạnh hơn** ở cả hai cách gộp frame: +0,015 ± 0,003 (đệm) và +0,014 ± 0,010 (không đệm), dương ở mọi seed, ở UA bỏ speaker 0 và trên fold 0, 2, 3, 4. Mức +0,003 ở seed 42 là do B2 của seed 42 mạnh bất thường (0,611, so với 0,588 và 0,577).
- **Sửa phần đệm không có tác dụng nhất quán lên UA.** wav2vec2-vi: +0,004 ± 0,014 (đổi dấu giữa các seed), dù số đo cosine ở 5.1 cho thấy encoder này bị phần đệm ảnh hưởng nặng nhất. ExHuBERT: +0,012 ± 0,007, dương ở cả 3 seed trên toàn bộ dữ liệu nhưng không qua quy tắc (bỏ speaker 0 có một seed âm). Model fine-tune nhiều khả năng đã thích nghi với kiểu đệm cũ (dòng "B1/B2 không hơn B0/B0'" của bảng 4.1).
- **Insight mục tiêu ở đầu (tính bổ sung nhạy với cách gộp frame) không được ủng hộ.** Tính bổ sung theo định nghĩa thực nghiệm còn nguyên khi sửa phần đệm (B3 − B2 ≈ B2' − B0').
- **Bài học về phương pháp, có thể thành một đóng góp:** độ lệch do seed (SD của UA gộp tới 0,017 với B2) cùng cỡ với mọi hiệu ứng đang đo (0,004–0,015). Chỉ với seed 42, paper đã có thể viết hai kết luận sai: "sửa phần đệm giúp encoder group norm" và "tính bổ sung biến mất khi gộp frame đúng".
- **B4 phải xem lại:** kết quả B4 ở 5.4 chỉ có seed 42, đúng seed mà B2 mạnh bất thường. Đã làm lại cho seed 1 và 2, xem ngay dưới.

#### B4 qua 3 seed (28/11)

- Đặc trưng: kernel `speech-k35-s5-feat-seed1` (tài khoản A) và `speech-k35-s5-feat-seed2` (tài khoản B), khoảng 1 giờ GPU mỗi kernel, chỉ ExHuBERT và wav2vec2-vi (seed 1, 2 không có wav2vec2-en, nên **B4-en chỉ có seed 42**). Cả 20 lần nạp checkpoint tái lập dự đoán test của bước 5: argmax khớp 100%, xác suất lệch tối đa 0,006. B1r, B2r tính lại trùng 100% dự đoán với B1, B2 của seed 1, 2.
- Đầu fusion như 5.4, 1 epoch (chốt trên seed 42, không chọn lại); seed đầu = seed của lần fine-tune; người nói validation rút như `run_cv` với seed đó. Chạy lại seed 42 sau khi thêm `RUN_SEED` cho ra file y hệt.
- Script [30_step4_seeds.py](../code/scripts/30_step4_seeds.py); bảng [step5_fusion_seed_pairs.csv](../code/results/step5_fusion_seed_pairs.csv); dự đoán `code/results/fusion_*_seed{1,2}_preds.csv`.

| Hệ thống (UA gộp) | Seed 42 / 1 / 2, train đầu trên người nói train (chính) | Mean ± SD | Trên người nói validation (độ nhạy), mean ± SD |
|---|---|---|---|
| H-ex (một encoder) | 0,575 / 0,578 / 0,565 | 0,573 ± 0,007 | 0,567 ± 0,014 |
| H-vi (một encoder) | 0,607 / 0,596 / 0,569 | 0,591 ± 0,019 | 0,571 ± 0,015 |
| **B4** = ExHuBERT ⊕ wav2vec2-vi | 0,613 / 0,610 / 0,583 | **0,602 ± 0,017** | 0,585 ± 0,009 |
| Mốc: B2r (đầu của bước 3) | 0,612 / 0,588 / 0,577 | 0,592 ± 0,018 | như cột bên |
| Mốc: B3r (trung bình xác suất) | 0,614 / 0,604 / 0,599 | **0,606 ± 0,008** | như cột bên |

| So sánh (chênh lệch UA gộp) | Seed 42 / 1 / 2 | Mean ± SD | Dương ở (toàn bộ; bỏ spk 0; fold 0, 2, 3, 4) | KTC > 0 ở | Theo quy tắc 3.6 |
|---|---|---|---|---|---|
| **B4 − B3r** (fusion đặc trưng so với trung bình xác suất) | −0,001 / +0,006 / −0,016 | −0,004 ± 0,011 | 1/3; 1/3; 2/3 | 0/3 (seed 2, fold 0, 2, 3, 4: KTC < 0) | không khác biệt |
| **B4 − B2r** (so với model đơn mạnh hơn) | +0,002 / +0,022 / +0,005 | +0,010 ± 0,011 | 3/3; 3/3; 3/3 | 1/3 | **hơn** (mức nhỏ) |
| **B4 − H-vi** (so với đầu một encoder train y hệt) | +0,007 / +0,014 / +0,014 | **+0,012 ± 0,004** | 3/3; 3/3; 3/3 | 2/3 | **hơn** |
| B4 − H-ex | +0,038 / +0,032 / +0,018 | +0,029 ± 0,010 | 3/3; 3/3; 3/3 | 3/3 | hơn |
| B3r − B2r (trung bình xác suất, checkpoint fp16) | +0,003 / +0,016 / +0,022 | +0,014 ± 0,010 | 3/3; 3/3; 3/3 | 2/3 | hơn (khớp B3 − B2 ở trên) |
| H-vi − B2r (chỉ train lại đầu) | −0,005 / +0,008 / −0,008 | −0,002 ± 0,009 | 1/3; 2/3; 1/3 | 0/3 | không khác biệt |
| *Độ nhạy:* B4 − B3r | −0,020 / −0,021 / −0,023 | −0,021 ± 0,002 | 0/3; 0/3; 0/3 | KTC < 0 ở 3/3 (toàn bộ) | **B3r hơn B4** |
| *Độ nhạy:* B4 − B2r | −0,017 / −0,005 / −0,001 | −0,007 ± 0,008 | 0/3; 0/3; 1/3 | 0/3 | không khác biệt |
| *Độ nhạy:* B4 − H-vi | +0,008 / +0,013 / +0,019 | +0,013 ± 0,006 | 3/3; 3/3; 3/3 | 2/3 (bỏ spk 0: 3/3) | hơn |
| *Độ nhạy:* H-vi − B2r | −0,025 / −0,017 / −0,020 | −0,021 ± 0,004 | 0/3 | 0/3 | đầu train trên ít câu kém hơn |

**Đọc kết quả (3 seed):**
- **Tính bổ sung ở mức embedding được xác nhận, nhưng nhỏ.** B4 hơn model đơn mạnh hơn (B2r, +0,010 ± 0,011) và hơn đầu một encoder train y hệt (H-vi, +0,012 ± 0,004), dương ở mọi seed và cả ba cách tính. So sánh sạch nhất là B4 − H-vi, vì việc train lại đầu một mình không đổi gì (H-vi − B2r = −0,002 ± 0,009). Theo bảng 4.1: "có tính bổ sung theo định nghĩa thực nghiệm, ở mức kết hợp embedding".
- **Fusion đặc trưng không hơn trung bình xác suất.** B4 − B3r = −0,004 ± 0,011, đổi dấu giữa các seed; ở phương án độ nhạy B3r hơn rõ (−0,021 ± 0,002). Theo 4.1: "fusion đặc trưng phức tạp hơn chưa chứng minh được lợi ích". Phần lợi của việc ghép đã nằm trong dự đoán của hai model; ghép embedding với một MLP không khai thác thêm được gì.
- **Hai phương án train đầu cho cùng một hướng ở so sánh có đối chứng** (B4 − H-vi ≈ +0,012 ở cả hai), nên tính bổ sung ở mức embedding không phải do đặc trưng in-sample. Trên người nói validation mọi đầu đều yếu hơn (H-vi −0,021 so với B2r), nên B4 ở phương án này không vượt được B2r.
- **Seed 42 lại là seed gây hiểu nhầm:** chỉ với seed 42, B4 − B2r = +0,002 và đã bị đọc thành "không có tính bổ sung" (5.4).
- **Câu chuyện của paper sau 3 seed:** (1) ghép hai biểu diễn hơn model đơn mạnh hơn khoảng 1–1,5 điểm UA, ở cả mức dự đoán và mức embedding, ổn định qua seed và khi bỏ speaker 0; (2) cách ghép đơn giản nhất (trung bình xác suất) là đủ; (3) sửa phần đệm không đổi UA một cách nhất quán; (4) độ lệch do seed cùng cỡ các hiệu ứng, và một seed có thể cho kết luận ngược.

### 5.6 Các bước

| Bước | Việc | Tài nguyên | Đi tiếp khi |
|---|---|---|---|
| 1 | Kiểm tra trên CPU: mask, số frame, ảnh hưởng của phần đệm | CPU | ✅ (5.1) |
| 1b | Code `POOL=mean\|masked_mean\|attn` trong script 17/19, 17 test CPU | CPU | ✅ |
| 2 | Chốt số epoch | ~2 giờ GPU | ✅ (5.2) |
| 2b | Đọc toàn văn Wang et al. 2022 và PARROT; chốt lại đóng góp 1 | Không | ✅ 25/11 ([related_work_notes.md](related_work_notes.md)): Wang, PARROT, Atmaja & Sasou; còn Wu et al. 2023 (cần PDF thủ công) |
| 3 | B0, B0', B1, B2 (5 fold, seed 42, lưu checkpoint B1/B2 từng fold); rồi B2', B3 (không tốn GPU) | ~16–18 giờ | ✅ 26/11 (5.3) |
| 3b | wav2vec2-en theo protocol mới (cho B4-en) | ~5 giờ | ✅ cùng đợt bước 3 |
| 4 | B4 và B4-en, encoder đóng băng; so với B3 **và** B2 | ~1,5 giờ GPU + CPU | ✅ 26/11 (5.4), seed 42 |
| 5 | Cấu hình chính: thêm seed 2 và 3 (5 seed nếu còn quota), **ưu tiên B1, B2** (B3 − B2 quyết định kết luận), rồi B0, B0', B4 | ~15–20 giờ (3 seed) | ✅ 27/11 B0, B0', B1, B2; 28/11 B4 (5.5): B4 hơn B2r, H-vi; không hơn B3r |
| 6 | B5, B6 | ~4 giờ | **Chỉ khi** B4 có tín hiệu qua các seed. Không có thì bỏ, viết theo 4.1. Sau 3 seed: có tín hiệu so với model đơn, không có so với B3r. **Bỏ (28/11):** B4 ≈ B3r nên concatenation không khai thác thêm gì so với trung bình xác suất; paper không đề xuất phương pháp fusion; quota GPU gần hết. Viết theo 4.1 |
| 7 | (Nếu còn quota) phương án B, độ nhạy ±1 epoch trên 4 fold không dùng để chọn | ~10 giờ | — |

**Cấu hình chạy của bước 3** (mỗi fold một tiến trình, `FOLDS=k`; `KEEP=last` giữ epoch cuối; tập validation 15% người nói vẫn được tách ra như ở bước 2, chỉ để ghi log):

| ID | Lệnh | File kết quả |
|---|---|---|
| B0 | `POOL=mean EPOCHS=4 KEEP=last python code/scripts/17_finetune_exhubert.py` | `exhubert_finetune_last_preds.csv` |
| B1 | `POOL=masked_mean EPOCHS=4 KEEP=last SAVE_FOLDS=… python code/scripts/17_finetune_exhubert.py` | `exhubert_finetune_pool_masked_mean_last_preds.csv` |
| B0' | `BACKBONE=vi POOL=mean EPOCHS=9 KEEP=last python code/scripts/19_finetune_wav2vec2.py` | `w2v2_vi_finetune_last_preds.csv` |
| B2 | `BACKBONE=vi POOL=masked_mean EPOCHS=9 KEEP=last SAVE_FOLDS=… python code/scripts/19_finetune_wav2vec2.py` | `w2v2_vi_finetune_pool_masked_mean_last_preds.csv` |
| 3b (cho B4-en) | như B2 với `BACKBONE=en` | `w2v2_en_finetune_pool_masked_mean_last_preds.csv` |

- Tên file có hậu tố `_last` nên không trùng và không "chạy tiếp" từ file kết quả cũ (lỗi đã gặp: `run_cv` bỏ qua fold đã có trong file cùng tên).
- wav2vec2-en chưa có số epoch chốt riêng; dùng 9 như bản tiếng Việt cùng kiến trúc, ghi rõ trong paper.
- B0 và B1 khác nhau ở cách gộp frame; ngoài ra B1 chạy qua lớp bọc `ExHuBERTPooled` (cùng phép tính với đường cũ khi không có mask, theo `test_pooling.py`) và đầu phân loại khởi tạo với trạng thái ngẫu nhiên khác. Ghi rõ trong paper.
- Code: `KEEP` và `SEED` thêm ngày 25/11 (mặc định giữ nguyên hành vi cũ); thử trên CPU bằng model nhỏ.

**Ước tính:** khoảng 40–45 giờ GPU nếu đi hết bước 6 với 3 seed, cộng dự phòng 20–30%. Nếu dừng sau bước 4: khoảng 25 giờ. Không đầu tư GPU vào B5/B6 trước khi B4 được xác nhận qua seed. Mỗi đợt chỉ dùng 1–2 tài khoản Kaggle; đọc lại code, chạy thử nhỏ và duyệt trước khi tốn GPU.

### 5.7 Phân tích lỗi (28/11, seed 42 và trung bình 3 seed)

Dùng để **giải thích** mức tăng của việc ghép so với model đơn mạnh hơn, không để chứng minh cơ chế. Script [31_error_analysis.py](../code/scripts/31_error_analysis.py); bảng [error_analysis_classes.csv](../code/results/error_analysis_classes.csv), [error_analysis_speakers.csv](../code/results/error_analysis_speakers.csv). Mọi hệ thống lấy từ cùng checkpoint fp16 (B1r, B2r, B3r, H-vi, B4 train trên người nói train).

| Lớp (recall, mean 3 seed) | B2r | B3r − B2r | Dương ở | B4 − B2r |
|---|---|---|---|---|
| angry | 0,716 | +0,022 | 3/3 | −0,008 |
| happy | 0,416 | +0,025 | 2/3 | +0,053 |
| neutral | 0,478 | +0,018 | 3/3 | +0,024 |
| sad | 0,759 | −0,011 | 0/3 | −0,030 |

- **Lợi ích đến từ việc bớt đoán sang "sad".** wav2vec2-vi thiên về "sad"; khi ghép, neutral→sad giảm 3,1 điểm, đổi lại sad→neutral tăng 1,7 điểm. B4 cùng hướng, mạnh hơn.
- **Hai encoder bất đồng ở 34% số câu** (gần như y hệt ở cả 3 seed). Oracle (chọn được model đúng) cho accuracy 0,70–0,73 so với B2r 0,57–0,61; trung bình xác suất chỉ lấy lại khoảng 1,5–2 điểm. B3r đổi đáp án của B2r ở khoảng 1.000 câu: sửa đúng 400–440, làm sai 320–375. Mức tăng ròng là hiệu của hai dòng lớn, nên dao động theo seed.
- **Lợi ích không nằm ở speaker 0.** Số câu đúng tăng ròng so với B2r: speaker 0 −32 / +26 / +43 (seed 42 / 1 / 2), 146 người nói còn lại +57 / +68 / +74. Số người nói tốt lên 54–61, kém đi 28–34. Seed 42 có B3 − B2 nhỏ vì speaker 0 tình cờ bị kéo xuống.
- **Giọng vùng miền:** chênh lệch ban đầu (miền Nam tăng ít hơn) là do speaker 0, được gán nữ và miền Nam. Bỏ speaker 0 thì cả ba miền tăng khoảng +0,025.
- **Giới tính (hậu kiểm, không chốt trước):** bỏ speaker 0, giọng nam tăng +0,032 (3/3 seed), giọng nữ +0,009. Chênh nam − nữ dương ở cả 3 seed (+0,037 / +0,015 / +0,026), nhưng KTC bootstrap theo người nói chỉ loại được 0 ở seed 42. Chỉ nêu như giả thuyết.
- **Ghi chú dữ liệu:** người nói 25 và 63 mang cả hai nhãn giới tính; người nói 15, 26, 28, 34, 38, 113 mang nhiều nhãn giọng vùng miền. Ghi trong paper.

## 6. Lịch

| Thời gian | Việc |
|---|---|
| 25/11–1/12 | Bước 2b (đọc bài); chạy thử nhỏ cho bước 3; bước 3 nếu được duyệt |
| 2–8/12 | Bước 3b, 4 |
| 9–22/12 | Bước 5 (thêm seed); bước 6 nếu B4 có tín hiệu; viết bản nháp |
| Sau đó | Chọn hội nghị/workshop speech theo phạm vi chủ đề và hạn nộp. Theo review: phù hợp nhất là workshop chuyên ngành speech/emotion; Interspeech có thể thử nếu kết quả rõ và related work xác nhận điểm mới; hội nghị lớn về ML/AI hiện chưa đủ |
