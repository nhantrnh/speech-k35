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
- Cách viết kết luận: "A hơn B" chỉ khi chênh lệch dương ở mọi seed, trên 4 fold không dùng để chọn cấu hình (mục 3.3), và ở UA bỏ speaker 0; kèm đủ các con số trên để người đọc tự đánh giá. Trường hợp khác viết là "có xu hướng" hoặc "không khác biệt", kèm số.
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
| Mức tăng mất đi sau khi sửa phần đệm (B3 không hơn B1) | Tính bổ sung bề ngoài nhạy với cách gộp frame: ủng hộ insight mục tiêu |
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

### 5.3 Các bước

| Bước | Việc | Tài nguyên | Đi tiếp khi |
|---|---|---|---|
| 1 | Kiểm tra trên CPU: mask, số frame, ảnh hưởng của phần đệm | CPU | ✅ (5.1) |
| 1b | Code `POOL=mean\|masked_mean\|attn` trong script 17/19, 17 test CPU | CPU | ✅ |
| 2 | Chốt số epoch | ~2 giờ GPU | ✅ (5.2) |
| 2b | Đọc toàn văn Wang et al. 2022 và PARROT; chốt lại đóng góp 1 | Không | ✅ 25/11 ([related_work_notes.md](related_work_notes.md)): Wang, PARROT, Atmaja & Sasou; còn Wu et al. 2023 (cần PDF thủ công) |
| 3 | B0, B0', B1, B2 (5 fold, seed 42, lưu checkpoint B1/B2 từng fold); rồi B2', B3 (không tốn GPU) | ~16–18 giờ | Luôn đi tiếp: kết quả nào cũng dùng được (4.1) |
| 3b | wav2vec2-en theo protocol mới (cho B4-en) | ~5 giờ | Cùng đợt bước 3 nếu còn quota |
| 4 | B4 và B4-en, encoder đóng băng | ~2–3 giờ | Luôn đi tiếp; kết quả viết theo 4.1 |
| 5 | Cấu hình chính: thêm seed 2 và 3 (5 seed nếu còn quota) cho B0, B0', B1, B2, B4 | ~15–20 giờ (3 seed) | — |
| 6 | B5, B6 | ~4 giờ | **Chỉ khi** B4 có tín hiệu qua các seed. Không có thì bỏ, viết theo 4.1 |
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

## 6. Lịch

| Thời gian | Việc |
|---|---|
| 25/11–1/12 | Bước 2b (đọc bài); chạy thử nhỏ cho bước 3; bước 3 nếu được duyệt |
| 2–8/12 | Bước 3b, 4 |
| 9–22/12 | Bước 5 (thêm seed); bước 6 nếu B4 có tín hiệu; viết bản nháp |
| Sau đó | Chọn hội nghị/workshop speech theo phạm vi chủ đề và hạn nộp. Theo review: phù hợp nhất là workshop chuyên ngành speech/emotion; Interspeech có thể thử nếu kết quả rõ và related work xác nhận điểm mới; hội nghị lớn về ML/AI hiện chưa đủ |
