# Hướng dẫn chạy thử ExHuBERT trên ViSEC (zero-shot)

**Mục tiêu:** chạy model ExHuBERT (bài 03 trong danh sách đọc, Interspeech 2024) trên các câu tiếng Việt của ViSEC, xem model có nhận ra cảm xúc khi **chưa học gì tiếng Việt** hay không. Mất khoảng 30 phút, gồm cả thời gian tải.

**Kết quả cần nộp:** file `code/results/exhubert_zeroshot.csv` và phần in ra cuối log (UA, ma trận nhầm lẫn). Dán phần log vào nhóm trước buổi M2.

> **Trạng thái (27/10):** trên Kaggle đã tải được model và chạy được trên GPU, rồi lỗi ở lớp attention; lỗi này đã sửa. Bản sửa đã được kiểm tra trên CPU bằng model cùng kiến trúc nhưng trọng số ngẫu nhiên: chạy hết đường, ra đúng 6 ô, khoảng 0,44 giây mỗi cửa sổ 3 giây. Chưa có kết quả với trọng số thật trên ViSEC.

---

## 1. Model này là gì

- **Repo:** [`amiriparian/ExHuBERT`](https://huggingface.co/amiriparian/ExHuBERT) trên Hugging Face. Giấy phép CC-BY-NC-SA-4.0, dùng cho học tập được.
- **Kiến trúc:** HuBERT-large được nhân đôi số tầng (24 → 48), fine-tune trên 37 corpus cảm xúc thuộc 15 ngôn ngữ. **Không có tiếng Việt.** Đây là speech encoder, không phải LLM.
- **Đầu vào:** audio 16 kHz, đệm đủ 3 giây.
- **Đầu ra:** 6 ô, gồm arousal (mức kích động: thấp/cao) × valence (sắc thái: âm/trung tính/dương):

| | Âm | Trung tính | Dương |
|---|---|---|---|
| **Arousal thấp** | `lowA_neg` (buồn, chán) | `lowA_neu` (bình thường) | `lowA_pos` (dịu dàng) |
| **Arousal cao** | `highA_neg` (giận) | `highA_neu` (ngạc nhiên) | `highA_pos` (vui) |

- **Cách đổi sang 4 lớp của ViSEC:** mỗi cảm xúc lấy tổng xác suất các ô tương ứng, lớp nào có tổng cao nhất là dự đoán.

| ViSEC | Ô của ExHuBERT |
|---|---|
| angry | `highA_neg` |
| happy | `lowA_pos` + `highA_pos` |
| sad | `lowA_neg` |
| neutral | `lowA_neu` + `highA_neu` |

## 2. Yêu cầu

- **Ổ đĩa trống ≥ 6 GB:** model 2,7 GB, ViSEC khoảng 0,7 GB, thêm thư viện.
- **RAM ≥ 8 GB.** Model khi load vào bộ nhớ khoảng 2,7 GB.
- **Có Internet,** để tải model và ViSEC từ Hugging Face.
- Đã clone repo và `git pull` bản mới nhất.

Không có GPU vẫn chạy được, chỉ chậm hơn. Máy yếu hoặc thiếu chỗ thì dùng **cách B (Kaggle)**.

---

## 3. Cách A: chạy trên máy cá nhân

```bash
cd speech-k35
git pull

# lần đầu: tạo môi trường (đã có .venv thì bỏ qua)
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt

# chuẩn bị dữ liệu (đã có data/manifest.csv và data/wavs/ thì bỏ qua)
python code/scripts/00_download_visec.py
python code/scripts/01_extract_wavs.py

# chạy thử 200 câu (50 câu mỗi cảm xúc)
python code/scripts/12_exhubert_zeroshot.py
```

- Chạy toàn bộ 5.280 câu: `N_PER_CLASS=0 python code/scripts/12_exhubert_zeroshot.py`. Trên CPU sẽ mất hơn 1 giờ, nên chạy trên Kaggle.
- Windows (PowerShell): thay `source .venv/bin/activate` bằng `.venv\Scripts\Activate.ps1`, đặt biến môi trường bằng `$env:N_PER_CLASS=0`.

## 4. Cách B: chạy trên Kaggle (khuyên dùng nếu máy yếu)

**Chuẩn bị một lần:**
1. Đăng nhập Kaggle, **xác minh số điện thoại** (Settings → Phone verification). Không xác minh thì không bật được Internet và GPU.
2. Vào GitHub repo `nhantrnh/speech-k35`, bấm **Code → Download ZIP**.
3. Trên Kaggle chọn **Datasets → New Dataset**, upload file ZIP, đặt tên `speech-k35`, để chế độ **Private**.

**Tạo notebook:**
1. **New Notebook → Add Input**, chọn dataset `speech-k35` vừa tạo.
2. Ở panel bên phải (Session options): **Accelerator = GPU T4 x2** (hoặc P100), **Internet = On**.
3. Chạy các cell sau:

```python
# cell 1: chép code ra thư mục ghi được
!cp -r /kaggle/input/speech-k35/* /kaggle/working/
%cd /kaggle/working
!ls   # tìm thư mục chứa code/, thường là speech-k35-main
```

```python
# cell 2: đổi tên thư mục nếu cần cho khớp kết quả !ls ở trên
%cd /kaggle/working/speech-k35-main
!pip install -q librosa soundfile
!python code/scripts/00_download_visec.py
!python code/scripts/01_extract_wavs.py
```

```python
# cell 3: chạy toàn bộ ViSEC trên GPU (khoảng 5–10 phút)
!N_PER_CLASS=0 python code/scripts/12_exhubert_zeroshot.py
```

```python
# cell 4: hiệu chỉnh cho tiếng Việt (CPU, vài phút, không chạy lại model)
# cần đúng bản scikit-learn của dự án để chia fold giống các thí nghiệm khác
!pip install -q scikit-learn==1.9.1
!python code/scripts/13_exhubert_calibration.py
```

4. Tải kết quả về từ panel **Output**: `code/results/exhubert_zeroshot.csv` và `code/results/exhubert_calibration.csv`. Dán log của cell 4 vào nhóm.

**Chạy lại sau khi repo có code mới:**
- **Cách nhanh, khi phiên cũ còn mở** (model đã tải sẵn, không phải tải lại 2,7 GB): tạo một cell, kéo đúng các file mới từ GitHub về đè lên. Repo private nên cần token (bước dưới).
- **Cách chắc chắn:** tải lại ZIP của repo → vào dataset `speech-k35` → **New Version** → upload ZIP mới → trong notebook bấm **Restart & clear outputs** rồi chạy lại từ cell 1. Model sẽ phải tải lại.

```python
# cell cập nhật nhanh: thêm GITHUB_TOKEN trong Add-ons → Secrets trước
# (token GitHub loại fine-grained, chỉ quyền đọc repo speech-k35)
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
for f in ["code/scripts/12_exhubert_zeroshot.py", "code/scripts/13_exhubert_calibration.py"]:
    !curl -sfL -H "Authorization: token {tok}" -o {f} https://raw.githubusercontent.com/nhantrnh/speech-k35/main/{f} && echo "updated {f}"
```

Nếu đã có `exhubert_zeroshot.csv` của lần chạy toàn bộ trước đó thì **không cần chạy lại cell 3**. Chỉ cần cập nhật code rồi chạy cell 4.

Kaggle đã có sẵn `torch` và `transformers`. Script tự xử lý khác biệt giữa transformers 4 và 5.

---

## 5. Đọc kết quả

Cuối log sẽ có dạng:

```
4-class recall per emotion (zero-shot):
angry    ...
happy    ...
neutral  ...
sad      ...
UA = ...   (chance 0.25; emotion2vec+base linear probe 0.489)
arousal UA (angry/happy = high, sad/neutral = low): ...
```

| Chỉ số | Ý nghĩa | So với |
|---|---|---|
| **UA (4 lớp)** | Trung bình recall 4 lớp, không train gì trên tiếng Việt | Đoán bừa là 0,25. emotion2vec+base **có train** classifier trên ViSEC đạt 0,489 |
| **arousal UA** | Chỉ phân biệt mạnh (giận, vui) và yếu (buồn, bình thường) | Đoán bừa là 0,5 |
| **Ma trận `pred6`** | Mỗi cảm xúc tiếng Việt rơi vào ô nào của model | Xem lớp nào bị nhầm, ví dụ sad có bị đẩy sang neutral không |

**Cần lưu ý khi diễn giải:**
- Đây là zero-shot nên UA thấp là bình thường. Câu hỏi chính là **arousal có bắt được không**, vì đó là thứ app cần để vẽ đường "nhấp nhô khi giận".
- Speaker 0 chiếm 42% ViSEC. Khi chạy 200 câu ngẫu nhiên, nhiều câu sẽ của speaker 0. Kết quả trên toàn bộ dữ liệu (`N_PER_CLASS=0`) đáng tin hơn.
- Không so trực tiếp UA zero-shot với UA của emotion2vec, vì emotion2vec có train trên ViSEC. Muốn so công bằng thì phải trích embedding ExHuBERT rồi train LogisticRegression 5-fold. Đó là task V2.

---

### Kết quả zero-shot trên toàn bộ ViSEC (Kaggle GPU, 27/10)

| | Giá trị |
|---|---|
| UA 4 lớp | 0,379 (recall: angry 0,873 · happy 0,329 · neutral 0,251 · sad 0,063) |
| arousal UA | 0,576 |
| Số câu bị đoán là angry | 3.222/5.280 (61%); chỉ khoảng 40% trong số đó là angry thật |
| Xác suất trung bình của ô `highA_neg` | angry 0,86 · happy 0,50 · neutral 0,52 · sad 0,48 |

Model **đánh giá quá cao mức kích động của giọng tiếng Việt**: gần như mọi câu đều bị đẩy về phía giận. Thứ tự xếp hạng vẫn còn (angry 0,86 so với khoảng 0,5 ở các lớp khác), nên hiệu chỉnh có thể gỡ được phần nào. Đó là việc của bước 2.

---

## 5b. Bước 2: hiệu chỉnh cho tiếng Việt (script 13)

Chỉ đọc file kết quả của script 12, **không chạy lại model**. Trên CPU mất vài phút, chạy trên máy cá nhân được.

```bash
# cần code/results/exhubert_zeroshot.csv của lần chạy N_PER_CLASS=0
# (tải từ Kaggle Output rồi chép vào code/results/)
python code/scripts/13_exhubert_calibration.py
```

| Cách | Có dùng nhãn ViSEC không | Ý tưởng |
|---|---|---|
| `raw` | Không | Kết quả zero-shot, giữ nguyên |
| `center_global` | **Không** | Trừ độ lệch trung bình của model trên giọng tiếng Việt (tính trên tập train, chỉ dùng audio, không dùng nhãn) |
| `center_spk` | **Không** | Trừ độ lệch trung bình của từng người nói. Trong app, tương đương việc người dùng nói vài giây trước để app biết mức nền của giọng họ |
| `lr` | Có | LogisticRegression trên 6 log-xác suất đầu ra |
| `lr_spk` | Có | Như `lr`, sau khi đã trừ độ lệch theo người nói |

- Mọi cách đều đánh giá bằng 5-fold chia theo người nói, cùng cách chia với emotion2vec (TASKS §6). Mỗi cách đo 3 bài toán: 4 lớp, arousal, và angry / không angry (kèm AUC).
- Kết quả ghi vào `code/results/exhubert_calibration.csv` theo schema chung, có thêm cột `AUC`.
- Log in thêm recall từng cảm xúc và UA theo vùng miền, giới tính.
- **Mốc so sánh** (emotion2vec+base, cùng cách chia fold): 4 lớp UA 0,489 (tầng cuối) hoặc 0,529 (trung bình 8 tầng); angry / không angry UA 0,738.

Hai cách `center_*` không dùng nhãn nên dùng được ngay trong app với người dùng mới. Nếu chúng kéo được arousal UA lên rõ rệt thì đường arousal trong app mới có ý nghĩa.

> **Chạy script 13 bằng scikit-learn trong `code/requirements.txt` (1.9.1), không chạy bằng bản có sẵn trên Kaggle.** Cách chia fold phụ thuộc phiên bản scikit-learn. Bản trên Kaggle (27/10) chia ra một fold chỉ có 5 câu, làm hỏng kết quả. Script giờ tự kiểm tra: fold 0 phải là speaker 0 (2.217 câu), không đúng thì dừng. Cách đơn giản nhất: chạy script 12 trên Kaggle, tải CSV về, rồi chạy script 13 trên máy.

### Kết quả hiệu chỉnh (27/10, 5-fold chia theo người nói, trung bình ± độ lệch chuẩn)

| Cách | 4 lớp UA | Arousal UA | Angry / không angry UA | AUC angry |
|---|---|---|---|---|
| `raw` (zero-shot) | 0,387 ± 0,021 | 0,579 ± 0,029 | 0,696 ± 0,026 | 0,823 |
| **`center_global`** (không dùng nhãn) | **0,424 ± 0,045** | 0,614 ± 0,052 | **0,746 ± 0,067** | 0,822 |
| `center_spk` (không dùng nhãn) | 0,382 ± 0,015 | 0,582 ± 0,019 | 0,682 ± 0,029 | 0,737 |
| `lr` (có nhãn) | 0,434 ± 0,049 | 0,630 ± 0,044 | 0,742 ± 0,067 | 0,818 |
| `lr_spk` (có nhãn) | 0,391 ± 0,029 | 0,594 ± 0,016 | 0,684 ± 0,029 | 0,733 |
| *emotion2vec+base, có train (mốc)* | *0,489 / 0,529* | | *0,738* | |

- `center_global` chỉ trừ độ lệch trung bình, **không dùng nhãn**, mà tốt gần bằng `lr` có nhãn. Ở bài toán angry / không angry, nó ngang với emotion2vec đã train trên ViSEC (0,746 so với 0,738). Khoảng chênh nằm trong độ lệch chuẩn, nên chỉ nói là "ngang", không nói là "hơn".
- `center_spk` **làm kết quả xấu đi**. Lý do: trừ trung bình theo người nói chỉ đúng khi mỗi người có tỷ lệ cảm xúc cân bằng. Speaker 0 có 39% câu angry, nên phép trừ xóa luôn cả tín hiệu "giận" thật. Hệ quả cho app: bước "làm quen giọng" phải dùng **đoạn nói bình thường**, không lấy trung bình mọi thứ người dùng nói.
- 4 lớp vẫn kém emotion2vec. Riêng 6 ô đầu ra không đủ thông tin; muốn so công bằng phải dùng embedding + LogisticRegression (task V2).
- Sad vẫn yếu nhất (recall 0,18 với `center_global`).

---

## 5c. Bước 3: embedding + LogisticRegression (script 14 + 15)

- **Script 14** (Kaggle GPU, khoảng 7 phút): lưu đặc trưng trung bình theo thời gian ở 25 điểm trong model (embedding, sau mỗi cặp tầng gốc + mở rộng, đầu ra cuối) và đặc trưng 256 chiều trước lớp phân loại → `data/embeddings/exhubert_layers.npz` (276 MB, không có trong git).
- **Script 15** (máy, khoảng 15 phút): LogisticRegression trên từng điểm, cùng cách làm với thí nghiệm dò tầng của emotion2vec (C = 0,1, cân bằng lớp, 5-fold chia theo người nói) → `code/results/exhubert_layer_probe.csv`.

### Kết quả (27/10)

| Đặc trưng | 4 lớp UA | Arousal UA | Angry / không angry UA |
|---|---|---|---|
| ExHuBERT, tốt nhất (pair 11, giữa model) | **0,549 ± 0,051** | 0,718 ± 0,021 | **0,778 ± 0,042** |
| ExHuBERT, trung bình 25 điểm | 0,545 ± 0,041 | 0,713 ± 0,012 | 0,772 ± 0,042 |
| ExHuBERT, đặc trưng đầu phân loại (256 chiều) | 0,526 ± 0,043 | 0,713 ± 0,030 | 0,759 ± 0,059 |
| ExHuBERT, đầu ra cuối | 0,520 ± 0,042 | | |
| *ExHuBERT zero-shot đã hiệu chỉnh* | *0,424* | *0,614* | *0,746* |
| *emotion2vec+base, trung bình 8 tầng* | *0,529* | | *0,738* |

**So theo cặp trên cùng 5 fold** (ExHuBERT trung bình 25 điểm so với emotion2vec trung bình 8 tầng): ExHuBERT cao hơn ở **cả 5/5 fold**, trung bình **+1,6 điểm UA** (từng fold: +1,2 / +1,0 / +2,7 / +0,4 / +2,7).

Đọc kết quả:
- **Dạy lại phần phân loại trên tiếng Việt hiệu quả hơn hẳn hiệu chỉnh đầu ra:** 4 lớp từ 0,424 lên 0,545; arousal từ 0,614 lên 0,713.
- **Tầng giữa tốt nhất** (pair 9–14 đều khoảng 0,53–0,55), các tầng cuối giảm dần. Có thể các tầng cuối đã bị fine-tune quá sát vào 6 ô arousal × valence của dữ liệu nước ngoài.
- Dùng "pair 11" là chọn tầng theo kết quả test, nên hơi lạc quan. Con số công bằng hơn để báo cáo là **trung bình 25 điểm (0,545)**, vì không phải chọn gì.
- Thắng 5/5 fold nhưng mức chênh nhỏ (+1,6), và fold 0 (speaker 0) vẫn thấp nhất ở cả hai model. Phải thêm khoảng tin cậy bootstrap (TASKS §6) trước khi viết "tốt hơn" trong báo cáo.

---

## 5d. Bước 4: fine-tune trên tiếng Việt (script 16 + 17)

- **Script 16** (máy): ghi cách chia 5 fold ra `code/results/folds_visec.csv`, tạo bằng đúng scikit-learn của dự án. Các script chạy trên Kaggle đọc file này thay vì tự chia lại.
- **Script 17** (Kaggle GPU, khoảng 36–55 phút mỗi fold, mỗi fold một kernel): theo đúng cách transfer của paper. Giữ nguyên 24 tầng gốc, train 24 tầng mở rộng + projector + đầu phân loại 4 lớp mới. AdamW, lr 2e-5 (đầu phân loại 1e-3), 4 epoch, batch 8, cắt ngẫu nhiên 3 giây khi train, loss có trọng số theo lớp. Epoch tốt nhất được chọn trên 15% người nói tách từ tập train; tập test chỉ dùng một lần.
- **Phải chạy fp32.** Chạy fp16 bị tràn số trong ExHuBERT, loss thành NaN ngay epoch 1. Script giờ tự dừng khi loss không hữu hạn.
- Kết quả: `code/results/exhubert_finetune_preds.csv`, mỗi câu một dòng (dự đoán + xác suất 4 lớp).

### Kết quả (28/10)

| Fold | UA | Arousal UA | Angry / không angry UA | AUC angry |
|---|---|---|---|---|
| 0 (speaker 0) | 0,516 | 0,736 | 0,749 | 0,826 |
| 1 | 0,657 | 0,753 | 0,825 | 0,907 |
| 2 | 0,618 | 0,730 | 0,833 | 0,907 |
| 3 | 0,630 | 0,762 | 0,843 | 0,910 |
| 4 | 0,554 | 0,716 | 0,771 | 0,865 |
| **Trung bình** | **0,595 ± 0,058** | **0,739 ± 0,018** | **0,804 ± 0,041** | **0,883** |

**So theo cặp trên cùng fold (4 lớp UA):**

| So với | Chênh lệch từng fold | Trung bình | Thắng |
|---|---|---|---|
| ExHuBERT + LogisticRegression (trung bình các tầng, 0,545) | +3,4 / +6,6 / +5,0 / +7,6 / +2,1 | **+4,9** | 5/5 |
| emotion2vec+base, trung bình 8 tầng (0,529) | +4,6 / +7,7 / +7,7 / +8,0 / +4,8 | **+6,6** | 5/5 |

- UA gộp 5 fold: 0,576, khoảng tin cậy 95% (bootstrap theo người nói, 1.000 lần): **[0,545; 0,635]**. Cận dưới vẫn cao hơn trung bình của emotion2vec (0,529), nhưng chưa tính khoảng tin cậy cho emotion2vec trên cùng cách gộp.
- Recall: angry 0,728 · sad 0,666 · neutral 0,492 · happy 0,419. **Sad tăng mạnh** (zero-shot 0,06; hiệu chỉnh 0,18). **Happy giờ là lớp yếu nhất.**
- Theo vùng miền: Trung 0,619 · Bắc 0,609 · **Nam 0,555**. Giọng Nam thấp nhất, một phần vì speaker 0 (giọng Nam, 42% dữ liệu). Bỏ speaker 0 thì UA gộp là 0,615.
- Theo giới tính: nữ 0,569 · nam 0,593.
- **Cảnh báo về chọn epoch:** loss train giảm đều (1,0 → 0,34) nhưng UA trên validation thường đạt đỉnh ở epoch 2–3. Model bắt đầu học thuộc. Tập validation chỉ có 191–473 câu (16–21 người nói), nên việc chọn epoch có phần may rủi.
- Chỉ chạy 1 seed. Muốn chắc hơn nên chạy thêm 2 seed nữa, mỗi seed khoảng 5 × 50 phút GPU.

### So với các bài đã công bố: chạy lại theo cách chia theo câu (28/10)

Các bài đã công bố trên ViSEC đều chia **theo câu**, nên cùng một người nói có mặt ở cả train và test. Bài gốc dùng 528 câu test, đúng 10% dữ liệu và giữ tỷ lệ từng cảm xúc. Không bài nào ghi là chia theo người nói. Để so công bằng, `SPLIT=utt` chạy lại đúng công thức trên với cột `fold_utt` (5 fold, chia theo câu, giữ tỷ lệ cảm xúc; validation là 10% số câu của tập train). Kết quả nằm ở `code/results/exhubert_finetune_utt_preds.csv`. Với cách chia này, 99,7% câu test là của người nói đã có trong tập train.

| Cách chia | UA từng fold | UA | WA | F1 macro |
|---|---|---|---|---|
| Theo người nói (protocol của nhóm) | 0,516 / 0,657 / 0,618 / 0,630 / 0,554 | 0,595 ± 0,058 | 0,586 | 0,583 |
| **Theo câu** (như các bài đã công bố) | 0,718 / 0,672 / 0,660 / 0,713 / 0,705 | **0,694 ± 0,026** | 0,698 | 0,696 |

- **Riêng việc chia theo câu đã làm UA tăng gần 10 điểm.** Đây là phần điểm các bài trước được cộng thêm nhờ model đã nghe giọng người nói đó lúc train.
- Recall theo câu: angry 0,769 · neutral 0,706 · sad 0,695 · happy 0,604. Tăng nhiều nhất là neutral (+21) và happy (+19).
- Giọng Nam tăng từ 0,555 lên **0,702**. Speaker 0 (giọng Nam, 42% dữ liệu) giờ có mặt trong tập train của mọi fold.

| Bài | Model | UA trên ViSEC | Cách chia |
|---|---|---|---|
| Thanh et al., ICASSP 2024 (bài gốc), số do Wang et al. trích lại | wav2vec2-base-vi fine-tune | 61,74 | theo câu, 80/10/10 |
| | Pitch-fusion | 72,72 | theo câu, 80/10/10 |
| Wang et al., arXiv 2501.08696 | wav2vec2 + cao độ + MFCC | 73,30 | giống bài gốc |
| ViP-VL, arXiv 2606.10360 | Wav2vec2-Large-Vi / PhoWhisper-Large / ViP-VL | 73,00 / 72,68 / 74,45 | 5 fold, không ghi chia theo người nói |
| EmoDim, Information Sciences 2025 | encoder + contrastive theo arousal/valence | 77,40 | 5 fold, không công bố cách chia; repo không có file chia |
| **Nhóm, theo câu** | ExHuBERT fine-tune (đóng băng nửa model, 4 epoch) | **69,4 ± 2,6** | 5 fold theo câu |
| **Nhóm, theo người nói** | như trên | **59,5 ± 5,8** | 5 fold theo người nói |

- Khi so cùng kiểu chia theo câu, ExHuBERT **hơn wav2vec2-base-vi của bài gốc (+7,7)** nhưng **còn kém các model tốt nhất 3–8 điểm**. Các model đó dùng encoder đã huấn luyện trước trên tiếng Việt, fine-tune toàn bộ, và train tới 30 epoch.
- Cách chia của các bài kia không trùng hệt với fold của nhóm (khác seed, có bài dùng 80/10/10), nên chênh lệch dưới khoảng 2 điểm không có ý nghĩa.

## 5e. E1: ExHuBERT có nghe giọng đọc trung tính thành "kích động" không? (script 18, 29/10)

**Câu hỏi:** zero-shot đoán 61% câu ViSEC là giận. Vậy lệch này là do **tiếng Việt** (thanh điệu), do **độ dài câu**, hay do **chính ViSEC** (phim/YouTube, cách thu âm)?

**Cách làm:**
- Chạy ExHuBERT zero-shot trên giọng **đọc trung tính**, không có cảm xúc:
  - VIVOS test: 760 câu, 19 người đọc tiếng Việt;
  - FLEURS dev: **cùng 149 câu** đọc bằng tiếng Việt, tiếng Anh và tiếng Quan Thoại (có thanh điệu, và có trong dữ liệu train của ExHuBERT).
- Câu FLEURS dài khoảng 10 giây, câu ViSEC khoảng 2 giây, nên mỗi câu được chấm hai lần: nguyên câu, và đoạn 3 giây ở giữa.
- Kết quả: `code/results/exhubert_neutral_reference.csv`.

**Tỷ lệ câu bị xem là kích động cao** (P(arousal cao) > 0,5). Khoảng tin cậy 95% tính bằng bootstrap theo câu (FLEURS) hoặc theo người nói (VIVOS):

| Tập | Nguyên câu | Đoạn 3 giây |
|---|---|---|
| FLEURS tiếng Anh | 1,8% | 13,5% [9,9; 17,2] |
| FLEURS tiếng Việt | 2,8% | 24,1% [19,3; 28,7] |
| FLEURS tiếng Quan Thoại | 4,0% | 27,2% [22,6; 31,9] |
| VIVOS (tiếng Việt, ~3,5 giây) | 51,6% | 57,0% [45,4; 68,6] |
| *ViSEC, câu neutral (~2 giây)* | *79,0%* (bỏ speaker 0: 71,3%) | |

**So theo cặp cùng một câu FLEURS** (đoạn 3 giây, chênh lệch trung bình P(arousal cao)):

| So sánh | Chênh lệch | Số câu có chiều này |
|---|---|---|
| Tiếng Việt − tiếng Anh | **+0,10** [+0,04; +0,15] | 64% số câu |
| Quan Thoại − tiếng Anh | **+0,13** [+0,08; +0,18] | 69% số câu |
| Tiếng Việt − Quan Thoại | −0,03 [−0,09; +0,03] | không khác |

**Kết luận: lệch arousal có ít nhất 3 nguồn, và thanh điệu không phải nguồn lớn nhất.**

1. **Độ dài câu ảnh hưởng mạnh nhất.**
   - Cùng một câu FLEURS: nghe nguyên câu (~10 giây) gần như không bị xem là kích động (2–4%); cắt còn 3 giây thì lên 13–27%.
   - Trong VIVOS: câu ≤ 2,5 giây bị xem là kích động 66%, câu > 5 giây chỉ 39%.
   - Câu ViSEC rất ngắn (~2 giây), nên một phần lệch đến từ đây.
2. **Ngôn ngữ có thanh điệu bị đẩy lên rõ.** Cùng câu, cùng độ dài, tiếng Việt và tiếng Quan Thoại đều cao hơn tiếng Anh khoảng 10–13 điểm, và hai ngôn ngữ này không khác nhau.
   - Quan Thoại **có trong dữ liệu train** của ExHuBERT mà vẫn bị lệch, nên chỉ thêm dữ liệu ngôn ngữ thanh điệu chưa chắc sửa được.
   - Kết quả này **khớp với giả thuyết thanh điệu, nhưng chưa chứng minh được**: mỗi ngôn ngữ trong FLEURS do những người đọc khác nhau thu âm, nên ngôn ngữ còn lẫn với người nói và cách thu.
3. **Khác biệt giữa bộ dữ liệu và người nói rất lớn.**
   - Cùng là giọng đọc tiếng Việt, cùng đoạn 3 giây: VIVOS 57% so với FLEURS 24%.
   - Trong VIVOS, từng người đọc dao động từ 15% đến 97%.
   - ViSEC neutral (79%) còn cao hơn VIVOS. Phần chênh này có thể do miền dữ liệu (phim/YouTube) hoặc do ViSEC "neutral" không thật sự trung tính.

**Hệ quả cho hướng đi:**
- **Hướng thanh điệu vẫn có cơ sở**, vì có chênh lệch đo được so với tiếng Anh. Nhưng mức tăng kỳ vọng nên **vừa phải**, vì độ dài câu và người nói/bộ dữ liệu ảnh hưởng mạnh hơn.
- Ablation nhánh cao độ (#1) phải có **biến thể chuẩn hoá theo người nói**. Nếu không, mức tăng có thể chỉ đến từ việc bù chênh lệch giữa người nói, không phải từ xử lý thanh điệu.
- **App:** cửa sổ 2 giây quá ngắn với ExHuBERT. Khi đưa ExHuBERT vào app nên dùng cửa sổ ≥ 3–5 giây.

---

## 5f. Ablation #1 (nhánh cao độ) và #6 (ngôn ngữ pretrain), 01/11

- **Code:**
  - `scripts/finetune_common.py`: vòng train dùng chung.
  - Script 17: thêm `PITCH=linear|cnn` và `PITCH_NORM=utt|spk`.
  - Script 19: fine-tune wav2vec2-base.
  - Script 20: so sánh theo cặp.
- **Kết quả:** `code/results/*_preds.csv`, bảng tổng `code/results/finetune_comparison.csv`.
- **Cách đánh giá:**
  - 5 fold chia theo người nói, **cùng tập validation với baseline**: seed được đặt lại ở mỗi fold, mỗi fold chạy trong một tiến trình riêng.
  - Khoảng tin cậy 95% của chênh lệch UA gộp: bootstrap theo người nói, 1.000 lần.
  - 1 seed cho mỗi cấu hình.

**Lưu ý về lượt chạy đầu (01/11, đã thay):**
- Lượt đầu chạy 5 fold liên tiếp trong một tiến trình. Khi đó seed "trôi" từ fold này sang fold sau, nên một fold chọn trúng speaker 0 (42% dữ liệu) vào validation, làm tập train còn một nửa. Ngoài ra ExHuBERT hết bộ nhớ GPU ở fold 4.
- Cả hai lỗi đã sửa. Mọi số dưới đây là lượt chạy lại.

| Hệ thống | UA (trung bình ± độ lệch chuẩn) | So với ExHuBERT: chênh lệch UA gộp [khoảng tin cậy 95%] | Thắng |
|---|---|---|---|
| ExHuBERT fine-tune (baseline, mục 5d) | 0,595 ± 0,058 | — | — |
| + cao độ tuyến tính, chuẩn hoá theo câu (như PCM) | 0,595 ± 0,063 | −0,003 [−0,013; +0,010] | 3/5 |
| + cao độ CNN, chuẩn hoá theo câu | 0,595 ± 0,042 | −0,002 [−0,016; +0,013] | 2/5 |
| + cao độ CNN, **chuẩn hoá theo người nói** | 0,603 ± 0,050 | +0,005 [−0,005; +0,023] | 4/5 |
| wav2vec2-base **tiếng Anh** (95M) | 0,568 ± 0,055 | −0,026 [−0,046; −0,009] | 0/5 |
| wav2vec2-base **tiếng Việt** (95M) | 0,599 ± 0,038 | +0,018 [−0,022; +0,036] | 3/5 |
| **ExHuBERT + wav2vec2-vi** (trung bình xác suất) | **0,622 ± 0,050** | **+0,032 [+0,012; +0,043]** | **5/5** |

**So sánh tiếng Việt với tiếng Anh** (cùng kiến trúc, cùng cách train): tiếng Việt hơn **+0,044 UA [+0,008; +0,062], thắng 5/5 fold**.

**Kết luận:**
1. **Nhánh cao độ không cải thiện ExHuBERT có ý nghĩa thống kê.**
   - Chuẩn hoá theo câu (như PCM): kết quả bằng baseline.
   - Chuẩn hoá theo người nói: nhỉnh hơn một chút (thắng 4/5 fold), nhưng khoảng tin cậy chứa 0.
   - Kết quả này khớp với E1 (thanh điệu chỉ là nguồn lệch nhỏ; người nói/bộ dữ liệu ảnh hưởng mạnh hơn) và với EmotionThinker (nghe được cao độ chưa làm tăng accuracy).
2. **Pretrain bằng tiếng Việt có giúp.** Cùng 95M tham số, bản tiếng Việt hơn bản tiếng Anh 4,4 điểm UA gộp và ngang ExHuBERT (lớn hơn khoảng 7 lần, đã học cảm xúc trên 37 bộ dữ liệu). Điều này khớp với nhận định của PCM về việc khớp ngôn ngữ.
3. **Hai model bổ sung cho nhau.** ExHuBERT tốt hơn ở giận; wav2vec2-vi tốt hơn ở trung tính và buồn. Ghép hai model cho **0,622, kết quả tốt nhất, thắng ExHuBERT cả 5/5 fold**. Cách ghép là trung bình đơn giản, không chỉnh trọng số. Tuy vậy, việc chọn ghép hai model này là quyết định sau khi đã thấy kết quả, nên cần ghi rõ là phân tích bổ sung.
4. **Recall của bản ghép:** giận 0,75 · buồn 0,70 · trung tính 0,53 · **vui 0,45 (vẫn yếu nhất)**. Theo vùng miền: Bắc 0,63 · Trung 0,60 · **Nam 0,59**.

---

## 6. Lỗi thường gặp

| Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `No module named 'transformers.deepspeed'` | Code của model viết cho transformers 4 | Script đã tự xử lý. Nếu vẫn gặp thì báo Nhân |
| `'NoneType' object has no attribute '_attn_implementation'` hoặc `not enough values to unpack` | transformers mới đổi cách viết lớp attention của HuBERT | Script đã tự xử lý (hàm `patch_attention`) từ commit sau 27/10. Gặp lỗi này nghĩa là đang chạy bản cũ: `git pull`, hoặc tải lại ZIP lên Kaggle |
| `File reconstruction error ... Background writer channel closed` | Lỗi của trình tải xet trên Hugging Face | Chạy lại với `HF_HUB_DISABLE_XET=1 python code/scripts/12_exhubert_zeroshot.py` |
| `No space left on device` | Ổ đĩa đầy | Giải phóng ≥ 6 GB hoặc chuyển sang Kaggle |
| `Can't load the model ... pytorch_model.bin` | Thường do tải hỏng vì một trong 2 lỗi trên | Xóa `~/.cache/huggingface/hub/models--amiriparian--ExHuBERT` rồi chạy lại |
| Kaggle báo không kết nối được Hugging Face | Chưa bật Internet | Bật Internet trong Session options (cần xác minh số điện thoại) |
| `FileNotFoundError: .../data/manifest.csv` | Chưa chạy script 00 và 01 | Chạy 2 script đó trước |

Model được load với `trust_remote_code=True`, tức là chạy file `ExHuBERT_model.py` tải từ Hugging Face. Script đã ghim `revision` theo model card, nên lần nào cũng chạy đúng phiên bản đó.
