# THAI-SER: kết quả fine-tune trên cách chia tách session và tình huống

Nguồn: [48_thaiser_results.py](../scripts/48_thaiser_results.py). Seed có đủ file: [42]. UA gộp trên hợp 5 tập test (4.735 câu: 3.796 kịch bản, 939 ứng tác).

## Seed 42

| Tập câu test | B1 (ExHuBERT) | EN (wav2vec2-base) | B3-en (trung bình xác suất) | g_cross = B3-en − model tốt hơn [KTC 95%] |
|---|---|---|---|---|
| toàn bộ (4735 câu) | 0,923 | 0,918 | 0,927 | +0,005 [−0,001; +0,009] |
| kịch bản (mô tả) (3796 câu) | 0,945 | 0,943 | 0,950 | +0,005 [−0,001; +0,009] |
| ứng tác (mô tả) (939 câu) | 0,832 | 0,812 | 0,832 | +0,001 [−0,021; +0,018] |

- Điểm dừng PLAN_C (B1 và EN đều ≥ 0,576): **đạt**.
- UA từng fold, B1: 0,926 / 0,929 / 0,948 / 0,908 / 0,926; EN: 0,935 / 0,916 / 0,949 / 0,899 / 0,916.

UA của B1 theo độ đồng thuận người nghe (mô tả):

| Loại | 0,71–0,8 | 0,8–0,9 | 0,9–1 |
|---|---|---|---|
| kịch bản | 0,889 (n=1379) | 0,968 (n=755) | 0,980 (n=1662) |
| ứng tác | 0,790 (n=307) | 0,830 (n=204) | 0,851 (n=428) |

## Baseline chỉ dùng thời lượng câu (không nghe nội dung)

UA toàn bộ 0,379; kịch bản 0,395; ứng tác 0,289.
