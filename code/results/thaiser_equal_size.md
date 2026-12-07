# THAI-SER: phép so bản ghép cùng cỡ (chốt trong PLAN_C ngày 29/11, trước seed 1, 2)

Nguồn: [52_thaiser_equal_size.py](../scripts/52_thaiser_equal_size.py). Seed 42, 1, 2; UA gộp trên hợp 5 tập test (4735 câu, 160 người nói); KTC 95% bootstrap theo người nói (1.000 lần, default_rng(0)). KTC có điều kiện trên các checkpoint đã train và cách chia fold cố định.

- Encoder mạnh hơn M (UA đơn trung bình 3 seed cao hơn, toàn bộ tập test): **B1** (0,925 so với EN 0,920).
- **D_TH = cross − same_B1 = +0,001 [−0,004; +0,007] → không phân biệt được.**

## UA từng hệ thống (toàn bộ)

| Hệ thống | 42 | 1 | 2 | TB |
|---|---|---|---|---|
| B1 (một lần chạy) | 0,923 | 0,923 | 0,929 | 0,925 |
| EN (một lần chạy) | 0,918 | 0,918 | 0,925 | 0,920 |
| B1 ⊕ EN (cùng seed) | 0,927 | 0,928 | 0,929 | 0,928 |

| Hệ thống | 42+1 | 42+2 | 1+2 | TB |
|---|---|---|---|---|
| B1 ⊕ B1 | 0,926 | 0,928 | 0,927 | 0,927 |
| EN ⊕ EN | 0,920 | 0,922 | 0,922 | 0,921 |

## Các đại lượng [KTC 95%]

| Đại lượng | toàn bộ | kịch bản (mô tả) | ứng tác (mô tả) |
|---|---|---|---|
| cross - same B1 | +0,001 [−0,004; +0,007] | +0,003 [−0,001; +0,008] | −0,005 [−0,026; +0,012] |
| cross - same EN | +0,007 [+0,002; +0,011] | +0,001 [−0,003; +0,006] | +0,023 [+0,008; +0,039] |
| same B1 - single B1 | +0,002 [+0,000; +0,004] | +0,002 [+0,000; +0,004] | +0,001 [−0,005; +0,007] |
| same EN - single EN | +0,001 [−0,001; +0,003] | +0,003 [+0,001; +0,005] | −0,004 [−0,010; +0,001] |
| mean g_cross | +0,003 [−0,001; +0,007] | +0,004 [−0,000; +0,006] | −0,005 [−0,023; +0,008] |
| mean g_same | −0,001 [−0,003; +0,001] | +0,000 [−0,002; +0,002] | −0,007 [−0,013; −0,003] |
| Delta (old rule) | +0,004 [−0,000; +0,008] | +0,004 [−0,001; +0,006] | +0,002 [−0,015; +0,017] |

Ghi chú: `cross − same M` là đại lượng chính (D_TH); `Delta (old rule)` là Δ theo quy tắc đã chốt trước (so với model tốt hơn trong cặp), báo như đã chốt; mốc đó bị lệch vì model tốt hơn trong hai lần chạy cùng encoder là lần may mắn hơn (PLAN_C, phát hiện sau review Draft 5). Phần kịch bản và ứng tác chỉ mô tả.
