# retree-lab

Mô phỏng cơ chế **ReTree — Reusing Target-Scored Branches for Training-Free
Speculative Decoding** ([arXiv:2612.26034](https://arxiv.org/abs/2612.26034),
nộp 16/12/2026): speculative decoding cây ở nhiệt độ 0, khi verification
exact dừng tại mismatch, decoder thường bỏ phí một sibling được target ủng
hộ cùng các descendant đã được chấm điểm. ReTree kiểm tra candidate đã xuất
hiện bao nhiêu lần tại mismatch với cùng target token, so xác suất target
của candidate với target token tại node hiện tại, áp stop-token guard, rồi
đi tiếp dọc nhánh đã cứu bằng logits gốc trong cùng ngân sách cây; một path
prior request-local dẫn dắt phân bổ candidate. Bài báo: ngân sách 16 node,
speedup hơn DDTree 9,3–10,5%, mean accepted length hơn 11,8–12,9% (Qwen3-4B/8B,
7 task), accuracy greedy trên MATH-500 gần DDTree.

Điểm cần soi: cứu sibling nghĩa là chấp nhận token khác argmax của target —
**không còn exact**. Repo này đo đánh đổi độ dài lấy chất lượng bằng mô hình
Markov bậc 2 tổng hợp (vocab 64, 8 cụm token gần nghĩa, draft = target +
nhiễu σ, cây draft chọn node theo cumulative draft probability kiểu DDTree,
verification greedy). Python thuần, không phụ thuộc.

## Kết quả chính (benchmark 10 bảng, 6 seed × 4 điểm bắt đầu, ~29 giây)

- **Gain độ dài có thật và đúng cỡ bài báo ở chế độ trung gian**: σ=1,
  budget 16, τ=0,5, min_freq=1 → accepted length/vòng 2,233 → 2,549
  (**+14,2%**, bài báo +11,8–12,9%). Nhưng token-match với greedy oracle chỉ
  còn 0,700 (cluster-match 0,817) trong khi mean logp target gần như không
  đổi (−1,526 → −1,532): chuỗi lệch khỏi greedy nhưng vẫn "hợp lý" theo
  target — khớp quan sát accuracy gần như giữ nguyên của bài báo.
- **Bộ lọc tần suất là bộ lọc chất lượng, không phải bộ lọc độ dài**: bỏ
  min_freq (0 thay vì 1) gain tăng 14,2% → 22,4% nhưng token-match sụp
  0,700 → 0,462. min_freq=2–5 gần như không đổi thêm (gain 12,8–13,8%):
  một lần xuất hiện trước đó đã đủ tách candidate hệ thống khỏi nhiễu.
  Thống kê request-local học nhanh: episode 64 token đã đạt gain 12,0%,
  1024 token 14,7%.
- **Ngưỡng tỉ lệ τ có vách đá**: τ=0–0,1 gain +36,0% (token-match 0,437),
  τ=0,3 +22,6%, τ=0,5 +14,2%, τ=0,7 +8,9%, τ=0,9 **0%** — tỉ lệ
  p(s)/p(t*) tại mismatch hiếm khi vượt 0,9 vì t* là argmax. Cứu luôn
  (τ=0, freq=0): +34,5% nhưng token-match 0,286.
- **Draft càng tệ, gain càng lớn và chất lượng càng sụp**: σ=0,25 gain
  1,3% (gần như không có gì để cứu), σ=1 +14,2%, σ=1,5 +32,7%
  (token-match 0,461), σ=3 +29,1% (0,487). ReTree ăn vào phần lãng phí của
  draft yếu; draft tốt thì cơ chế gần như vô hình.
- **Ngân sách cây**: gain 14,3% ở budget 4, 14,2% ở 16, còn 6,5% ở 64 —
  cây lớn tự chứa đường đúng sâu hơn nên ít mismatch để cứu. Mismatch xảy
  ra ở độ sâu trung bình 1,23–2,02; mỗi recovery cứu trung bình 0–0,96
  descendant đã chấm và thêm ~1,3–3,8 token/vòng quy đổi.
- **Stop-token guard chỉ lộ tác dụng khi τ lỏng**: τ=0 không guard →
  độ dài episode 88 → 175 token, stop_rate 0,83 → 0,67 (cứu qua cả stop).
  τ≥0,1 thì kiểm tra tỉ lệ đã tự chặn vì p(stop) áp đảo — guard là bảo
  hiểm cho cấu hình lỏng, không phải thành phần luôn hoạt động.
- **Path prior mạnh bất ngờ trong mô phỏng**: prior đơn thuần nâng baseline
  exact +11,1% mà không mất exactness; ReTree + prior +20,6% (weight 1),
  +27,6% (weight 2) với logp còn tốt hơn baseline. Cảnh báo: prior ở đây
  là tần suất token đã chấp nhận trong thế giới Markov lặp lại nhiều, mạnh
  hơn văn bản thật.
- **Oracle cùng cụm** (chỉ cứu khi sibling cùng cụm gần nghĩa với t*):
  gain +5,7%, token-match 0,873, cluster-match 0,962 — trần chất lượng nếu
  biết quan hệ gần nghĩa; bộ lọc tần suất + tỉ lệ của ReTree nằm giữa
  oracle và cứu luôn.
- **Trần số lần cứu/vòng không có tác dụng** (1, 2, 3 hay không trần cho
  cùng số liệu): sau một lần cứu, cây con còn lại nông nên hiếm khi cứu
  lần hai trong cùng vòng.
- **Đảo ngược số liệu bài báo**: length +11,8–12,9% nhưng speedup chỉ
  +9,3–10,5% hàm ý chi phí mỗi vòng tăng ~2,2–2,3% (kiểm tra candidate,
  thống kê, nhánh phụ) — hoặc accepted length đo trên phân phối khác
  speedup. Độ chặt cụm gần nghĩa (cluster_scale 0 → 1,8) đổi gain
  10,5% → 8,9% nhưng cluster-match 0,421 → 0,761: thế giới càng có cấu
  trúc gần nghĩa, cứu sibling càng rẻ về chất lượng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 benchmarks/bench_retree.py      # 10 bảng số liệu
```

## English summary

Simulation of ReTree (arXiv:2612.26034): tree speculative decoding at
temperature 0 where a target-supported sibling branch, already scored, is
recovered after a mismatch instead of being discarded, gated by mismatch
frequency statistics, a target-probability ratio, and a stop-token guard.
In a synthetic order-2 Markov world the mechanism reproduces the paper's
accepted-length gain (+14.2% at budget 16 vs the reported +11.8–12.9%) and
exposes its price: recovery is not exact (token match 0.700) yet mean
target log-probability barely moves. The frequency filter is mainly a
quality filter, the ratio threshold has a cliff near 0.9, the stop guard
only matters for loose thresholds, and gains grow as the draft worsens
while quality collapses.
