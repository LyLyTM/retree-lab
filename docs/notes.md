# Ghi chú mô phỏng ReTree

## Nguồn

- ReTree: Reusing Target-Scored Branches for Training-Free Speculative
  Decoding to Accelerate LLM Inference, arXiv:2612.26034, nộp 16/12/2026.
  Abstract đối chiếu trực tiếp 18/12/2026: kiểm tần suất candidate tại
  mismatch cùng target token, so xác suất target tại node hiện tại,
  stop-token guard, đi tiếp nhánh đã cứu bằng logits gốc trong cùng ngân
  sách cây, path prior request-local; temp 0 budget 16 node speedup hơn
  DDTree 9,3–10,5%, mean accepted length hơn 11,8–12,9%, accuracy MATH-500
  gần DDTree, ablation cho thấy sibling recovery tạo gain tốc độ.

## Lựa chọn mô hình

- Markov bậc 2, vocab 64, 8 cụm token gần nghĩa: logits target = ái lực
  cụm + bigram token + ngữ cảnh cụm bậc hai. Draft = logits target +
  σ·noise cố định theo ngữ cảnh (draft là mô hình cố định, không nhiễu lại
  mỗi vòng). σ điều khiển tương quan sibling–target.
- Cây draft kiểu DDTree: chọn budget node theo cumulative draft
  probability (best-first, mỗi node đề xuất top-8 con). Verification greedy
  exact; bonus token tại mismatch/lá như speculative decoding chuẩn.
- Recovery: candidate = con có p_target cao nhất tại node mismatch; điều
  kiện p(s)/p(t*) ≥ τ, tần suất (s, t*) tại các mismatch trước ≥ min_freq,
  guard chặn khi t* hoặc s là stop token. Phát s thay bonus, đi tiếp vào
  descendant đã chấm.
- Chất lượng: token/cluster match với greedy oracle cùng điểm bắt đầu +
  mean logp target của chuỗi đã phát. Baseline exact trùng oracle theo
  định nghĩa (có test).
- Thế giới stop: cụm cuối là cụm kết thúc, target phát stop từ đó, draft
  không thấy bonus stop (draft yếu ở stop như thực tế) nên stop thường
  vắng mặt trong cây và mismatch tại stop xảy ra thật.

## Giới hạn

- Không phải LLM thật: không có ngữ nghĩa dài hạn, cụm gần nghĩa là giả
  định của mô phỏng; token-match thấp không đồng nghĩa accuracy thấp —
  chính bài báo báo accuracy gần giữ nguyên, và logp trong mô phỏng cũng
  gần như không đổi.
- Path prior tần suất token mạnh hơn thực tế vì thế giới Markov lặp lại;
  con số +11,1% baseline / +27,6% kết hợp nên đọc như trần cơ chế, không
  phải dự báo.
- Chi phí draft/target coi như cố định theo vòng; đảo ngược overhead
  2,2–2,3% là suy luận từ hai khoảng số của bài báo, không đo trực tiếp.
- Nhiệt độ >0 (sampling) chưa mô phỏng: recovery khi sampling cần hiệu
  chỉnh phân phối để giữ exactness, khác hẳn temp 0.

## Hướng v0.2

- Sampling temp >0 với hiệu chỉnh rejection cho nhánh đã cứu, đo KL phân
  phối đầu ra so với target.
- Draft học được (bigram ước lượng từ mẫu target) thay nhiễu Gaussian.
- Ngân sách cây phân bổ lại sau recovery (node chưa dùng của nhánh chết
  chuyển cho nhánh đã cứu) so với giữ nguyên.
- Thống kê tần suất có decay / chia sẻ giữa request cùng phiên.
