"""Benchmark mô phỏng ReTree (arXiv:2612.26034): 10 bảng.

Chạy: python3 benchmarks/bench_retree.py
Mặc định: vocab 64, 8 cụm, Markov bậc 2, sigma=1, budget=16,
6 seed x 4 điểm bắt đầu x 256 token/episode trừ khi ghi khác.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retree_lab.core import Policy, evaluate

SEEDS = tuple(range(6))
FULL = Policy(recover=True, tau=0.5, min_freq=1)
BASE = Policy()


def ev(**kw):
    kw.setdefault("seeds", SEEDS)
    return evaluate(**kw)


def gain(r, b):
    return (r["accepted_per_round"] / b["accepted_per_round"] - 1) * 100


def row(label, r, b=None):
    g = f" gain={gain(r, b):+6.1f}%" if b else ""
    print(f"{label:34s} len/round={r['accepted_per_round']:.3f}{g} "
          f"rec={r['recoveries']:5.1f} tok={r['token_match']:.3f} "
          f"clu={r['cluster_match']:.3f} logp={r['mean_logp']:.3f}")


def main():
    t0 = time.time()

    print("== 1. Ngân sách cây (sigma=1, tau=0,5, min_freq=1) ==")
    for budget in (4, 8, 16, 32, 64, 128):
        b = ev(budget=budget, policy=BASE)
        r = ev(budget=budget, policy=FULL)
        row(f"budget={budget} baseline", b)
        row(f"budget={budget} ReTree", r, b)

    print("\n== 2. Chất lượng draft / tương quan sibling-target (budget=16) ==")
    for sigma in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        b = ev(sigma=sigma, policy=BASE)
        r = ev(sigma=sigma, policy=FULL)
        row(f"sigma={sigma} baseline", b)
        row(f"sigma={sigma} ReTree", r, b)

    print("\n== 3. Ngưỡng tỉ lệ xác suất tau (min_freq=1) ==")
    b = ev(policy=BASE)
    row("baseline", b)
    for tau in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        row(f"tau={tau}", ev(policy=Policy(recover=True, tau=tau,
                                           min_freq=1)), b)

    print("\n== 4. Ngưỡng tần suất min_freq + đường cong học request-local ==")
    for mf in (0, 1, 2, 3, 5):
        row(f"min_freq={mf}", ev(policy=Policy(recover=True, tau=0.5,
                                               min_freq=mf)), b)
    for length in (64, 256, 1024):
        bl = ev(policy=BASE, max_tokens=length)
        rl = ev(policy=FULL, max_tokens=length)
        row(f"episode {length} token", rl, bl)

    print("\n== 5. Ablation từng thành phần (budget=16, sigma=1) ==")
    row("baseline exact", b)
    row("ReTree đầy đủ", ev(policy=FULL), b)
    row("bỏ freq (min_freq=0)",
        ev(policy=Policy(recover=True, tau=0.5, min_freq=0)), b)
    row("bỏ tỉ lệ (tau=0)",
        ev(policy=Policy(recover=True, tau=0.0, min_freq=1)), b)
    row("cứu luôn (tau=0, freq=0)",
        ev(policy=Policy(recover=True, tau=0.0, min_freq=0)), b)
    row("oracle cùng cụm",
        ev(policy=Policy(recover=True, tau=0.5, min_freq=1,
                         oracle_cluster=True)), b)

    print("\n== 6. Stop-token guard (thế giới có stop, trần 512 token) ==")
    bs = ev(policy=BASE, stop=True, max_tokens=512)
    print(f"{'baseline':34s} stop_rate={bs['stop_rate']:.2f} "
          f"length={bs['length']:.1f} len/round={bs['accepted_per_round']:.3f}")
    for tau in (0.0, 0.1, 0.3):
     for guard in (True, False):
        r = ev(policy=Policy(recover=True, tau=tau, min_freq=0, guard=guard),
               stop=True, max_tokens=512)
        print(f"{'ReTree tau=' + str(tau) + ' guard=' + str(guard):34s} "
              f"stop_rate={r['stop_rate']:.2f} length={r['length']:.1f} "
              f"len/round={r['accepted_per_round']:.3f} "
              f"rec={r['recoveries']:.1f}")

    print("\n== 7. Độ sâu mismatch và descendant được cứu ==")
    for budget in (8, 16, 32, 64):
        bb = ev(budget=budget, policy=BASE)
        r = ev(budget=budget, policy=FULL)
        extra = (256 / bb["rounds"] and
                 (r["accepted_per_round"] - bb["accepted_per_round"])
                 * r["rounds"] / max(r["recoveries"], 1e-9))
        print(f"budget={budget:3d} mismatch_depth="
              f"{bb['mean_mismatch_depth']:.2f} "
              f"descendant_cứu/recovery={r['rescued_per_recovery']:.2f} "
              f"token_thêm/recovery~{extra:.2f}")

    print("\n== 8. Path prior phân bổ candidate ==")
    row("baseline không prior", b)
    row("baseline có prior", ev(policy=BASE, use_prior=True), b)
    row("ReTree không prior", ev(policy=FULL), b)
    row("ReTree có prior", ev(policy=FULL, use_prior=True), b)
    for w in (0.5, 2.0):
        row(f"ReTree prior_weight={w}",
            ev(policy=FULL, use_prior=True, prior_weight=w), b)

    print("\n== 9. Trần số lần cứu mỗi vòng ==")
    for cap in (1, 2, 3, 99):
        row(f"max_recoveries={cap}",
            ev(policy=Policy(recover=True, tau=0.3, min_freq=0,
                             max_recoveries=cap)), b)

    print("\n== 10. Đảo ngược số liệu bài báo + độ chặt cụm gần nghĩa ==")
    # tau cho gain ~12% ở budget 16 (nội suy từ bảng 3).
    taus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    gains = [gain(ev(policy=Policy(recover=True, tau=t, min_freq=1)), b)
             for t in taus]
    print("tau:", taus)
    print("gain%:", [round(g, 1) for g in gains])
    # Speedup 9,3-10,5% vs accepted length 11,8-12,9%: overhead/vòng hàm ý.
    for length_gain, speedup in ((11.8, 9.3), (12.9, 10.5)):
        overhead = (1 + length_gain / 100) / (1 + speedup / 100) - 1
        print(f"length +{length_gain}% speedup +{speedup}% -> "
              f"chi phí/vòng tăng hàm ý {overhead * 100:.1f}%")
    for cs in (0.0, 0.9, 1.8):
        bc = ev(policy=BASE, cluster_scale=cs)
        rc = ev(policy=FULL, cluster_scale=cs)
        row(f"cluster_scale={cs} ReTree", rc, bc)

    print(f"\nTổng thời gian: {time.time() - t0:.0f} giây")


if __name__ == "__main__":
    main()
