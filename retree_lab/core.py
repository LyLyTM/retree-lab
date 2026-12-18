"""Mô phỏng cơ chế ReTree (arXiv:2612.26034).

Speculative decoding cây, nhiệt độ 0: draft dựng cây tối đa `budget` node,
target chấm mọi node song song, verification exact đi theo argmax của target.
Khi mismatch (argmax target không nằm trong các con của node hiện tại),
baseline dừng vòng và phát bonus token = argmax đó; các sibling đã được
target chấm cùng descendant của chúng bị bỏ phí.

ReTree cứu một sibling: kiểm tra (i) candidate đã xuất hiện bao nhiêu lần
tại mismatch với cùng target token (thống kê request-local), (ii) xác suất
target của candidate so với target token tại node hiện tại, (iii) stop-token
guard; nếu đạt, đi tiếp dọc nhánh đã cứu bằng logits gốc trong cùng ngân
sách cây. Lưu ý cơ chế này KHÔNG còn exact: token được cứu khác argmax của
target, nên độ dài chấp nhận tăng đổi lấy lệch khỏi greedy sequence — mô
phỏng đo chính đánh đổi đó.

Mô hình tổng hợp: Markov bậc 2 trên vocab V token chia cụm (cluster =
nhóm token gần nghĩa). Logits target theo ngữ cảnh (a2, a1):
ái lực cụm(a1)->cụm(b) + bigram token a1->b + ái lực cụm(a2)->cụm(b).
Draft = target logits + sigma*noise theo ngữ cảnh; sigma nhỏ = draft giống
target (tương quan sibling-target cao). Cây draft chọn node theo cumulative
draft probability kiểu DDTree. Python thuần, seed cố định, cache theo ngữ
cảnh.
"""

import heapq
import math
import random
from collections import defaultdict


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


class World:
    """Target/draft Markov bậc 2 với cấu trúc cụm token gần nghĩa."""

    def __init__(self, seed=0, vocab=64, clusters=8, sigma=1.0,
                 temp_target=0.8, temp_draft=1.0, cluster_scale=0.9,
                 bigram_scale=1.0, context_scale=0.6,
                 stop=False, stop_bonus=2.4):
        rng = random.Random(seed)
        self.rng = rng
        self.vocab = vocab
        self.clusters = clusters
        self.stop_token = vocab - 1 if stop else None
        self.cluster_of = [i * clusters // vocab for i in range(vocab)]
        self.affinity = [[rng.gauss(0, cluster_scale) for _ in range(clusters)]
                         for _ in range(clusters)]
        self.affinity2 = [[rng.gauss(0, context_scale)
                           for _ in range(clusters)]
                          for _ in range(clusters)]
        self.bigram = [[rng.gauss(0, bigram_scale) for _ in range(vocab)]
                       for _ in range(vocab)]
        self.pref = [rng.gauss(0, 0.5) for _ in range(vocab)]
        if stop:
            # Cụm cuối là cụm kết thúc dễ bước vào; từ đó target phát stop.
            for i in range(clusters):
                self.affinity[i][clusters - 1] += 0.8
        self.sigma = sigma
        self.temp_target = temp_target
        self.temp_draft = temp_draft
        self.stop_bonus = stop_bonus
        self._p_cache = {}
        self._q_cache = {}
        self._argmax_cache = {}
        self._rank_cache = {}

    def logits(self, ctx, for_draft=False):
        a2, a1 = ctx
        ca1, ca2 = self.cluster_of[a1], self.cluster_of[a2]
        row = [self.affinity[ca1][self.cluster_of[b]] + self.bigram[a1][b]
               + self.affinity2[ca2][self.cluster_of[b]] + self.pref[b]
               for b in range(self.vocab)]
        if self.stop_token is not None and not for_draft:
            if ca1 == self.clusters - 1:
                row[self.stop_token] = max(row) + self.stop_bonus
            else:
                row[self.stop_token] -= 3.0
        return row

    def p(self, ctx):
        if ctx not in self._p_cache:
            self._p_cache[ctx] = softmax(
                [x / self.temp_target for x in self.logits(ctx)])
        return self._p_cache[ctx]

    def q(self, ctx):
        if ctx not in self._q_cache:
            # Noise draft cố định theo ngữ cảnh (draft là một mô hình cố định).
            rng = random.Random(hash((ctx, self.sigma)) & 0xFFFFFFFF)
            base = self.logits(ctx, for_draft=True)
            self._q_cache[ctx] = softmax(
                [(base[b] + self.sigma * rng.gauss(0, 1)) / self.temp_draft
                 for b in range(self.vocab)])
        return self._q_cache[ctx]

    def argmax(self, ctx):
        if ctx not in self._argmax_cache:
            p = self.p(ctx)
            self._argmax_cache[ctx] = max(range(self.vocab), key=lambda b: p[b])
        return self._argmax_cache[ctx]

    def q_rank(self, ctx):
        if ctx not in self._rank_cache:
            q = self.q(ctx)
            self._rank_cache[ctx] = sorted(range(self.vocab),
                                           key=lambda b: -q[b])
        return self._rank_cache[ctx]

    def greedy_rollout(self, ctx, length):
        """Chuỗi greedy exact của target từ ngữ cảnh `ctx` (oracle)."""
        out = []
        a2, a1 = ctx
        for _ in range(length):
            nxt = self.argmax((a2, a1))
            out.append(nxt)
            a2, a1 = a1, nxt
            if nxt == self.stop_token:
                break
        return out


class Node:
    __slots__ = ("token", "parent", "children", "path_prob", "depth", "ctx")

    def __init__(self, token, parent, path_prob, depth, ctx):
        self.token = token          # token tại node (root: token cuối ngữ cảnh)
        self.parent = parent
        self.children = {}          # token -> Node
        self.path_prob = path_prob  # cumulative draft probability
        self.depth = depth
        self.ctx = ctx              # ngữ cảnh (a2, a1) để dự đoán con


def build_tree(world, ctx, budget, prior=None, prior_weight=0.0, top_k=8):
    """Dựng cây draft kiểu DDTree: chọn `budget` node có cumulative draft
    probability cao nhất (best-first), mỗi node đề xuất top_k con.

    prior request-local (path prior của ReTree) nhân thêm vào điểm chọn node.
    """
    root = Node(ctx[1], None, 1.0, 0, ctx)
    heap = []  # (-score, counter, parent, token, path_prob)
    counter = 0

    def push(parent):
        nonlocal counter
        q = world.q(parent.ctx)
        for child in world.q_rank(parent.ctx)[:top_k]:
            path_prob = parent.path_prob * q[child]
            score = path_prob
            if prior is not None and prior_weight:
                score *= math.exp(prior_weight * prior.get(child, 0.0))
            heapq.heappush(heap, (-score, counter, parent, child, path_prob))
            counter += 1

    push(root)
    added = 0
    while heap and added < budget:
        _, _, parent, child, path_prob = heapq.heappop(heap)
        if child in parent.children:
            continue
        node = Node(child, parent, path_prob, parent.depth + 1,
                    (parent.ctx[1], child))
        parent.children[child] = node
        added += 1
        push(node)
    return root


def count_nodes(root):
    return sum(1 + count_descendants(c) for c in root.children.values())


def count_descendants(node):
    return sum(1 + count_descendants(c) for c in node.children.values())


class Policy:
    """Chính sách verification: baseline exact hoặc ReTree với các guard."""

    def __init__(self, recover=False, tau=0.5, min_freq=1, guard=True,
                 max_recoveries=99, oracle_cluster=False):
        self.recover = recover
        self.tau = tau                  # ngưỡng p(s)/p(t*)
        self.min_freq = min_freq        # tần suất tối thiểu tại mismatch
        self.guard = guard              # stop-token guard
        self.max_recoveries = max_recoveries
        self.oracle_cluster = oracle_cluster  # chỉ cứu khi cùng cụm t*


def run_round(world, ctx, budget, policy, stats, prior=None,
              prior_weight=0.0):
    """Một vòng speculative decoding. Trả (tokens phát ra, thông tin vòng).

    stats: dict (candidate, target_token) -> số lần candidate xuất hiện tại
    mismatch với target token đó (request-local, cập nhật tại chỗ).
    """
    root = build_tree(world, ctx, budget, prior, prior_weight)
    emitted = []
    info = {"recoveries": 0, "mismatch_depth": None, "rescued_descendants": 0,
            "stopped": False, "nodes": count_nodes(root)}
    node = root
    while True:
        t_star = world.argmax(node.ctx)
        if t_star in node.children:
            node = node.children[t_star]
            emitted.append(t_star)
            if t_star == world.stop_token:
                info["stopped"] = True
                break
            if not node.children:
                bonus = world.argmax(node.ctx)  # lá đã chấm: bonus token
                emitted.append(bonus)
                info["stopped"] = bonus == world.stop_token
                break
            continue
        # Mismatch: argmax target không nằm trong các con của node.
        if info["mismatch_depth"] is None:
            info["mismatch_depth"] = node.depth + 1
        candidates = list(node.children.values())
        for c in candidates:
            stats[(c.token, t_star)] += 1
        recovered = None
        if policy.recover and candidates and \
                info["recoveries"] < policy.max_recoveries:
            p = world.p(node.ctx)
            s = max(candidates, key=lambda c: p[c.token])
            ratio = p[s.token] / p[t_star]
            freq = stats[(s.token, t_star)] - 1  # không tính lần hiện tại
            ok = ratio >= policy.tau and freq >= policy.min_freq
            if policy.guard and world.stop_token is not None and \
                    (t_star == world.stop_token or
                     s.token == world.stop_token):
                ok = False
            if policy.oracle_cluster and \
                    world.cluster_of[s.token] != world.cluster_of[t_star]:
                ok = False
            if ok:
                recovered = s
        if recovered is None:
            emitted.append(t_star)  # bonus token, kết thúc vòng
            info["stopped"] = t_star == world.stop_token
            break
        # Cứu sibling: phát token của sibling thay bonus, đi tiếp vào
        # descendant đã được chấm của nó trong cùng ngân sách cây.
        info["recoveries"] += 1
        info["rescued_descendants"] += count_descendants(recovered)
        emitted.append(recovered.token)
        node = recovered
        if recovered.token == world.stop_token:
            info["stopped"] = True
            break
        if not node.children:
            bonus = world.argmax(node.ctx)
            emitted.append(bonus)
            info["stopped"] = bonus == world.stop_token
            break
    return emitted, info


def run_episode(world, ctx, budget, policy, max_tokens=256,
                use_prior=False, prior_weight=1.0):
    """Sinh tối đa max_tokens (hoặc tới stop). Trả dict số liệu."""
    stats = defaultdict(int)
    prior = defaultdict(float) if use_prior else None
    emitted, rounds = [], 0
    recoveries = rescued = 0
    mismatch_depths = []
    cur = ctx
    stopped = False
    while len(emitted) < max_tokens and not stopped:
        tokens, info = run_round(world, cur, budget, policy, stats,
                                 prior, prior_weight)
        rounds += 1
        recoveries += info["recoveries"]
        rescued += info["rescued_descendants"]
        if info["mismatch_depth"] is not None:
            mismatch_depths.append(info["mismatch_depth"])
        emitted.extend(tokens)
        for t in tokens:
            cur = (cur[1], t)
        stopped = info["stopped"]
        if use_prior:
            for t in tokens:
                prior[t] = prior.get(t, 0.0) * 0.95 + 0.05
    emitted = emitted[:max_tokens]
    oracle = world.greedy_rollout(ctx, len(emitted))
    n = min(len(emitted), len(oracle))
    token_match = sum(1 for i in range(n)
                      if emitted[i] == oracle[i]) / max(n, 1)
    cluster_match = sum(
        1 for i in range(n)
        if world.cluster_of[emitted[i]] == world.cluster_of[oracle[i]]
    ) / max(n, 1)
    logp, cur = 0.0, ctx
    for t in emitted:
        logp += math.log(max(world.p(cur)[t], 1e-300))
        cur = (cur[1], t)
    return {
        "tokens": emitted,
        "rounds": rounds,
        "accepted_per_round": len(emitted) / max(rounds, 1),
        "recoveries": recoveries,
        "rescued_descendants": rescued,
        "mismatch_depths": mismatch_depths,
        "token_match": token_match,
        "cluster_match": cluster_match,
        "mean_logp": logp / max(len(emitted), 1),
        "stopped": stopped,
        "length": len(emitted),
    }


def evaluate(seeds=(0, 1, 2, 3), budget=16, policy=None, sigma=1.0,
             max_tokens=256, starts=((0, 8), (16, 24), (32, 40), (48, 56)),
             use_prior=False, prior_weight=1.0, **world_kw):
    """Trung bình qua nhiều seed/điểm bắt đầu."""
    policy = policy or Policy()
    rows = []
    for seed in seeds:
        world = World(seed=seed, sigma=sigma, **world_kw)
        for start in starts:
            rows.append(run_episode(world, start, budget, policy, max_tokens,
                                    use_prior, prior_weight))
    keys = ["accepted_per_round", "recoveries", "token_match",
            "cluster_match", "mean_logp", "length"]
    out = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    out["rounds"] = sum(r["rounds"] for r in rows) / len(rows)
    out["stop_rate"] = sum(1 for r in rows if r["stopped"]) / len(rows)
    depths = [d for r in rows for d in r["mismatch_depths"]]
    out["mean_mismatch_depth"] = sum(depths) / max(len(depths), 1)
    out["rescued_per_recovery"] = (
        sum(r["rescued_descendants"] for r in rows) /
        max(sum(r["recoveries"] for r in rows), 1))
    return out
