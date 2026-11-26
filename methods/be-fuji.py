"""自分の手法のひな形。このファイルをコピーして methods/<GitHubユーザー名>.py を作る。

    cp methods/template.py methods/<GitHubユーザー名>.py
    python methods/<GitHubユーザー名>.py
        -> 評価結果を表示し、submissions/<GitHubユーザー名>.json を書き出す

変更してよいのは methods/ と submissions/ の自分のファイルだけです(共通コードは変更しない)。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import heapq
import math
import random

from bridgerecovery.evaluate import Evaluator
from bridgerecovery.io import load_graph, load_scenario, save_order

METHOD_NAME = "dynamic_greedy+local_search+annealing"


def solve(ev: Evaluator) -> list[str]:
    """復旧する順に bridge_id を並べたリストを返す。

    使える情報:
        ev.ids                      被災橋梁の bridge_id のリスト
        ev.repair_days[bid]         各橋の復旧日数
        ev.scenario.crews           復旧班の数
        ev.scenario.bridges         各橋の詳細(名前・道路種別・長さ・座標・辺)
        ev.accessibility(closed)    閉鎖中の橋(ev.ids のインデックス集合)でのアクセス性
        ev.evaluate(order)          順序全体のスコア(試行錯誤に使ってよい)
    """
    # 動的貪欲法:
    #   復旧班のスケジュールを実際にたどり、班が空いた時刻 t ごとに次の橋を1本選ぶ。
    #   候補 i を選ぶと完了は f = t + d_i。その時点で開通している橋
    #   (= 完了時刻が f 以前の割当て済みの橋)を前提に、i を開けたときの改善量 g_i を求める。
    #   スコアへの寄与は g_i × (H - f) / H なので、
    #   「寄与 ÷ 班を占有する日数」 = g_i × (H - f) / d_i が最大の橋を選ぶ。
    H = ev.scenario.horizon_days
    d = [ev.repair_days[b] for b in ev.ids]
    n = len(ev.ids)

    free = [(0.0, c) for c in range(ev.scenario.crews)]  # (空く時刻, 班番号)
    heapq.heapify(free)
    finish: dict[int, float] = {}  # 割当て済みの橋 -> 完了時刻
    order: list[str] = []

    while len(finish) < n:
        t, c = heapq.heappop(free)
        best_i, best_key = None, None
        for i in range(n):
            if i in finish:
                continue
            f = t + d[i]
            # f の時点で閉鎖中の橋 = 未割当て + 割当て済みだが f より後に完了する橋
            closed = frozenset(j for j in range(n) if j not in finish or finish[j] > f)
            gain = ev.accessibility(closed)[0] - ev.accessibility(closed - {i})[0]
            value = gain * max(H - f, 0.0) / d[i]
            key = (value, -d[i])  # 同点(改善 0 など)なら短い橋を先に
            if best_key is None or key > best_key:
                best_i, best_key = i, key
        finish[best_i] = t + d[best_i]
        order.append(ev.ids[best_i])
        heapq.heappush(free, (finish[best_i], c))
    order = local_search(ev, order)
    order = simulated_annealing(ev, order)
    return local_search(ev, order)  # 焼きなましの最良解を最後に山登りで仕上げる


SEED = 2026  # 乱数シード(再現性のため固定して記録)


def simulated_annealing(ev: Evaluator, order: list[str], iters: int = 4000,
                        t0: float = 2e-3, t_end: float = 1e-5, seed: int = SEED,
                        verbose: bool = True) -> list[str]:
    """焼きなまし法(Metropolis 基準 + 幾何冷却)。

    近傍は挿入と交換をランダムに選ぶ。スコア差 Δ が負なら必ず採用し、
    正でも確率 exp(-Δ/T) で採用する(局所最適から抜け出すため)。
    温度 T は t0 から t_end へ等比的に下げる。これまでの最良解を返す。
    """
    rng = random.Random(seed)
    n = len(order)
    cur = list(order)
    cur_s = ev.evaluate(cur).score_minutes
    best, best_s = list(cur), cur_s
    alpha = (t_end / t0) ** (1.0 / iters)
    T = t0
    accepted = 0
    for _ in range(iters):
        i, j = rng.sample(range(n), 2)
        cand = list(cur)
        if rng.random() < 0.5:
            cand.insert(j, cand.pop(i))
        else:
            cand[i], cand[j] = cand[j], cand[i]
        s = ev.evaluate(cand).score_minutes
        delta = s - cur_s
        if delta < 0 or rng.random() < math.exp(-delta / T):
            cur, cur_s = cand, s
            accepted += 1
            if s < best_s - 1e-9:
                best, best_s = list(cand), s
        T *= alpha
    if verbose:
        print(f"[annealing] seed={seed} iters={iters} accepted={accepted} best={best_s:.4f}")
    return best


def local_search(ev: Evaluator, order: list[str], verbose: bool = True) -> list[str]:
    """挿入近傍(1橋を別の位置へ移す)と交換近傍(2橋を入れ替える)による山登り法。

    ev.evaluate で順序全体を直接評価するので、組合せ効果や班の並列性もそのまま反映される。
    改善が見つかったら即採用(first improvement)し、1周しても改善がなければ終了。
    乱数は使わないので結果は決定的。
    """
    best = list(order)
    best_score = ev.evaluate(best).score_minutes
    n = len(best)
    if verbose:
        print(f"[local search] start score={best_score:.4f}")
    improved = True
    while improved:
        improved = False
        # 挿入近傍
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                cand = best[:i] + best[i + 1:]
                cand.insert(j, best[i])
                s = ev.evaluate(cand).score_minutes
                if s < best_score - 1e-9:
                    best, best_score, improved = cand, s, True
                    if verbose:
                        print(f"  insert {cand[j]} {i}->{j}: {best_score:.4f}")
        # 交換近傍
        for i in range(n):
            for j in range(i + 1, n):
                cand = list(best)
                cand[i], cand[j] = cand[j], cand[i]
                s = ev.evaluate(cand).score_minutes
                if s < best_score - 1e-9:
                    best, best_score, improved = cand, s, True
                    if verbose:
                        print(f"  swap {cand[i]}<->{cand[j]}: {best_score:.4f}")
    return best


if __name__ == "__main__":
    name = Path(__file__).stem
    ev = Evaluator(load_graph(), load_scenario())
    order = solve(ev)
    print(ev.evaluate(order).summary())
    if name != "template":
        out = ROOT / "submissions" / f"{name}.json"
        save_order(order, out, method=METHOD_NAME, author=name)
        print(f"-> {out}")
    else:
        print("(template.py のままでは提出ファイルを書き出しません。コピーしてから実行してください)")
