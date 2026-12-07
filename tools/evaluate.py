# -*- coding: utf-8 -*-
"""C 的验收评测：在「合成棋盘 + GT 裁剪」上跑 N 盘，统计三个层次的指标。

为什么要分三层：
    单枚准确率 = 模型能力；
    棋盘级全对率 = 业务能力（32 枚全对很难，单枚 99% 也只有 72%）；
    状态分布 = 系统的诚实度（有多少盘被正确判成 invalid/empty，而不是硬编一个 FEN）。
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from assembly.fen import to_json
from classify.infer import load_default
from interfaces import CLASSES
from mocks import INITIAL_FEN
from tools.fake_detector import detect_from_gt
from tools.render_board import render_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "assets", "models")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, default=20)
    ap.add_argument("--jitter", type=float, default=1.5)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--fen", default=INITIAL_FEN)
    args = ap.parse_args(argv)

    clf = load_default()
    board = None
    total_piece, correct_piece, all_correct = 0, 0, 0
    warns = 0
    statuses = Counter()
    latencies = []

    for seed in range(args.boards):
        img, gt = render_board(args.fen, seed=seed)
        pieces = detect_from_gt(img, gt, jitter=args.jitter, drop_rate=args.drop, seed=seed)
        t0 = time.perf_counter()
        out = to_json(pieces, turn="red", classifier=clf)
        latencies.append((time.perf_counter() - t0) * 1000)

        pred = {(b["col"], b["row"]): b["piece"] for b in out["board"]}
        truth = {(g["col"], g["row"]): g["letter"] for g in gt}
        hit = sum(1 for k, v in truth.items() if pred.get(k) == v)
        total_piece += len(truth)
        correct_piece += hit
        all_correct += int(out["fen"] == args.fen and out["status"] == "ok")
        warns += len(out["warnings"])
        statuses[out["status"]] += 1

    report = {
        "boards": args.boards,
        "jitter_px": args.jitter,
        "drop_rate": args.drop,
        "piece_acc": correct_piece / max(1, total_piece),
        "board_all_correct": all_correct / args.boards,
        "status": dict(statuses),
        "warnings_per_board": warns / args.boards,
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    lines = [
        "# C 端到端评测报告",
        "",
        f"- 棋盘数：{report['boards']}（jitter={args.jitter}px，drop={args.drop:.0%}）",
        f"- 单枚准确率：**{report['piece_acc']*100:.2f}%**",
        f"- 棋盘级全对率：**{report['board_all_correct']*100:.1f}%**",
        f"- 状态分布：{report['status']}",
        f"- 每盘告警数：{report['warnings_per_board']:.2f}",
        f"- 组装+分类耗时：均值 {report['latency_ms_mean']:.1f} ms，P95 {report['latency_ms_p95']:.1f} ms",
    ]
    with open(os.path.join(OUT_DIR, "eval_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())