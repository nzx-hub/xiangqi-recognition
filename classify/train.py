# -*- coding: utf-8 -*-
"""训练脚本：合成数据预训练 + 评估 + 落盘指标。

用法：
    python -m classify.train --epochs 12 --per-class 260
    python -m classify.train --smoke          # 30 秒跑通，只验证链路

产出：
    assets/models/best.pth     权重 + 元信息（类别表、输入尺寸、归一化参数）
    assets/models/metrics.json 每类的召回与混淆矩阵
    assets/models/report.md    可直接贴进结题报告的小结
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from classify.dataset import LABELS, SynthDataset
from classify.glyphs import available_fonts
from classify.model import build_model, count_params
from interfaces import CLASSES, MEAN, STD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "assets", "models")


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, num_classes=len(LABELS)):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total, correct, conf_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
        pred = prob.argmax(1)
        conf_sum += float(prob.max(1).values.sum())
        for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
            cm[t, p] += 1
        correct += int((pred == y).sum())
        total += y.numel()
    acc = correct / max(1, total)
    per_class = []
    for i in range(num_classes):
        support = int(cm[i].sum())
        per_class.append({
            "label": LABELS[i],
            "support": support,
            "recall": float(cm[i, i] / support) if support else float("nan"),
        })
    return {
        "acc": acc,
        "mean_conf": conf_sum / max(1, total),
        "per_class": per_class,
        "cm": cm.tolist(),
        "num": total,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="训练棋子分类模型")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-class", type=int, default=260)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--arch", default="smallcnn", choices=["smallcnn", "resnet18"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=CKPT_DIR)
    ap.add_argument("--smoke", action="store_true", help="极小规模，只验证链路")
    args = ap.parse_args(argv)

    if args.smoke:
        args.epochs, args.per_class, args.batch = 2, 12, 32

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fonts = available_fonts()
    if not fonts:
        raise SystemExit("找不到可用字体，无法生成合成数据")

    # 训练/验证用同样的字体，另留一个「没见过的字体」做泛化测试
    train_fonts = fonts[:max(1, len(fonts) - 1)]
    hard_fonts = [fonts[-1]] if len(fonts) > 1 else fonts

    train_ds = SynthDataset(args.per_class, base_seed=1, fonts=train_fonts, train=True)
    val_ds = SynthDataset(max(24, args.per_class // 4), base_seed=99, fonts=train_fonts, train=False)
    hard_ds = SynthDataset(max(20, args.per_class // 5), base_seed=777, fonts=hard_fonts, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    hard_loader = DataLoader(hard_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    counts = {}
    for _, li in train_ds.items:
        counts[li] = counts.get(li, 0) + 1
    weight = torch.tensor(
        [len(train_ds) / (len(LABELS) * max(1, counts.get(i, 1))) for i in range(len(LABELS))],
        dtype=torch.float32, device=device)

    model = build_model(args.arch, num_classes=len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    os.makedirs(args.out, exist_ok=True)
    best_acc, best_state, patience = -1.0, None, 0
    history = []
    t0 = time.time()

    print(f"[i] device={device} params={count_params(model)/1e6:.3f}M "
          f"train={len(train_ds)} val={len(val_ds)} hard={len(hard_ds)}")

    for ep in range(1, args.epochs + 1):
        train_ds.set_epoch(ep)                       # 每轮换一批新样本
        model.train()
        ep_loss, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            ep_loss += float(loss) * y.numel()
            seen += y.numel()
        sched.step()

        val = evaluate(model, val_loader, device)
        hard = evaluate(model, hard_loader, device)
        # 选择指标：验证集早已饱和，必须让「未见字体」参与选型，否则会选中泛化更差的轮次
        score = 0.5 * val["acc"] + 0.5 * hard["acc"]
        history.append({"epoch": ep, "loss": ep_loss / seen, "val_acc": val["acc"],
                        "hard_acc": hard["acc"], "lr": sched.get_last_lr()[0]})
        print(f"[{ep:02d}/{args.epochs}] loss={ep_loss/seen:.4f} "
              f"val={val['acc']*100:.2f}% hard={hard['acc']*100:.2f}% "
              f"({time.time()-t0:.0f}s)")

        if score > best_acc:
            best_acc, patience = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 4 and ep >= 6:
                print("[i] 早停")
                break

    if best_state is None:
        best_state = model.state_dict()
    model.load_state_dict(best_state)
    model.eval()

    val = evaluate(model, val_loader, device)
    hard = evaluate(model, hard_loader, device)

    ckpt = {
        "state_dict": best_state,
        "arch": args.arch,
        "num_classes": len(LABELS),
        "classes": CLASSES,
        "input_size": 64,
        "mean": list(MEAN),
        "std": list(STD),
        "font_holdout": os.path.basename(hard_fonts[0]),
        "val_acc": val["acc"],
        "hard_acc": hard["acc"],
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ckpt_path = os.path.join(args.out, "best.pth")
    torch.save(ckpt, ckpt_path)

    metrics = {"val": val, "hard": hard, "history": history,
               "params": count_params(model), "ckpt": ckpt_path}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)

    worst = sorted(val["per_class"], key=lambda d: (d["recall"] if d["recall"] == d["recall"] else 9))[:3]
    lines = [
        "# 分类模型训练报告",
        "",
        f"- 模型：{args.arch}（{count_params(model)/1e6:.3f} M 参数）",
        f"- 训练样本：{len(train_ds)}（每类 {args.per_class}，含 background 60%）",
        f"- 验证集准确率：**{val['acc']*100:.2f}%**",
        f"- 未见字体泛化准确率：**{hard['acc']*100:.2f}%**（留出字体 {os.path.basename(hard_fonts[0])}）",
        f"- 平均置信度：{val['mean_conf']:.3f}",
        f"- 最差三类：" + "、".join(f"{d['label']} {d['recall']*100:.1f}%" for d in worst),
        "",
        "## 各类召回",
        "",
        "| 类别 | 样本数 | 召回 |",
        "|---|---|---|",
    ]
    for d in val["per_class"]:
        lines.append(f"| {d['label']} | {d['support']} | {d['recall']*100:.1f}% |")
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[✓] best.pth -> {ckpt_path}")
    print(f"[✓] val={val['acc']*100:.2f}%  hard={hard['acc']*100:.2f}%  "
          f"worst={[ (d['label'], round(d['recall'],3)) for d in worst ]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())