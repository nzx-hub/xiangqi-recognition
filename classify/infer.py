# -*- coding: utf-8 -*-
"""推理：List[Piece] -> [(类别索引, 置信度), ...]

两条铁律写在这一层，且只写一次：
    1) crop 是 BGR，模型吃的是 RGB —— 必须在这里 cvtColor；
    2) 所有 crop 攒成一个 batch 一次前向，而不是逐枚推理。
"""
import os
from functools import lru_cache
from typing import List, Sequence, Tuple

import numpy as np
import torch

from classify.model import build_model
from interfaces import CLASSES, CROP_SIZE, MEAN, STD, ClassifyError

DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "assets", "models", "best.pth")


class PieceClassifier:
    """把权重、设备、预处理绑在一起，供 to_json 以 callable 形式调用。"""

    def __init__(self, ckpt_path: str = None, device: str = None, batch: int = 32,
                 thresh: float = 0.60):
        self.ckpt_path = ckpt_path or os.environ.get("XQ_CKPT", DEFAULT_CKPT)
        if not os.path.exists(self.ckpt_path):
            raise ClassifyError(
                f"找不到模型权重：{self.ckpt_path}。请先训练（python -m classify.train）"
                f"或从 GitHub Release 下载 model-v1")
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.classes: Sequence[str] = ckpt.get("classes", list(CLASSES))
        self.size = int(ckpt.get("input_size", CROP_SIZE))
        self.mean = np.array(ckpt.get("mean", MEAN), dtype=np.float32)
        self.std = np.array(ckpt.get("std", STD), dtype=np.float32)

        self.model = build_model(ckpt.get("arch", "smallcnn"), num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.batch = batch
        self.thresh = thresh

    # ---- 单张预处理：与训练共用 dataset.to_tensor，杜绝两处各写一份 ----
    def _prep(self, crop: np.ndarray) -> torch.Tensor:
        if crop is None or crop.shape != (self.size, self.size, 3):
            raise ClassifyError(f"crop 违约：期望 {(self.size, self.size, 3)}，实际 {getattr(crop, 'shape', None)}")
        if crop.dtype != np.uint8:
            raise ClassifyError(f"crop 必须是 uint8，实际 {crop.dtype}")
        from classify.dataset import to_tensor
        return to_tensor(crop)

    @torch.no_grad()
    def predict(self, pieces: List[dict]) -> List[Tuple[int, float]]:
        if pieces is None:
            raise ClassifyError("pieces 不得为 None，空结果请传 []")
        if not pieces:
            return []
        out: List[Tuple[int, float]] = []
        for i in range(0, len(pieces), self.batch):
            chunk = pieces[i:i + self.batch]
            xb = torch.stack([self._prep(p["crop"]) for p in chunk]).to(self.device)
            prob = torch.softmax(self.model(xb), dim=1).cpu().numpy()
            for j in range(len(chunk)):
                k = int(prob[j].argmax())
                out.append((k, float(prob[j, k])))
        return out

    def __call__(self, pieces: List[dict]):
        return self.predict(pieces)


@lru_cache(maxsize=2)
def load_default(ckpt_path: str = None, device: str = None) -> PieceClassifier:
    """进程内单例：模型只加载一次（首次调用约 0.3 s）。"""
    return PieceClassifier(ckpt_path=ckpt_path, device=device)


def classify_batch(pieces: List[dict], model=None, classes=None, device=None,
                   batch: int = 32, thresh: float = 0.60) -> List[Tuple[int, float]]:
    """to_json 的默认分类器入口。

    model 可以是：
        None                 -> 加载 assets/models/best.pth
        nn.Module            -> 直接拿去做前向（测试用）
        PieceClassifier      -> 直接调用
    """
    if model is None:
        model = load_default(device=device)
    if isinstance(model, torch.nn.Module):
        model.eval()
        clf = PieceClassifier.__new__(PieceClassifier)     # 复用预处理，不读盘
        clf.model, clf.device, clf.batch = model, (device or "cpu"), batch
        clf.size, clf.mean, clf.std = CROP_SIZE, np.array(MEAN, np.float32), np.array(STD, np.float32)
        clf.classes, clf.thresh = list(classes or CLASSES), thresh
        return clf.predict(pieces)
    return model.predict(pieces)


if __name__ == "__main__":
    import cv2
    from classify.synthesize import make_piece
    from classify.glyphs import available_fonts

    clf = load_default()
    rng = np.random.default_rng(0)
    letters = ["R", "r", "N", "n", "K", "k", "P", "p"]
    pieces = [{"col": i, "row": 9, "crop": make_piece(L, rng, available_fonts())}
              for i, L in enumerate(letters)]
    for L, (idx, conf) in zip(letters, clf.predict(pieces)):
        print(f"真值 {L} -> 预测 {clf.classes[idx]}  conf={conf:.3f}")