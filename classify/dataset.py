# -*- coding: utf-8 -*-
"""数据集：合成数据集（按需生成）与实拍数据集（目录读取）。

两条纪律：
    1) 合成样本每轮换 seed，等价于“每轮换一批新样本”，比固定增强更抗记忆；
    2) 实拍样本按**棋盘**分组划分（见 docs/C_IMPLEMENTATION.md），同一盘棋的所有 crop 只进一个集合。

预处理必须与推理端逐位一致：BGR -> RGB -> /255 -> (x-mean)/std -> CHW。
历史坑：训练只做了 /255 而推理多做了归一化，准确率会从 100% 掉到 30% 且不报错。
"""
import os
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from classify.glyphs import available_fonts
from classify.context import make_piece_in_context
from classify.synthesize import make_sample
from interfaces import CLASSES, CLASS_NAMES, CROP_SIZE, MEAN, STD

LABELS = list(CLASSES)            # 14 个棋种 + background
_MEAN = np.array(MEAN, np.float32).reshape(1, 1, 3)
_STD = np.array(STD, np.float32).reshape(1, 1, 3)


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """唯一的预处理函数：训练与推理都走它，禁止各写一份。"""
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (rgb - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class SynthDataset(Dataset):
    """按需生成，不落盘：len = 14×n_per_class + n_per_class×bg_ratio。

    seed 分两层：base_seed 决定“这一份数据集”，epoch 决定“这一轮的新样本”。
    """

    def __init__(self, n_per_class: int = 200, base_seed: int = 0, fonts: Sequence[str] = None,
                 size: int = CROP_SIZE, bg_ratio: float = 0.6, train: bool = True,
                 ctx_ratio: float = 0.5):
        self.n_per_class = n_per_class
        self.base_seed = base_seed
        self.fonts = list(fonts or available_fonts())
        if not self.fonts:
            raise RuntimeError("找不到可用字体，无法生成合成数据")
        self.size = size
        self.train = train
        self.epoch = 0
        self.bg_ratio = bg_ratio
        # 一半样本带「棋盘木纹 + 明暗渐变」，对齐 B 的外扩裁剪（见 classify/context.py）
        self.ctx_ratio = ctx_ratio
        n_bg = int(n_per_class * bg_ratio)
        self.items: List[Tuple[str, int]] = []
        for li, letter in enumerate(LABELS):
            n = n_bg if letter == "background" else n_per_class
            self.items.extend([(letter, li)] * n)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.items)

    def _rng(self, idx: int) -> np.random.Generator:
        key = (self.base_seed, self.epoch, idx) if self.train else (self.base_seed, 0, idx)
        return np.random.default_rng(abs(hash(key)) % (2 ** 32))

    def __getitem__(self, idx: int):
        letter, li = self.items[idx]
        rng = self._rng(idx)
        if letter != "background" and rng.random() < self.ctx_ratio:
            img = make_piece_in_context(letter, rng, self.fonts, self.size)
        else:
            img = make_sample(letter, rng, self.fonts, self.size)
        return to_tensor(img), li


class FolderDataset(Dataset):
    """实拍数据集：data/real/<class_name>/*.png，类名见 interfaces.CLASS_NAMES。"""

    def __init__(self, root: str, size: int = CROP_SIZE, train: bool = False):
        self.files: List[Tuple[str, int]] = []
        self.size = size
        self.train = train
        name2idx = {n: i for i, n in enumerate(CLASS_NAMES)}
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d)
            if not os.path.isdir(p) or d not in name2idx:
                continue
            for fn in sorted(os.listdir(p)):
                if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    self.files.append((os.path.join(p, fn), name2idx[d]))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        import cv2
        path, li = self.files[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(img), li


def class_weights(counts: dict, num_classes: int = len(LABELS)) -> torch.Tensor:
    """按样本数反比给权重，缓解帅/将只有 2 枚、兵/卒 5 枚的天然不均衡。"""
    c = np.array([max(1, counts.get(i, 1)) for i in range(num_classes)], np.float32)
    w = c.sum() / (len(c) * c)
    return torch.tensor(w, dtype=torch.float32)