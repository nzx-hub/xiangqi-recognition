# -*- coding: utf-8 -*-
"""分类模块单元测试：字形、合成、模型前向、预处理一致性、拒识。"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from classify.dataset import SynthDataset, to_tensor
from classify.glyphs import GLYPHS, available_fonts, glyph_mask
from classify.infer import classify_batch
from classify.model import build_model, count_params
from classify.synthesize import make_background, make_piece
from interfaces import CROP_SIZE, MEAN, STD, ClassifyError


def test_fonts_available():
    fonts = available_fonts()
    assert fonts, "本机找不到可用字体，合成数据无法生成"
    for f in fonts:
        assert os.path.exists(f)


def test_all_14_glyphs_render():
    font = available_fonts()[0]
    for letter, chars in GLYPHS.items():
        for ch in chars:
            m = glyph_mask(ch, font, 64)
            assert m.shape == (64, 64)
            assert m.max() > 0.5, f"{ch} 渲染为空"
            assert 0.02 < m.mean() < 0.40, f"{ch} 墨量异常 {m.mean():.3f}"


def test_synth_shapes_and_dtype():
    rng = np.random.default_rng(0)
    fonts = available_fonts()
    for letter in ("R", "r", "K", "p"):
        img = make_piece(letter, rng, fonts)
        assert img.shape == (CROP_SIZE, CROP_SIZE, 3)
        assert img.dtype == np.uint8
    bg = make_background(rng)
    assert bg.shape == (CROP_SIZE, CROP_SIZE, 3)


def test_synth_is_deterministic():
    fonts = available_fonts()
    a = make_piece("N", np.random.default_rng(7), fonts)
    b = make_piece("N", np.random.default_rng(7), fonts)
    assert np.array_equal(a, b), "同 seed 必须完全可复现"


def test_model_forward():
    m = build_model("smallcnn", num_classes=15)
    m.eval()
    out = m(torch.zeros(4, 3, 64, 64))
    assert out.shape == (4, 15)
    assert count_params(m) < 1_000_000, "小模型应控制在 1M 参数内"


def test_preprocess_matches_contract():
    """训练与推理必须共用同一套归一化，BGR->RGB 只转一次。"""
    img = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    x = to_tensor(img)
    assert x.shape == (3, 64, 64)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    ref = (rgb - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    assert np.allclose(x.numpy(), ref.transpose(2, 0, 1), atol=1e-6)


def test_dataset_len_and_labels():
    ds = SynthDataset(n_per_class=4, base_seed=3, fonts=available_fonts(), bg_ratio=0.5)
    assert len(ds) == 14 * 4 + 2
    x, y = ds[0]
    assert x.shape == (3, 64, 64) and 0 <= y < 15


def test_infer_rejects_bad_crop():
    m = build_model("smallcnn", 15)
    bad = [{"col": 0, "row": 0, "crop": np.zeros((32, 32, 3), np.uint8)}]
    try:
        classify_batch(bad, model=m, device="cpu")
    except ClassifyError:
        return
    raise AssertionError("尺寸不对的 crop 应抛 ClassifyError")


def test_infer_batch_runs():
    m = build_model("smallcnn", 15).eval()
    rng = np.random.default_rng(0)
    pieces = [{"col": i, "row": 9,
               "crop": make_piece("R", rng, available_fonts())} for i in range(5)]
    preds = classify_batch(pieces, model=m, device="cpu")
    assert len(preds) == 5
    for idx, conf in preds:
        assert 0 <= idx < 15
        assert 0.0 <= conf <= 1.0


def _run_all():
    failed = []
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:                       # noqa: BLE001
            failed.append((name, e))
            print(f"  FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(_run_all())