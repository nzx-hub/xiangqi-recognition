# 象棋识别系统

把一张实拍象棋棋盘照片，变成引擎能读懂的 JSON + FEN。

```
原始照片 → [A 预处理] → 正视图 (1000,900,3) → [B 检测] → List[Piece] → [C 分类·校验·组装] → JSON/FEN
```

## 快速开始（三条命令）

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows（macOS/Linux: source .venv/bin/activate）
pip install -r requirements.txt

python main.py --mock --turn red   # 不需要 A/B，用假数据空跑，应输出标准初始局面
python -m pytest tests -q         # 契约测试，必须全绿
```

成员 C 的链路可以完全独立跑通（不依赖 A/B）：

```bash
python -m classify.train --epochs 12 --per-class 260   # 训练分类模型（约 7 分钟）
python -m classify.infer                               # 单枚抽查：红黑车/马必须分开
python main.py --demo --turn red                          # 合成棋盘 -> 真分类器 -> JSON/FEN
python -m tools.evaluate --boards 20                   # 单枚/棋盘级准确率、状态分布
```

`--demo` 的预期结果（节选）：

```json
{"status": "ok", "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"}
```

空跑预期输出（节选）：

```json
{
  "version": 1,
  "status": "ok",
  "turn": "red",
  "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
}
```

真实链路（需要 A/B 的模块已合入）：

```bash
python main.py photo.jpg --turn black
```

`turn` 必须显式给出——单张照片推不出轮到谁走。

## 目录结构

```
interfaces.py        契约的唯一权威定义（冻结，改动走三人确认）
mocks.py             假数据：完整初始局面 32 枚，用于解耦开发
main.py              端到端入口 recognize() / demo()，永不返回 None
preprocess/          A：矫正与增强
detect/              B：棋子定位与裁剪
classify/            C：字形渲染、合成数据、模型、训练、批量推理
assembly/            C：坐标装配 / 合法性校验 / FEN
tools/               C：渲染合成棋盘、GT 版检测器、端到端评测
tests/test_contract.py  契约测试（每次 PR 必须全绿）
tests/test_classify.py  分类单元测试
tests/test_integration.py  C 全链路验收（合成棋盘 -> FEN）
tests/public_set/    公共测试集 20 张 + manifest.csv（冻结）
docs/INTERFACE.md    契约一页说明
docs/INTERFACE_CHANGELOG.md  变更记录
docs/C_IMPLEMENTATION.md     C 的实现说明（分类 + 集成）
```

## 成员 C 的产出

| 能力 | 模块 | 实测 |
|---|---|---|
| 14 类棋子 + background 拒识 | `classify/` | 验证集 100%，未见字体 98.8% |
| 合成数据（无需实拍即可开训） | `classify/synthesize.py`、`context.py` | 一晚上数千张，类别均衡 |
| 组装与 FEN | `assembly/` | 初始局面逐字符还原 |
| 校验与错误码 | `assembly/rules.py` | 6 类规则、12 个错误码 |
| 端到端 | `main.py`、`tools/` | 20/20 盘全对，83 ms/盘 |

详见 [docs/C_IMPLEMENTATION.md](docs/C_IMPLEMENTATION.md)。

## 拍摄规范（不满足会导致预处理失败）

- 棋盘**四个外角**必须完整落在画面内，缺一个角透视变换即失效。
- 正上方 ±30° 以内，棋盘占画面 70% 以上。
- 避免强阴影与顶灯直射；塑封棋盘/光面棋子会反光，CLAHE 会把反光放大成白斑。
- 单张照片只拍一个棋盘，不要有手部遮挡。

## 分支与合并

```
main                受保护，禁止直推
feature/preprocess  A
feature/detect      B
feature/classify    C
```

1. 从 main 切分支 → 开发 → `pytest` 全绿 → PR。
2. `CODEOWNERS` 决定谁来 review；`interfaces.py` 只有成员 C 能改。
3. 契约变更必须在同一个 PR 里更新 `docs/INTERFACE_CHANGELOG.md`，CI 会检查。
4. 合并后由维护人打 tag（`v1.x-interface`、`dataset-v1`、`model-v1`），并在群里公告。

## 模型文件

不提交到仓库。训练好的权重放在 GitHub Release：

```bash
# 发布
gh release create model-v1 assets/models/best.onnx --notes "15 类分类器，验证集 98.6%"
# 使用
# 下载后放到 assets/models/，md5 应与 Release 说明一致
```

## 已知限制

- 仅保证正拍（±15°）与室内均匀光；强反光、大角度斜拍会漏检。
- 分类覆盖 14 个棋种，简繁字形均支持，但异形/手写棋子未验证。
- 只校验「局面是否可能存在」，不校验走法合法性。
- FEN 末尾的回合计数固定为 `0 1`，真实回合由 `turn` 字段表达。
- 本期只支持「红方在画面下方」；红方在上的照片不保证 FEN 方向，需走 v1.3 变更。
- 正视图网格区四周固定留 `BOARD_MARGIN=56` 像素，边界棋子才不会被裁掉一半。

## 状态字段约定

| status | 含义 | 上层建议 |
|---|---|---|
| `ok` | 识别成功且局面合法 | 直接使用 |
| `empty` | 没识别到任何棋子 | 提示重拍 |
| `invalid` | 局面不可能存在（两个帅、将帅照面等） | 展示错误码，提示重拍或人工核对 |
| `error` | 链路异常（预处理/检测/分类失败） | 展示 `hint` 字段 |