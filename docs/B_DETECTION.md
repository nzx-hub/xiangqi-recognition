# B 模块（目标检测）实现说明

## 一、任务明确

- **B（目标检测）**：在这张正视图上，找出“哪些交叉点上有棋子”，给出每枚棋子的
  中心、框、裁剪小图和逻辑坐标 `(col, row)`。**不判断棋子是车还是马**——那是 C 的分类器做的。

接口签名（契约冻结）：

```python
from detect.locator import detect
pieces: list[dict] = detect(board_img)   # board_img: (1000,900,3) BGR uint8
```

## 二、交付清单

| 文件 | 作用 |
|---|---|
| `detect/__init__.py` | 模块导出，对外只暴露 `detect` 和 `DetectError` |
| `detect/locator.py` | 检测主实现：交点遍历、前景判定、质心修正、裁剪、去重、异常处理 |
| `tools/detect_selftest.py` | B 模块自测脚本：初始局面 / 空棋盘 / 边界棋子，统计召回与误检 |
| `docs/B_DETECTION.md` | 本说明文档 |

没有改动任何契约文件（`interfaces.py`、`mocks.py`、`tests/test_contract.py`）。

## 三、如何运行

在 `repo-starter/` 目录下：

```bash
# 1. 建虚拟环境并装依赖（B 只需要 numpy / opencv / pytest，torch 是 C 的依赖）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # 或只装 numpy opencv-python pytest pillow

# 2. 跑 B 自测（合成棋盘，不需要实拍照片）
python -m tools.detect_selftest

# 3. 想看画了框的标注图
python -m tools.detect_selftest --save out_detect
# 图在 out_detect/ 下：initial_0.png …、edge.png

# 4. 跑 B 的单元测试（自带合成棋盘，不依赖 torch）
python -m pytest tests/test_detect.py -q

# 5. 跑项目契约测试（应全绿）
python -m pytest tests/test_contract.py -q
```

> 说明：`tests/test_classify.py`、`tests/test_integration.py` 顶层依赖 `torch`，
> 那是成员 C 分类器的环境；没装 torch 时这两个文件收集失败，与 B 模块无关。
> 要跑完整链路，按 C 的说明安装 torch 即可。

### 自测预期结果

```text
[初始局面 seed=0..4] gt=32 det=32 hit=32 extra=0 miss=0 recall=1.00
[空棋盘]           gt=0  det=0
[边界棋子]         gt=4  det=4 hit=4 extra=0 miss=0 recall=1.00
结果: 全部通过
```

## 四、检测原理

### 4.1 为什么不用“在整张图上搜棋子”

普通目标检测要在整张图里找物体在哪。但这个项目里，**棋盘在 A 阶段已经被矫正成固定网格**：
9 列 × 10 行交叉点，每个交点的理论像素坐标由契约公式直接给定：

```text
x = 56 + col * (900 - 2*56) / 8      # 横向格距 ≈ 98.5 px
y = 56 + row * (1000 - 2*56) / 9     # 纵向格距 ≈ 98.67 px
```

所以 B 只需要回答一个更简单的问题：**这 90 个交点里，哪些上面压了棋子？**

### 4.2 五步流程

1. **遍历交点**：对每个 `(col, row)` 算出理论中心 `(ex, ey)`。
2. **取局部窗口**：在交点周围画一个内圆（覆盖棋子中心）和一圈外围背景环（当地背景参照）。
3. **前景判定**：比较内圆与背景环——棋子是一块相对均匀、明显亮于木色棋盘的圆片；
   统计内圆里“明显亮于背景”的像素占比 `bright_ratio`，以及内外平均亮度差 `gap`，
   合成一个检测置信度 `conf`。达到阈值就认为有棋子。
4. **质心修正中心**：若命中，用亮像素的灰度质心把中心从理论交点轻轻拉到真实棋子中心
   （偏移被限制在半格内，防止跑飞），再映射回最近的 `(col, row)`。
5. **裁剪与去重**：按契约规则裁 64×64 彩色小图；同一交点只保留一枚。

### 4.3 裁剪规则（契约 4.3 节）

- 以棋子中心为中心、棋子直径 `side ≈ 格距 × 0.94` 取框；
- 裁剪小图时外扩 10% 补成正方形；
- 贴边棋子用 `BORDER_REFLECT`（反射）补边，**不留黑边**；
- 缩放到 `64×64`，BGR、`uint8`，取自彩色原图（不是灰度图）。

## 五、输出的 Piece 字段

| 字段 | 类型 | 约束 / 含义 |
|---|---|---|
| `center_x` | int | 棋子中心像素 X，`0 <= x < 900` |
| `center_y` | int | 棋子中心像素 Y，`0 <= y < 1000` |
| `bbox` | `(x, y, w, h)` | 四值均为正整数，框完整落在图内 |
| `crop` | ndarray | `(64, 64, 3)` BGR uint8，裁自彩色原图 |
| `col` | int | `0..8`，自左向右 |
| `row` | int | `0..9`，自上向下；`row=0` 黑方底线，`row=9` 红方底线 |
| `conf` | float | **检测置信度** 0~1（前景/背景对比强度）；不是分类置信度，分类置信度由 C 回填 |

失败语义（契约 3.3）：

- 没棋子 → 返回 `[]`，**不是** `None`；
- 图像非法 / 流程异常 → 抛 `DetectError`，**不能**用 `[]` 冒充“没检测到”；
- 同一交点重复检测由 B 去重。

## 六、参数调整（`detect/locator.py` 顶部）

| 常量 | 含义 | 调大 / 调小的影响 |
|---|---|---|
| `CONF_MIN` | 综合置信度阈值 | 漏检多 → 调小；误检多 → 调大 |
| `BRIGHT_RATIO_MIN` | 内圆成块亮像素占比下限 | 太低会把木纹/噪点当棋子；太高会漏掉偏暗棋子 |
| `BRIGHT_MIN_GAP` | 内圆与背景亮度差（参与打分） | 偏暗棋子漏检时可适当调低 |
| `R_IN_RATIO` / `R_BG_RATIO` | 内圆 / 背景环半径（相对格距） | 棋子偏大/偏小时调整，避免吃到相邻交点 |
| `CENTER_SHIFT_LIMIT` | 质心允许偏移（格数） | 中心抖得厉害就调小；对不齐就略调大 |

**常见现象**

- **漏检（有棋子没框出来）**：先看该交点的 `conf`，偏低就降 `CONF_MIN`；
  若是棋子被压暗、亮度差小，降 `BRIGHT_MIN_GAP`；成块占比低则降 `BRIGHT_RATIO_MIN`。
- **误检（空位框出棋子）**：提高 `CONF_MIN` 或 `BRIGHT_RATIO_MIN`；检查背景环是否吃到了相邻棋子。
- **边界棋子被裁掉一半**：确认 A 输出的网格留白是 `BOARD_MARGIN=56`；B 的补边是反射补边，不应留黑边。

## 七、当前基线能力与局限

**已验证（合成标准正视图）**

- 初始局面 32 枚：10 个随机种子全部 32/32 命中，无误检、无漏检；
- 空棋盘返回 0 枚；四角 / 上下边边界棋子框完整落在图内；
- 输出全部通过 `assert_pieces` 与 `check_coord_consistency` 自检。

**局限（真实照片联调前注意）**

- 本实现是**传统 CV 基线**，判据以“棋子比背景亮、成块”为主；
  遇到深色木质棋子、强反光、阴影、斜拍、异形/手写棋子时，可能漏检或误检，需要按第六节调参；
- 目前验证数据来自项目合成棋盘，**真实实拍照片尚未联调**（契约文档第八节也标注了这一点）；
- 检测不区分子红黑，也不识别棋种，那是 C 分类器的职责。
