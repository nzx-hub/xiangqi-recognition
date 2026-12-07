# 成员 C 实现说明：分类与集成

> 对应《接口文档 v1.2》第 3–6 章。本文档回答两个问题：**分类模型是怎么做出来的**、**三段链路是怎么串起来并保证不出错的**。
> 所有数字都来自本仓库的实际运行结果，可用文末命令复现。

---

## 0. 一句话概括

C 把「一堆坐标 + 一堆 64×64 的小图」变成「一段引擎能读的 FEN」，中间做三件事：

```
collect crops ──> 批量分类(BGR→RGB) ──> 写进 9×10 矩阵 ──> 六条校验 ──> 拼 FEN ──> 出 JSON
                     classify/                 assembly/board.py   assembly/rules.py  assembly/fen.py
```

三件事分别对应三个文件，且只依赖 `interfaces.py` 里的常量与类型，不引用 A/B 的任何代码。

---

## 1. 目录与职责

| 路径 | 职责 | 关键点 |
|---|---|---|
| `classify/glyphs.py` | 把 14 个棋种渲染成掩膜 | 简繁两套写法都覆盖 |
| `classify/synthesize.py` | 合成棋子样本（本体 + 退化） | 退化参数与 4.4 节表一一对应 |
| `classify/context.py` | 把棋子贴到木色棋盘上再裁剪 | 对齐 B 的外扩裁剪，消除域偏移 |
| `classify/dataset.py` | 训练集（按需生成）/ 实拍集（目录） | 训练与推理共用 `to_tensor` |
| `classify/model.py` | SmallCNN（0.289 M 参数） | 也可切 `resnet18` |
| `classify/train.py` | 训练 + 评估 + 落盘 | 用「验证集 + 未见字体」联合选型 |
| `classify/infer.py` | 批量推理，返回 `[(idx, conf)]` | BGR→RGB 只在这里做一次 |
| `assembly/board.py` | 逻辑坐标 ↔ 像素、9×10 矩阵 | 含容差与吸附 |
| `assembly/rules.py` | 六类局面校验 | 只判「局面是否存在」 |
| `assembly/fen.py` | 组装、状态机、FEN | 五个分支，绝不返回 None |
| `tools/render_board.py` | 按 FEN 渲染合规正视图 | 开发工具，模拟 A+B |
| `tools/fake_detector.py` | 用 GT 裁剪出合规 `Piece` | 把 A/B 误差归零 |
| `tools/evaluate.py` | 端到端评测 | 单枚 / 棋盘级 / 状态分布 |

---

## 2. 分类是怎么实现的

### 2.1 先解决「没有数据」

一副棋只有 32 枚、14 类，实拍覆盖不全；而字形是类内变化的主要来源。所以第一版走**字体合成**：

1. `glyphs.py` 用系统字体（黑体/宋体/楷体/仿宋/隶书…）渲染每个字的掩膜，14 类共 20 个字形（含简繁）；
2. `synthesize.py` 先造「棋子本体」——暖色圆盘、径向明暗、外圈压暗，再按 alpha 合成字形；
3. 再叠加**真实拍摄会遇到的退化**：透视、旋转、亮度/对比度、色温偏移、模糊、噪声、JPEG、柔和高光。

一晚上能生成几千张，且每一类都均衡（这正是「按类别均衡采样」的落地方式）。

### 2.2 一次真实的域偏移（值得单独讲）

第一版训练样本是「棋子铺满整张 64×64」，而推理时 B 按 4.3 节规则**外扩 10%**，四周有一圈棋盘木纹。结果：

- 合成验证集 100%，一到真实棋盘裁剪上，边缘的棋子置信度掉到 0.4~0.5，黑方马/车被误判成红方；
- 单看指标完全看不出来，因为验证集和训练集是同一种裁剪方式。

修复动作不是调阈值，而是**让训练分布对齐推理分布**：新增 `classify/context.py`，一半样本先把棋子贴到木色棋盘上（并叠加明暗渐变），再按同样的方式裁剪。改完之后棋盘级全对率从 0/5 变成 5/5。

> 这条经验可以直接迁移到实拍数据上：**合成数据的价值不在于像，而在于它和推理端走同一条裁剪管线。**

### 2.3 类别体系：15 类而不是 14 类

| 索引 | 0–6 | 7–13 | 14 |
|---|---|---|---|
| 内容 | 红方 K A B N R C P | 黑方 k a b n r c p | `background`（拒识） |

第 15 类专门吸收 B 的误检：棋盘上的木纹、反光、格线交点被框成「圆」时，模型有机会说「这不是棋子」，而不是被迫归到最像的那一类、凭空多出一枚棋子。判为 background 的记录会被剔除，并写进 `meta.rejected`。

### 2.4 模型与训练

```python
SmallCNN: conv(3→32)×2 → pool → conv(32→64)×2 → pool → conv(64→128)×2 → pool
          → GAP → Dropout(0.15) → Linear(128→15)         # 0.289 M 参数
```

选小模型的理由：64×64、15 类的封闭集，字形差异是主信号；ResNet18 的 11 M 参数在几千张合成样本上更容易过拟合，而小模型在 CPU 上单枚 < 5 ms。

训练配置（`classify/train.py`）：

| 项 | 取值 | 说明 |
|---|---|---|
| 损失 | CrossEntropy(weight=类别反比, label_smoothing=0.05) | 抑制过度自信，利于置信度阈值 |
| 优化器 | AdamW，lr 1.5e-3，wd 5e-4 | 小数据比 SGD 稳 |
| 调度 | CosineAnnealing | — |
| batch | 128 | — |
| 早停 | 连续 4 轮不提升（≥6 轮后） | — |
| 数据 | 每类 260，background 取 60% | 共 3796 张/轮 |
| 增强 | 每轮换 seed 重新生成样本 | 等价于无限增强，比固定增强更抗记忆 |

**选型指标是这次实现的第二个关键决定**：验证集在第 5 轮就到 100%，此后一直是 100%，如果按验证集选模型，会选到一个泛化只有 92% 的轮次。所以选型用 `0.5×验证集 + 0.5×未见字体`，把「换个字体还认不认得出」纳入决策。

### 2.5 预处理：一条铁律，一处实现

```python
# classify/dataset.py —— 训练与推理共用这一个函数
def to_tensor(img_bgr):
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (rgb - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
```

接口文档警告过「少一次 BGR→RGB 会让准确率莫名暴跌」。本次实现时又遇到它的孪生问题：**训练只做了 /255，推理多做了一次归一化**，结果同一批样本从 96% 掉到 31%，且不报错。解决办法不是记住两处要一致，而是**只允许存在一个预处理函数**，训练与推理都调它。

### 2.6 实测结果

| 指标 | 数值 | 口径 |
|---|---|---|
| 验证集准确率 | **100.00%** | 949 张，同字体、不同 seed |
| 未见字体准确率 | **98.81%** | 759 张，留出 `SIMLI.TTF` |
| 最差类召回 | 100% | 14 类全部 ≥ 98% |
| 单枚准确率（端到端） | **100.00%** | 20 盘 × 32 枚，jitter 1.5 px |
| 棋盘级全对率 | **100%（20/20）** | FEN 逐字符相同 |
| 每盘告警数 | 1.2 | 主要是画面边缘棋子的 low_conf |
| 分类 + 组装耗时 | 均值 83 ms / P95 128 ms | 单盘 32 枚，GPU |

漏检 10% 时（`--drop 0.10`）：单枚 91.9%，棋盘级 0%，**5/20 盘被校验判为 invalid**，其余 15 盘为 ok 但少子——这正是设计意图：校验能拦住「不可能的局面」，但不会替你判「少了一枚兵」是否可接受。

---

## 3. 集成是怎么实现的

### 3.1 数据流与签名

```python
recognize(image_path, turn) -> dict        # turn 必填
    img    = preprocess(image_path)     # A，失败抛 PreprocessError
    pieces = detect(img)                # B，无棋子返回 []
    return to_json(pieces, turn=turn)   # C：分类 + 校验 + 组装
```

`to_json` 是 C 的入口，签名与接口文档一致；`classifier` 参数可注入，测试时用替身，生产时用真模型。

### 3.2 五个分支（这是集成最重要的部分）

| 分支 | 触发 | status | fen | 上层动作 |
|---|---|---|---|---|
| 空输入 | `pieces == []` | `empty` | 全空棋盘 10 段 | 提示重拍 |
| 全部拒识 | 判为 background | `empty`（`meta.rejected>0`） | 全空棋盘 | 提示重拍 |
| 局面非法 | 数量/位置/照面违规 | `invalid` | **照常输出**，保留证据 | 展示错误码 |
| 正常 | 上面都不命中 | `ok` | 正常 FEN | 直接使用 |
| 链路异常 | A/B 抛异常 | `error` + 错误码 | 空串 | 按 `hint` 引导 |

「invalid 仍然输出 fen」是刻意的：隐藏错误只会让排查变难。JSON 里同时给出 `errors[].code` 与 `warnings[]`，前者阻断、后者只提示。

### 3.3 坐标与 FEN

```python
x = MARGIN + col * (W - 2*MARGIN) / 8        # MARGIN = 56（半格）
y = MARGIN + row * (H - 2*MARGIN) / 9
```

`MARGIN` 是 v1.2 契约冻结的 56 像素（半格）：网格区四周留边，最外圈棋子才完整可见。不要改成 0——那会把上下边 18 枚棋子各裁掉一半。

FEN 生成就是「逐行扫描 + 连续空位压缩」：

```python
for r in range(10):
    seg, empty = [], 0
    for c in range(9):
        if board[r][c] is None: empty += 1
        else: seg.append(str(empty) or "");  ...
    rows.append("".join(seg) or "9")
"/".join(rows) + f" {'w' if turn == 'red' else 'b'} - - 0 1"
```

全空行必须输出 `9` 而不是空串，否则段数不足，下游解析全错。

### 3.4 校验：只拦「不可能的局面」

六类规则按成本从低到高排列：数量上限 → 落点唯一 → 九宫/过河 → 兵卒方向 → 将帅照面 → 将帅缺失。命中即返回错误码，不抛异常、不静默修正。

边界要守住：校验的是**局面本身是否可能存在**（两个帅、将帅照面、士出九宫），不是**走法是否合法**。后者是引擎的事，混进来会让工作量失控。

### 3.5 异常体系

```
模块内失败 → 抛异常（PreprocessError / DetectError / ClassifyError）
main        → 统一捕获 → 结构化错误 JSON（error_code + detail + hint）
```

三层各有分工：异常用于模块之间「我失败了」，错误码用于对外「失败的是哪一种、你该怎么办」。中间层不允许 `try/except` 之后返回空——那是让错误沉默的头号原因。

### 3.6 怎么证明它是对的

不依赖 A/B 的验证方式（`tools/`）：

```
render_board(fen)     → 一张 900×1000、坐标与 assembly.board 完全一致的正视图 + ground truth
detect_from_gt(img)   → 按 4.3 节规则裁剪出 64×64 的 Piece（含抖动/漏检模拟）
to_json(pieces, turn)  → 真分类器 + 真校验 + 真 FEN
```

这样一来，**如果 FEN 错了，错只可能在 C**。这也是 `tests/test_integration.py` 的全部内容：初始局面必须逐字符还原成标准 FEN。

---

## 4. 怎么跑

```bash
# 1) 训练（约 7 分钟，GPU）
python -m classify.train --epochs 12 --per-class 260

# 2) 单枚抽查：红黑车/马必须分开
python -m classify.infer

# 3) 全链路演示（不依赖 A/B），--save 可把合成棋盘存盘
python main.py --demo --turn red --save demo_board.png

# 4) 验收评测：单枚 / 棋盘级 / 状态分布
python -m tools.evaluate --boards 20 --jitter 1.5

# 5) 全部测试
python -m pytest tests -q
```

产物：`assets/models/best.pth`（权重 + 类别表 + 归一化参数）、`metrics.json`、`report.md`、`eval_report.md`。

---

## 5. 换成实拍数据怎么做

1. 把实拍 crop 按类名放好：`data/real/red_rook/*.png`（类名见 `interfaces.CLASS_NAMES`）；
2. 用 `FolderDataset` 加载，**按棋盘分组**划分训练/验证（同一盘棋的 32 枚不能跨集合）；
3. 冻结合成预训练权重，只用实拍微调 5–10 轮，学习率降到 3e-5；
4. 每轮记录 `low_conf` 与判错样本到 `hard_cases/`，补齐后回流再训一轮。

微调脚本只需把 `train.py` 的数据集换成 `FolderDataset`，其余（损失、选型、落盘）不变。

---

## 6. 已知限制（诚实清单）

| # | 限制 | 影响 | 缓解 |
|---|---|---|---|
| 1 | 训练数据以合成为主，实拍分布尚未覆盖 | 真实材质的反光、磨损可能掉点 | 按第 5 节微调；先把正拍跑稳 |
| 2 | 画面边缘棋子置信度偏低（0.5 左右） | 产生 `low_conf` 告警 | FEN 仍正确；告警不阻断（设计如此） |
| 3 | 红黑兜底只做 HSV 提示，不覆盖模型 | 暖光下可能漏报 | 阈值写在 `rules` 侧，第 6 天统调 |
| 4 | 重叠棋子只做 IoU 保留，未做分割 | 贴子时可能少子 | 4.9 节约定；测试集补 10 组重叠样本 |
| 5 | 未处理镜头畸变与极端斜拍 | 大角度下坐标映射失效 | 属于 A 的 MVP 之外，列入第二周 |
| 6 | `MARGIN` 取值待 E1 确认 | 若 A 选贴边方案需改常量 | 已参数化，改 1 个常量即可 |

---

## 7. 与接口文档的对应关系

| 文档条款 | 代码位置 | 验证方式 |
|---|---|---|
| 3.2 `Piece` 字段与类型 | `interfaces.py` + `assert_pieces` | `test_contract.py` |
| 3.3 四个 status | `assembly/fen.py` | `test_integration.py` |
| 3.4 错误码 | `assembly/rules.py` + `main.py` | `test_contract.py::test_kings_facing_is_invalid` |
| 4.3 crop 生成规则 | `tools/fake_detector.crop_piece` | 集成测试 |
| 4.8 坐标与容差 | `assembly/board.py` | `check_coord_consistency` |
| 4.9 重叠与低置信 | `assembly/fen.py` + 说明 | 阈值待测试集校准 |
| 4.10 拒识与置信度 | `classify/infer.py` + `assembly/fen.py` | `test_background_is_rejected_not_written` |
| 6 十项验收 | `tests/` 全部 | `pytest -q` |
| 7.1 性能预算 | `tools/evaluate.py` | 实测 83 ms/盘 |