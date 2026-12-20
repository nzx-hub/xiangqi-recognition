# 象棋识别系统 · 接口契约一页说明（v1.2）

> 本文件只写“代码里写不出来的约定”。结构以 `interfaces.py` 为准；两者冲突时以代码为准，并立刻修文档。

- 契约版本：**v1.2**
- 维护人：成员 C
- 变更规则：群内说明 → 三人确认 → 改 `interfaces.py` → 同步 `docs/INTERFACE_CHANGELOG.md` → 打 tag → 全员 pull
- 版本号：**兼容新增不改 `SCHEMA_VERSION`**；删字段、改字段名、改语义才升版本

## 一、三个接口

| 接口 | 签名 | 谁负责 | 失败时的行为 |
|---|---|---|---|
| 一（A→B） | `preprocess(image_path: str) -> np.ndarray` | 成员 A | 抛 `PreprocessError`，信息里写明「找到角点 2/4」这类定位信息 |
| 二（B→C） | `detect(board_img: np.ndarray) -> List[Piece]` | 成员 B | 没检测到棋子返回 `[]`；流程异常抛 `DetectError` |
| 三（对外） | `to_json(pieces, turn, classifier=None) -> dict` | 成员 C | `turn` 必填；空棋盘 `status="empty"`；局面非法 `status="invalid"` + 错误码 |

## 二、几何（v1.2 冻结，最容易错）

- 正视图固定 `(高, 宽, 通道) = (1000, 900, 3)`，`uint8`，BGR。
- **`BOARD_MARGIN = 56`**：网格区四周留半格，最外圈棋子才不会被裁掉。
- 交点像素坐标：

```text
x = 56 + col * (900 - 2*56) / 8      # col = 0..8
y = 56 + row * (1000 - 2*56) / 9     # row = 0..9
```

- 像素域是**半开区间**：`0 <= center_x < 900`，`0 <= center_y < 1000`。  
  `x=900`、`y=1000` 不是合法像素；不要再写闭区间。
- `row = 0` 是照片上方、黑方底线；`row = 9` 是照片下方、红方底线。
- **本期只支持“红方在画面下方”**。红方在上的照片，A 不做翻转；C 不保证 FEN 方向，属于已知限制。

## 三、六项必须写死的约定

| # | 约定 | 内容 | 违反后的症状 |
|---|---|---|---|
| 1 | shape 顺序 | `(1000, 900, 3)`，即 (高, 宽, 通道) | 图整体旋转 90°，不报错 |
| 2 | 坐标方向 | col 0→8 自左向右；row 0 在上（黑方底线），row 9 在下（红方底线） | FEN 全盘上下颠倒 |
| 3 | crop 来源 | BGR、uint8、64×64，**必须取自彩色原图** | 红黑车/马无法区分 |
| 4 | 异常约定 | 自定义异常类，不用裸 `ValueError`；任何地方不得返回 `None`；空棋盘返回 `[]` | 空棋盘与系统故障混为一谈 |
| 5 | 数值类型 | 像素坐标与逻辑坐标一律 `int`；置信度 `float` 0~1 | JSON 里 `3.0` 与 `3` 比对不一致 |
| 6 | 版本号 | `SCHEMA_VERSION` 单点定义；只加字段、不改语义；兼容新增不升版本 | 三人各自跑出的结果对不上 |

## 四、`Piece` 字段（接口二）

| 字段 | 类型 | 约束 |
|---|---|---|
| `center_x` | `int` | `0 <= x < 900` |
| `center_y` | `int` | `0 <= y < 1000` |
| `bbox` | `(x, y, w, h)`，四值 `int` | `w>0, h>0`，且 `x+w<=900`、`y+h<=1000` |
| `crop` | `np.ndarray` | BGR、`uint8`、`(64,64,3)`，取自彩色原图 |
| `col` | `int` | `0..8`，自左向右 |
| `row` | `int` | `0..9`，自上向下；`row=9` 为红方底线 |
| `conf` | `float`（可选） | `0..1`；B 阶段可缺省，C 分类后回填 |

## 五、`turn` 的语义（必填）

单张照片推不出「轮到谁走」。`turn` **必须由调用方显式传入**，取值 `"red"` / `"black"`；其余值一律断言失败。

- `to_json` **没有默认值**；不传就是调用方错误，直接抛异常。
- `python main.py` 的 `--turn` 也是必填；`--mock`、`--demo` 同样要传。
- `fen` 末尾的 `0 1` 是固定的半回合计数与回合数，不代表真实步数；`w`/`b` 由 `turn` 决定。

## 六、输出 JSON 形状

```json
{
  "version": 1,
  "status": "ok | empty | invalid | error",
  "board": [{"col": 0, "row": 9, "piece": "R", "side": "red", "conf": 0.99}],
  "turn": "red",
  "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
  "errors": [{"code": "KINGS_FACING", "detail": "第 4 列将帅照面"}],
  "warnings": ["low_conf@4,9: K 0.55"],
  "meta": {"num_pieces": 32, "rejected": 0, "stage": "done"}
}
```

- `status=invalid` 时仍然输出 `fen`，保留证据。
- `status=error` 时 `fen` 为空串，`turn` 回显调用方的值，`errors` 里放错误码。
- `errors[].code` 取值见 `assembly/rules.py`：`ROSTER_OVERFLOW` / `DUPLICATE_POS` / `PIECE_OUT_OF_RANGE` / `BISHOP_CROSS_RIVER` / `PAWN_ILLEGAL` / `KINGS_FACING` / `KING_MISSING`。

## 七、冻结与验收

1. 冻结动作：`interfaces.py` + `mocks.py` + `tests/test_contract.py` 一次提交，空跑通过后打 tag `v1.2-interface`。
2. 变更提案：任何需要改契约的人，先在群里说明「改什么、为什么、影响哪几个模块」。
3. 三人确认：A、B、C 均明确同意后，由维护人修改；CI 检查 changelog 是否同步。
4. 验收：

```bash
python -m pytest tests -q
python main.py --mock --turn red
python main.py photo.jpg --turn black
```

- `pytest` 必须全绿；
- `--mock` 的 FEN 必须等于标准初始局面；
- 真实链路至少跑通初始局面、黑方先手、边界棋子三张。

## 八、明确不管的事

- 不校验走法是否合法（那是引擎的事），只校验「这个局面是否可能存在」。
- 不从照片推断回合方、历史步数、是否将军。
- 不负责拍摄规范的执行，但负责把 A 的失败翻译成人话。
- 本期不支持红方在画面上方；需要支持时走 v1.3 变更流程。
