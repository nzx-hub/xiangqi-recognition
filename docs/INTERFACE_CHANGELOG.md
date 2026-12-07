# 接口变更记录（INTERFACE_CHANGELOG）

> 规则：改 `interfaces.py` 必须在同一次 PR 里更新本文件，否则 CI 失败。
> `SCHEMA_VERSION` 只在**破坏性变更**时递增；兼容新增不升，只加字段、不改语义。

| 契约版本 | 改了什么 | 为什么 | 影响模块 | 三人确认 |
|---|---|---|---|---|
| v1.0 | 冻结初版：`preprocess` / `detect` / `to_json`、`Piece`、`PreprocessError`、`SCHEMA_VERSION=1` | 让 A/B/C 能并行开发 | A/B/C | A、B、C |
| v1.1 | ① 新增 `DetectError`、`ClassifyError`；② `Piece` 增加可选 `conf`；③ `bbox` 定为 `Tuple[int,int,int,int]`；④ 输出增加 `status` / `errors` / `warnings` / `meta`；⑤ 明确 `turn` 必填语义；⑥ `CLASSES` 增加第 15 类 `background`（仅内部拒识） | 补齐空列表歧义、误检出口、错误分层 | 主要是 C；B 可选填 `conf` | A、B、C |
| v1.2 | ① 冻结 `BOARD_MARGIN=56`：网格区四周留半格，避免边界棋子被裁；② `to_json`/`recognize`/CLI 的 `turn` 去掉默认值，改为必填；③ `center_x/center_y` 恢复半开区间 `0<=x<900`、`0<=y<1000`；④ `assert_pieces` 增加 center/bbox/conf 校验；⑤ 明确本期只支持红方在画面下方；⑥ 文档、测试、README 同步到 v1.2 | 修掉 v1.1 与文档 v1.2 在几何、turn、边界上的分叉 | A：按 margin=56 输出；B：bbox/crop 在图内；C：契约与测试 | C 已提交，A/B 待确认 |

## 变更提案模板

```
【提案】契约 v1.x → v1.y
1. 改什么：（字段/签名/常量）
2. 为什么：（哪个真实问题逼出来的，最好附一条失败样本）
3. 影响谁：（A/B/C 各自要改哪一行）
4. 向后兼容性：（旧 JSON 还能不能解析）
5. 结论：待确认 / 已确认（A✅ B✅ C✅）
```

## 变更后的固定动作

```bash
# 1) 改代码与文档
$EDITOR interfaces.py docs/INTERFACE_CHANGELOG.md docs/INTERFACE.md
# 2) 本地必须全绿
python -m pytest tests -q
python main.py --mock --turn red | grep '"fen"'
# 3) 一个 PR 里提交，走 CODEOWNERS 评审
git switch -c chore/contract-v1.2
git commit -am "feat(interface): v1.2 —— 新增 xxx，影响 C"
git push -u origin chore/contract-v1.2
# 4) 合并后由维护人打 tag 并公告
git switch main && git pull
git tag -a v1.2-interface -m "contract v1.2: 新增 xxx"
git push origin v1.2-interface
```