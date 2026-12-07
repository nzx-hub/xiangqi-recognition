## 这个 PR 做了什么

<!-- 一句话说明。涉及契约的，写明版本号变化。 -->

## 类型

- [ ] 新增功能（feature）
- [ ] 修复 Bug（fix）
- [ ] 契约变更（interface）← 必须附带 changelog 与三人确认
- [ ] 文档 / 工程（docs, chore）

## 自查清单

- [ ] `python -m pytest tests -q` 全绿
- [ ] `python main.py --mock` 输出的 FEN 等于标准初始局面
- [ ] 没有提交 `.venv`、`__pycache__`、`*.pth` / `*.onnx`
- [ ] 没有在中间层吞掉异常或返回 `None`
- [ ] 如果动了坐标相关代码，确认 row=0 在上、col=0 在左
- [ ] 如果动了颜色相关代码，确认 `cvtColor(BGR2RGB)` 只出现一次

## 契约变更（仅 interface 类型填写）

- 版本：v1.__ → v1.__
- 影响模块：
- 三人确认：A☐ B☐ C☐
- changelog 已更新：☐

## 影响的范围 / 已知风险

<!-- 例如：只影响繁体棋子的识别；斜拍场景未验证。 -->