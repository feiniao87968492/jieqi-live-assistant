# Jieqi Live Assistant（揭棋实战辅助助手）

一款完全在本地运行的 Windows 桌面**揭棋（暗象棋）实时识盘、局面跟踪与引擎辅助应用**，内置 [AB-JChess](engine/abjchess/)（NNUE）引擎与独立规则裁判（`skyrule_Jieqi`）。无需上传截图到云端，克隆后即可开箱使用。

> **手操（人工提示）模式已完成真实对局实战验收。**

---

## 核心功能

### 1. 一键接入与任意局面同步
- **一键开始辅助**：选择目标对局窗口并点击「开始辅助」，助手会自动定位棋盘、同步局面并持续跟踪双方着法。
- **任意阶段随时接入**：支持完整初局、红方首步已走开局，以及**中局、残局或断档后的直接分段接入**。
- **双帧一致校验与不伪造历史**：通过两次独立截图一致确认局面，防止动画过渡误同步；中途接入会自动标记为不完整历史分段，以「标准库存 − 可见明子」构建近似暗子候选池，绝不伪造开局或暗子身份。
- **窗口自适应**：目标窗口移动或缩放后自动重新定位棋盘；遮挡或动画期间自动等待，画面恢复清晰后继续跟踪。

### 2. 全本地视觉识别与抗干扰处理
- **零云端隐私保护**：所有识盘与推理服务均仅监听本机回环地址（`127.0.0.1`），对局截图不会离开本机。
- **双策略棋盘定位**：常规盘面通过圆形棋子拟合定位，残局少子场景自动回退至九列十行格线定位；连续帧优先复用已验证网格，避免棋子减少时整列错移。
- **复杂棋盘元素兼容**：准确区分明子、纯色/木纹暗子与空格，稳定处理棋盘边缘与河沿 T 形格线、高亮起点、白色落子圈与绿色可落点提示。
- **本地分层识字与异步复核**：默认由本地 **PaddleOCR（CPU）** 高速识别常见棋子字形（内置繁简字、异体字与拆偏旁归一化，如 `车/車/俥/伡`、`马/馬/傌`），疑难字形交由后台 **Qwen3-VL-2B（CUDA GPU）** 异步兜底，不阻塞主识别循环；支持像素级帧间格子缓存复用，遇遮挡或复核停滞可随时点击**刷新识别**强制重读。
- **在棋盘上直接点选未识别的棋子**。左侧棋盘用橙色圆环和 `?` 标出未识别的格子，顶部横幅和右侧提示会显示剩余数量。点击 `?`，就能从下拉菜单中选择红方棋子、黑方棋子或空格。识别到颜色时，菜单优先列出对应阵营的棋子。
- **手动选择即时生效**。选中后，该格的 `?` 立即消失。助手仅在格子图像的像素完全一致时复用选择。棋子移走或画面变化后，助手会重新识别该格。点击 **刷新识别** 或开始新一局会清空手动选择缓存。

### 3. 实时引擎推荐与棋盘箭头指引
- **内置强力揭棋引擎**：开箱内置 `AB-JChess`（NNUE）与 `skyrule_Jieqi` 规则裁判，按默认 3 秒思考预算实时给出推荐着法。
- **双边假设建议与彩色箭头**：我方阵营尚未确定时，同时给出「假设红方走 / 假设黑方走」的双边建议，并在左侧预览棋盘绘制红/深色防重叠箭头；点击**我方红方 / 我方黑方**后仅计算并展示我方建议，必要时也可手动指定**当前红方走 / 当前黑方走**。
- **严格遵守揭棋信息边界**：只基于合法可见的公开棋盘、暗子占位（`X/x`）、公开揭子与已记录暗吃信息进行推荐，绝不通过规则合法性反推未识别的揭子身份。

### 4. 对手回合后台预计算（Pondering）
- **趁对手思考提前算好应手**：功能默认开启，可在右侧辅助面板取消勾选。确认我方实际落子后，助手在对手思考期间利用独立后台引擎排序并预计算最多 6 个常见对手着法的应手。
- **确定分支优先覆盖**：优先计算明子的确定后继着法，再轮转覆盖暗子招法的高频揭子身份。
- **命中即秒级复用**：对手实际落子命中完整局面哈希且已完成预算时直接返回预计算结果，显著降低等待时间。暂停、关闭预计算或结束对局时自动清空缓存。

### 5. 手操提示与可选受控自动点击
- **手操提示模式（默认，已通过实战验收）**：玩家在平台按左侧棋盘箭头落子，助手从后续画面自动识别并记录双方实际着法。
- **分段受控自动点击**：确认我方阵营与当前轮次后，可按当前分段显式启用「自动点击」。每次点击前强制二次校验前台窗口归属、Per-Monitor DPI 物理坐标、落点无遮挡与最新盘面，仅依次点击源格与目标格各一次，绝不盲目重发。
- **随时急停**：点击顶部暂停按钮，或在助手窗口有焦点时按 `F8` / `Esc` 暂停。点击 **继续辅助** 恢复监测。

### 6. 本地会话记录与统计导出
- **可审计实战日志**。会话保存在本地 `data/live_sessions/`（受 Git 忽略）。每局固定引擎与 NNUE 权重的 SHA-256 指纹，按哈希链追加写入 `events.jsonl`。会话中的手动点选会记录为 `manual_square_selected` 事件。
- **对局明细与汇总**。每局的 `moves.csv` 按分段记录着法。在项目根目录运行 `python -m live_evaluation --summarize`，即可导出 `data/live_sessions/summary.csv`。完整对局与中途接入的会话分开统计，未知赛果不计作和棋。

---

## 快速开始（Windows）

### 环境要求
- **系统**：Windows 10 / 11
- **Python**：3.10+（需自带 `tkinter`）
- **Git LFS**：用于拉取内置 NNUE 权重（`models/abjchess-20261010.nnue`）
- **显卡建议**：启用本地 Qwen3-VL-2B 视觉兜底需支持 CUDA 的 NVIDIA 显卡（BF16 加载约占 **4.6 GB** 显存）；PaddleOCR 运行于 CPU

### 安装与启动

```powershell
# 1. 克隆仓库并安装依赖
git lfs install
git clone https://github.com/feiniao87968492/jieqi-live-assistant.git
cd jieqi-live-assistant
python -m pip install -r requirements.txt

# 2. 一键部署本地 OCR 与视觉模型服务（运行环境保存在仓库外目录）
powershell -ExecutionPolicy Bypass -File scripts/setup_local_vision.ps1 -RuntimeRoot E:\chessmodel-runtime

# 3. 启动桌面助手（或直接双击根目录 start_live_evaluation.cmd）
python -m live_evaluation
```

### 日常使用步骤
1. 在目标窗口列表中选择对局窗口，点击 **开始辅助**。
2. 如果左侧棋盘出现橙色 `?`，对照平台画面逐格点击，选出实际可见的棋子或空格。未揭开的棋子选对应颜色的暗子。看不清时先移开遮挡，选错时点击 **刷新识别** 重新读取。
3. 90 格全部识别后，助手会自动核对两次独立截图，局面一致后更新引擎建议。点击 **我方红方 / 我方黑方** 锁定单边推荐，必要时指定 **当前红方走 / 当前黑方走**。
4. 默认使用人工提示模式，在对局平台按棋盘箭头落子。确认阵营与轮次后，也可按分段启用 **自动点击**。
5. 终局后核对平台赛果，点击 **记录赛果并结束**。如需统计多局，在项目根目录运行 `python -m live_evaluation --summarize`。

---

## 适用范围与当前边界

- 仅支持 `skyrule_Jieqi` 揭棋规则，不直接用于普通象棋。
- **手操（人工提示）模式**已完成真实对局验收；**自动点击整局闭环**、**更多第三方平台的独立窗口适配**及**短暂暗吃私有反馈自动捕获**仍在持续演进中。

---

## 开发与提交约束

- 本项目统一以独立仓库 [`feiniao87968492/jieqi-live-assistant`](https://github.com/feiniao87968492/jieqi-live-assistant.git) 进行维护与发布。
- **每次修改完成后，都必须及时完成本地 Git 提交并推送至远程仓库（`git push`）**，不得将已完成修改仅停留在本地未提交或未推送状态。
- 提交前请核对变更范围，严禁将本地运行缓存、密钥、日志、`configs/runtime.local.json` 或 `data/live_sessions/` 等忽略文件纳入版本控制。
- 面向 AI 协作工具的强制工作流约束见 [AGENTS.md](AGENTS.md)。

---

## 许可证与详细文档

本应用基于并内置 GPLv3 许可的 [AB-JChess](engine/abjchess/) 引擎与规则裁判，整仓采用 **GNU General Public License v3.0**（见 [LICENSE](LICENSE)）。

如需查看详细操作说明、命令行诊断/测试、系统设计与验证记录，请参阅：

- 使用细节、命令行诊断与本地视觉服务说明：[live_evaluation/README.md](live_evaluation/README.md)
- 自定义 UCI 候选引擎配置：[configs/README.md](configs/README.md)
- 系统总体设计与模块契约：[docs/design.md](docs/design.md)
- 一键辅助与跨布局识别设计：[docs/one-click-cross-platform-design.md](docs/one-click-cross-platform-design.md)
- 任意中残局接入与分段统计：[docs/snapshot-analysis.md](docs/snapshot-analysis.md)
- 对手回合预计算设计与对照验证：[docs/opponent-precomputation.md](docs/opponent-precomputation.md)
- 识别提速、清晰复核与残局定位记录：[docs/latency-optimization.md](docs/latency-optimization.md) / [docs/clear-board-and-refresh.md](docs/clear-board-and-refresh.md) / [docs/endgame-grid-investigation.md](docs/endgame-grid-investigation.md)
- 实屏标定与自动化验证记录：[docs/validation.md](docs/validation.md)
