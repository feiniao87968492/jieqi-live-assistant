# Jieqi Live Assistant（揭棋实战辅助助手）

一款完全独立运行的 Windows 桌面**揭棋（暗象棋）实时屏幕识别、局面跟踪与引擎辅助应用**，内置 [AB-JChess](engine/abjchess/)（NNUE）引擎与规则裁判，当前规则配置为 `skyrule_Jieqi`。

> **状态说明**：**手操（人工提示）模式已完成真实对局实战验收**；本地全量自动化回归 346+ 用例通过。应用已从原研究仓库完全独立解耦，克隆即可开箱运行，零云端截图上传。

---

## 核心特性

- **开箱即用的独立桌面应用**
  - 内置 `runtime/AB-JChess-v11-bmi2.exe`、`runtime/rules_oracle.exe` 与 NNUE 权重，无需依赖外部研究仓库或手工编译裁判程序。
  - 双击 `start_live_evaluation.cmd`，选择对局窗口并点击「开始辅助」，即可自动定位棋盘、同步局面并持续跟踪双方着法。
- **任意初/中/残局接入与分段管理**
  - 支持完整初局、红方首步已走开局，以及中局、残局或断档后的直接分段接入。
  - 中途接入自动标注 `history_incomplete=true`，以「标准库存 − 可见明子」构造近似暗子候选池，绝不伪造历史身份。
- **全本地混合视觉管线（仅监听 `127.0.0.1`）**
  - **双策略棋盘定位**：圆形拟合 + 稀疏残局九列十行格线回退（支持残局少子场景、窗口移动/缩放及连续帧网格锁定）。
  - **复杂棋盘元素鲁棒处理**：区分明子、纯色/木纹暗子与空格，覆盖外边缘/河沿 T 形格线、双线高亮、白色落子圈与绿色可落点提示。
  - **分层文字识别**：默认本地 **PaddleOCR（PP-OCRv5 mobile，CPU）** 负责高速常规字形识别（内置繁简字、兼容字与拆偏旁归一化，如 `车/車/俥/伡`、`马/馬/傌`），疑难字形交由独立后台 **Qwen3-VL-2B-Instruct（CUDA BF16）** 异步兜底，不阻塞主截图循环；支持像素级帧间格子缓存复用。
- **严格的揭棋信息边界（`ObservedPosition`）**
  - 严格隔离公开棋盘、暗子占位（`X/x`）、公开揭子后缀与私有暗吃反馈；绝不通过规则合法性反推未识别的揭子身份。
- **双边假设建议与对手回合预计算（Pondering）**
  - 我方阵营未知时，先输出红/黑双边假设建议并在左侧预览棋盘绘制彩色防重叠箭头；确认我方后仅计算并显示我方建议。
  - 对手回合开启独立后台引擎（支持 `stop` 复用与 800 ms MultiPV 排序），按「确定明子后继优先 → 常见暗子揭子身份轮转」顺序，以完整预算（默认 3 秒）预计算最多 6 个对手招法的应手；实际落子命中完整局面哈希即秒级复用。
- **默认手操提示 + 可选受控自动点击**
  - **手操（人工提示）模式已通过实战验收**：按棋盘箭头在平台走棋，助手从后续画面自动确认并记录实际着法。
  - 确认我方与轮次后，可按分段显式开启**自动点击**（执行前强制核对窗口前台归属、物理像素几何、落点无遮挡与最新盘面，仅点源格/目标格各一次；随时按 `F8` / `Esc` 急停）。
- **防篡改实战记录与统计导出**
  - 每局冻结引擎与 NNUE 文件真实 SHA-256 指纹；会话以追加式哈希链 `events.jsonl` 持久化至本地 `data/live_sessions/`（Git 忽略），支持导出分段 `moves.csv` 与 `summary.csv`。

---

## 系统架构

```mermaid
flowchart LR
    W["目标对局窗口 (Win32 / DPI Aware)"] --> CAP["窗口捕获与几何校验 (windows.py / geometry.py)"]
    CAP --> LOC["棋盘定位与格点追踪 (vision.py / recognition.py)"]
    LOC --> OCR["PaddleOCR 本地服务 (127.0.0.1:8766 CPU)"]
    LOC -. 疑难字形异步复核 .-> VLM["Qwen3-VL-2B 本地服务 (127.0.0.1:8765 GPU)"]
    OCR --> SYNC["状态同步与规则校验 (assistant_flow.py / snapshot_flow.py)"]
    VLM -. 像素一致合并 .-> SYNC
    SYNC --> OBS["授权观察状态 (observed_state.py + rules_oracle)"]
    OBS --> ENG["前台引擎推荐 (engine_adapter.py / AB-JChess + NNUE)"]
    OBS -. 对手回合后台预计算 .-> PONDER["后台预计算器 (ponder.py / ponder_flow.py)"]
    PONDER -. 完整哈希命中复用 .-> ENG
    ENG --> UI["Tkinter 面板 / 棋盘箭头 / 可选两步点击 (app.py / controller.py)"]
    SYNC --> REC["哈希链日志与分层统计 (recording.py / reporting.py)"]
    ENG --> REC
```

---

## 目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| `live_evaluation/` | 独立桌面应用主包：UI（`app.py`）、混合识别（`recognition.py`/`vision.py`）、状态同步（`assistant_flow.py`/`snapshot_flow.py`/`observed_state.py`/`jieqi_layout.py`）、引擎与预计算（`engine_adapter.py`/`ponder.py`）、Win32 控制（`windows.py`/`controller.py`）、日志与汇总（`recording.py`/`reporting.py`） |
| `runtime/` | 开箱即用的 Windows 二进制：`AB-JChess-v11-bmi2.exe` 与 `rules_oracle.exe` |
| `models/` | 默认 NNUE 权重（Git LFS：`models/abjchess-20261010.nnue`） |
| `engine/` | GPLv3 对应的 AB-JChess C++ 源码（`engine/abjchess/src`）及规则裁判源码与构建脚本（`engine/rules_oracle.cpp`、`engine/build_oracle.py`） |
| `configs/` | 候选模型注册表（`candidates.json`）与本地视觉服务配置（`vision.json`）；机器专属路径保存在受 Git 忽略的 `configs/runtime.local.json` |
| `scripts/` | 本地视觉服务一键部署/启动脚本（`setup_local_vision.ps1/.py`、`start_local_vision.ps1`、`serve_ocr.py`、`serve_vlm.py`）及离线回放脚本 |
| `docs/` | 架构设计、跨布局识别、中残局接入、耗时优化、预计算设计与验证记录 |
| `tests/` | 独立实战助手自动化回归套件（`test_live_*.py`） |
| `start_live_evaluation.cmd` / `.ps1` | Windows 一键启动脚本 |

---

## 快速开始（Windows）

### 环境要求

- **操作系统**：Windows 10 / 11（依赖 `pywin32` 与 Per-Monitor DPI Aware v2）
- **Python**：3.10+（需包含 `tkinter`）
- **Git LFS**：用于拉取 `models/abjchess-20261010.nnue`
- **硬件建议**：启用本地 Qwen3-VL-2B 视觉兜底需要支持 CUDA 的 NVIDIA 显卡（BF16 加载约占 **4.6 GB** 显存）；PaddleOCR 运行于 CPU。

### 1. 克隆仓库并安装依赖

```powershell
git lfs install
git clone https://github.com/feiniao87968492/jieqi-live-assistant.git
cd jieqi-live-assistant
python -m pip install -r requirements.txt
```

### 2. 一键部署本地 OCR 与视觉模型服务

安装脚本会自动在仓库外目录（默认 `E:\chessmodel-runtime` 或 `%LOCALAPPDATA%\chessmodel-runtime`）创建隔离的 PaddleOCR 虚拟环境、复用或安装 CUDA PyTorch、下载 `Qwen/Qwen3-VL-2B-Instruct` 权重，并生成受 Git 忽略的 `configs/runtime.local.json`：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_local_vision.ps1 -RuntimeRoot E:\chessmodel-runtime
```

服务端口可在 `configs/vision.json` 中调整（仅允许本机回环地址）：

| 服务 | 默认地址 | 运行设备 | 模型 |
| --- | --- | --- | --- |
| PaddleOCR | `http://127.0.0.1:8766` | CPU | `PP-OCRv5_mobile_det` + `PP-OCRv5_mobile_rec` |
| Qwen3-VL | `http://127.0.0.1:8765` | CUDA GPU（BF16） | `Qwen3-VL-2B-Instruct` |

助手启动时会在后台自动拉起已配置的服务；也可手动启动与健康检查：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_local_vision.ps1
Invoke-RestMethod http://127.0.0.1:8766/health
Invoke-RestMethod http://127.0.0.1:8765/health
```

### 3. 启动桌面助手

双击根目录 `start_live_evaluation.cmd`，或命令行运行：

```powershell
python -m live_evaluation
```

**日常使用流程**：
1. 在目标列表中选择对局窗口，点击 **开始辅助**。
2. 自动定位棋盘并同步局面；我方阵营未知时先显示双边建议箭头，点击 **我方红方 / 我方黑方** 锁定单边，必要时可指定 **当前红方走 / 当前黑方走**。
3. 默认手操（人工提示）模式按箭头走棋，助手自动确认双方实际着法；确认我方与轮次后可按需开启 **启用自动点击（本分段）**。
4. 遇到遮挡或卡在复核时可点击 **刷新识别**；随时按 `F8` / `Esc` 或暂停按钮急停。
5. 高级页支持手工补录公开揭子/着法、历史修复、旧会话恢复、离线标定与数据导出（棋子代号：`R` 车、`N` 马、`B` 相/象、`A` 仕/士、`C` 炮、`P` 兵/卒）。

---

## 命令行诊断与测试

### 离线诊断

```powershell
# 检查本机依赖、候选模型指纹、规则裁判与 OCR/VLM 服务状态（不操作平台）
python -X utf8 -m live_evaluation --diagnose

# 运行一次真实引擎初局推荐冒烟
python -X utf8 -m live_evaluation --engine-smoke

# 离线识别单张棋盘截图并输出 90 格 JSON 结果
python -X utf8 -m live_evaluation --recognize-image path/to/screenshot.png

# 汇总本地会话并导出 data/live_sessions/summary.csv
python -X utf8 -m live_evaluation --summarize
```

### 自动化测试回归

```powershell
# 启用真实引擎与本地 OCR/VLM 冒烟测试（可选）
$env:LIVE_ENGINE_SMOKE = '1'
$env:LIVE_VISION_SMOKE = '1'

# 将 Tk 画布测试置首运行完整独立回归
$rest = @(Get-ChildItem tests -Filter 'test_live_*.py' | Where-Object { $_.Name -ne 'test_live_arrows.py' } | ForEach-Object { $_.FullName })
python -X utf8 -m pytest tests/test_live_arrows.py @rest -q -rs
```

---

## 验证状态与已知边界

- **手操模式实战验收**：**已通过**（真实对局中完成选窗、棋盘定位、局面同步、双方着法跟踪、引擎推荐与箭头提示、复核刷新与对手回合预计算闭环）。
- **自动化回归**：独立打包后的 `test_live_*.py` 全套回归均通过（覆盖开局/中残局接入、16 子稀疏残局定位、繁简字形 OCR + VLM 兜底、高亮/白圈/绿点空格、双边箭头与预计算生命周期）。
- **当前边界与待拓展项**：
  - 仅支持 `skyrule_Jieqi` 揭棋规则，不直接用于普通象棋。
  - **自动点击模式的整局闭环**、**更多第三方平台的独立未见窗口适配**及**短暂暗吃私有反馈自动捕获**仍作为后续迭代目标。

---

## 下一步改进方向

1. **视觉管线轻量化与低显存/无卡支持**
   - 训练轻量 ONNX/CNN 17 类棋子分类器替代常规帧 PaddleOCR 调用，将单帧识别降至毫秒级，并支持纯 CPU 或外部 OpenAI 兼容视觉 API 回退，降低 4.6 GB GPU 显存门槛。
2. **暗吃私有反馈捕获与跨平台通用阵营检测**
   - 补齐对短暂暗吃身份弹窗的自动捕获，升级布局无关的红黑阵营识别，覆盖更多棋类平台与主题。
3. **自动点击整局闭环与动态时间管理**
   - 在手操实战验收通过的基础上，补完受监督的自动点击整局验收；结合平台剩余步时/局时动态调整思考预算与预计算分支优先级，并支持搜索过程中的迭代加深渐进箭头展示。
4. **应用工程重构与打包分发**
   - 拆分 `live_evaluation/app.py`（1,500+ 行）与 `recognition.py`（700+ 行）以提升可维护性，修复 Windows 下 `test_live_arrows.py` 的 Tk 初始化顺序依赖，补充 GitHub Actions CI 与独立安装包分发流程。

---

## 许可证

本应用内置并基于 GPLv3 许可的 [AB-JChess](engine/abjchess/) 引擎与规则裁判，整仓采用 **GNU General Public License v3.0**（见 [LICENSE](LICENSE)）。

## 详细文档索引

- 日常使用与本地视觉部署说明：[live_evaluation/README.md](live_evaluation/README.md)
- 自定义 UCI 候选配置说明：[configs/README.md](configs/README.md)
- 系统总体设计与模块契约：[docs/design.md](docs/design.md)
- 一键辅助与跨布局识别设计：[docs/one-click-cross-platform-design.md](docs/one-click-cross-platform-design.md)
- 任意中残局接入与分段统计：[docs/snapshot-analysis.md](docs/snapshot-analysis.md)
- 识别与复核流程提速：[docs/latency-optimization.md](docs/latency-optimization.md)
- 对手回合预计算设计与对照验证：[docs/opponent-precomputation.md](docs/opponent-precomputation.md)
- 残局少子定位调查：[docs/endgame-grid-investigation.md](docs/endgame-grid-investigation.md)
- 清晰棋盘复核与刷新机制：[docs/clear-board-and-refresh.md](docs/clear-board-and-refresh.md)
- 实屏标定与验证记录：[docs/validation.md](docs/validation.md)
