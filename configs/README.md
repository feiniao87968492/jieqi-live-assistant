# 自定义 UCI 候选

默认 `candidates.json` 直接配置内置的 `runtime/AB-JChess-v11-bmi2.exe`、`models/abjchess-20261010.nnue` 与 `runtime/rules_oracle.exe`（仍兼容通过 `from_config` 读取外部 YAML）。用户可在 `candidates` 数组加一项：

```json
{
  "id": "my-model-v1",
  "label": "我的模型",
  "engine": "runtime/my-engine.exe",
  "nnue": "models/my-model.nnue",
  "oracle": "runtime/rules_oracle.exe",
  "budget_ms": 3000,
  "options": {
    "Threads": "1",
    "Hash": "64",
    "ChasingRule": "skyrule_Jieqi"
  }
}
```

相对路径按项目根目录解析。若配置 `engine_sha256`、`nnue_sha256`，必须和实测完整 SHA-256 相同；省略时首局载入也会计算并冻结实测摘要。引擎需要接受常见 UCI 握手、`position fen ... moves ...`、`go movetime` 和实际揭子身份后缀。

保存后在助手结束当前局，点“载入更新候选”；模型切换仅在下一局生效。每个 `id` 在同一注册表中需唯一。预算为正整数，最大 60 秒；思考还受应用截止时间约束。现阶段不支持任意 Python 对象或非 UCI 控制器直接热加载。
