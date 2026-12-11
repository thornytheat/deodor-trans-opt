# 数据契约与接口规范

## 1. 核心数据模型

### 1.1 塔板采样记录 (`TrayTelemetry`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `column_id` | `str` | 脱臭塔编号（如 `COL-A1`） |
| `tray_level` | `int` | 填料层/塔板序号（自上而下 `1..12`） |
| `sample_epoch_ms` | `int` | 采样毫秒时间戳 |
| `seq_no` | `int` | 同毫秒内单调序号 |
| `oil_grade` | `str` | 油种标识（见 `config/oil_grades.json`） |
| `tray_state` | `str` | `ACTIVE` / `PADDING` / `EMPTY_BED` / `MAINTENANCE` |
| `oil_temp_c` | `float \| None` | 塔板油温（°C） |
| `vacuum_mbar` | `float \| None` | 绝压真空度（mbar） |
| `sparge_steam_pct` | `float \| None` | 直接蒸汽占比（% 相对油流量） |
| `residence_min` | `float \| None` | 停留时间（min） |
| `linolenic_pct` | `float \| None` | 进料亚麻酸 C18:3 占比（%） |
| `observed_suppression` | `float` | 实测反式酸抑制率（`[0.0, 1.0]`） |
| `shard_id` | `str` | 来源采集分片标识 |

### 1.2 时间窗与规范键规则

- **左闭右开时间窗**：采样记录落入 `[start_ts, end_ts)` 区间才被保留，即 `start_ts <= sample_epoch_ms < end_ts`。右边界 `end_ts` 归属下一相邻时间窗，防止窗口衔接处重复统计。
- **规范排序键**：`(column_id, tray_level, sample_epoch_ms, seq_no)`。无论上游流顺序或并行分片次序如何，归约前均按此键确定性排序。
- **特征向量顺序**：固定为 6 维 `[oil_temp_c, vacuum_mbar, sparge_steam_pct, residence_min, linolenic_pct, thermal_load_idx]`。

### 1.3 配方版本参数 (`NormRecipeVersion`)

- `recipe_version`: 唯一字符串版本标识，例如 `recipe-2026.04-std`。
- `centers`: 6 维特征中心字典。
- `scales`: 6 维特征缩放尺度字典，任意维度绝对值低于 `min_scale_floor` 时自动钳位至 `1e-6`。
- `sentinels`: 显式缺失哨兵集合（默认 `-999.0`, `-9999.0`, `-99999.0`，并始终拦截 `NaN` / `±Inf` / `None`）。

## 2. 数值对齐容差与不变量

| 校验项 | 约束标准 |
| --- | --- |
| 单条 / 微批 / 合批 / 乱序 / 分片五态权重最大偏差 | `<= 1e-10` |
| 五态有效活跃权重总和守恒误差 | `<= 1e-11` |
| `1e9 + delta` 大偏置叠加增量保真相对误差 | `<= 1e-9` |
| 极端尺度 `1e120` / `1e-120` 范数计算结果 | 有限浮点数，无 `NaN`/`Inf` |
| 配方版本切换时历史微批缓存状态 | 必须强制清零，且在回执中记录 `reset_triggered = true` |
| 高亚麻酸油种（`linolenic_pct >= 7.0`）低温合法工况 | 保留权重 `>= min_long_tail_weight`（默认 `0.45`），禁止误判剔除 |
| 分片撤回恢复后权重/对账与未收故障分片的洁净重跑 | 权重最大偏差 `<= 1e-10`，有效权重与活跃塔板数完全一致 |
| 同一 `(column_group, shard_id)` 撤回重试 | 返回同一回执，撤回仅生效一次（账本仅一行） |
| 多塔恢复耗时与峰值内存 | 均不超过对应洁净重跑的 `2.0x` |

## 3. HTTP JSON API 契约

所有响应均返回 `Content-Type: application/json; charset=utf-8`。

### `GET /healthz`
返回 `200 OK`：
```json
{"status": "ok", "service": "deodor_trans_opt", "wal_mode": "wal", "checkpoint_count": 3}
```

### `GET /routes`
返回 `200 OK`，列出所有注册路径与当前默认配方版本。

### `POST /deodor/versions`
注册或更新脱臭工艺配方版本：
```json
{
  "recipe_version": "recipe-2026.05-flax",
  "centers": {"oil_temp_c": 195.0, "vacuum_mbar": 1.4, "sparge_steam_pct": 1.8, "residence_min": 68.0, "linolenic_pct": 48.0, "thermal_load_idx": 0.72},
  "scales": {"oil_temp_c": 12.0, "vacuum_mbar": 0.4, "sparge_steam_pct": 0.5, "residence_min": 15.0, "linolenic_pct": 8.0, "thermal_load_idx": 0.25}
}
```
返回 `201 Created`。

### `POST /deodor/submit-batch`
提交脱臭塔微批工况并持久化检查点：
```json
{
  "column_group": "line-east",
  "recipe_version": "recipe-2026.04-std",
  "idempotency_key": "batch-east-20260410-001",
  "expected_revision": 0,
  "window_start_ms": 1712700000000,
  "window_end_ms": 1712700900000,
  "micro_batch_size": 8,
  "trays": [ ... ]
}
```
- 首次提交返回 `200 OK` 及最新 `checkpoint_id`、`revision_no`、`weights`、`reconcile` 对账结果。
- 相同 `idempotency_key` 重复提交返回 `200 OK` 且 `idempotent_replay: true`，不重复更新权重。
- `expected_revision` 与当前库内修订号不符时返回 `409 Conflict`。

### `GET /deodor/checkpoints?column_group=line-east&limit=20`
返回按 `revision_no` 倒序排列的检查点列表。

### `POST /deodor/revoke-shard`
撤回异常或迟到塔板分片，并以洁净重跑方式恢复该塔组：
```json
{"column_group": "line-east", "shard_id": "shard-leak-02", "reason": "vacuum_seal_leak"}
```
返回 `200 OK` 及 `revocation_id`、`rolled_back_checkpoint_id`、`restored_checkpoint_id` 与 `replayed_batches` 明细。恢复语义：

- **影响面界定**：仅使首次承载该分片的检查点及其后检查点失效（标记 `ROLLED_BACK`），此前的洁净检查点保持 `ACTIVE` 不动；受影响批次按提交顺序列入 `replayed_batches`。
- **洁净重放对齐**：每个受影响批次使用其原始提交报文（持久化于 `batch_submissions`）重放，撤回分片的塔板在入口剔除，并沿用该批次自身锁定的 `recipe_version`（含换版强制清零），恢复后的抑制率权重、有效权重与对账结果与“从未收到故障分片”的洁净重跑严格一致（权重偏差 `<= 1e-10`）。
- **首批撤回配方钉住**：撤回某塔组首个批次时，基线恢复为该批次配方版本的初始参数，不会退化为服务标准版配方。
- **幂等回执**：相同 `(column_group, shard_id)` 重试返回同一 `revocation_id`，`idempotent_replay: true` 且 `replayed_batches` 为空，撤回只生效一次；不存在的分片返回 `404`。
- **续训隔离**：撤回完成后的新提交会自动剔除所有已撤回分片的塔板；多塔恢复的耗时与峰值内存不超过洁净重跑的两倍。

## 4. CLI 规范

入口：`python3 -m deodor_trans_opt <command>`

- `demo`：运行典型多塔混批（含高亚麻酸油种与填充槽位）全链路演示，输出 JSON 报告。
- `bench --trays N --batch-cap K`：生成 `N` 条确定性塔板样本，执行微批归约与参数更新，输出 `trays_per_sec`、`elapsed_ms`、`p95_ms` 与 `peak_kb`。
- `fault-replay`：执行极端尺度、大偏置叠加、缺失哨兵、零方差、真空泄漏、配方换版、幂等重放、乐观锁冲突、分片撤回、撤回幂等重试与撤回洁净重放对齐十一项异常回放校验，全部通过返回退出码 `0`。
- `serve --host H --port P --db PATH`：启动多线程 HTTP 服务。

## 5. 预留扩展契约（二期）

- `POST /deodor/submit-batch` 请求体预留可选 `target_objectives` 扩展字段，未来用于多目标生育酚保留率联合优化。
- `NormRecipeVersion` 预留 `metadata` 映射字段，用于绑定在线近红外仪校准批次编号与酸价修正曲线。
