> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# deodor_trans_opt — 精炼食用油脱臭塔反式酸抑制率微批梯度累积与数值对齐

针对精炼食用油填料脱臭塔多塔板连续工况，本工程以纯 Python 3.11 标准库实现反式脂肪酸抑制率预测模型的微批梯度累积、确定性分片归约、异常真空裁决与检查点回滚，保障单条流式、微批、合批、乱序与多塔分片五态结果严格对齐。

## 本机快速验证与 CLI 探测

项目零第三方依赖，在装有 Python 3.11 的任意环境中可直接运行全量测试与 CLI 探测命令：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若已安装 pytest，亦可直接运行
PYTHONPATH=src pytest -q

# 运行端到端脱臭塔工况演示（含五态对齐与检查点提交）
PYTHONPATH=src python3 -m deodor_trans_opt demo

# 运行 O(N) 吞吐、P95 延迟与峰值内存基准
PYTHONPATH=src python3 -m deodor_trans_opt bench --trays 600 --batch-cap 12

# 运行异常工况回放（极端尺度、真空泄漏、配方换版、迟到分片撤回）
PYTHONPATH=src python3 -m deodor_trans_opt fault-replay

# 启动本机 HTTP 诊断与批提交服务
PYTHONPATH=src python3 -m deodor_trans_opt serve --host 127.0.0.1 --port 8080 --db ./deodor_local.sqlite3
```

## 系统模块与处理链路

源码位于 `src/deodor_trans_opt/`，按有向无环图拆分为七个物理独立子包，跨包调用仅通过各自公开契约或服务入口衔接：

1. `tray_capture`：脱臭塔各层填料/塔板采样接入、左闭右开时间窗边界裁剪、空板与填充槽位掩码过滤及规范键微批切分。
2. `sparge_norm`：版本化直接蒸汽量、绝对真空度、停留时间、油温与亚麻酸占比特征缩放，执行缺失哨兵隔离、极端尺度防护与零方差安全钳位。
3. `vacuum_arbiter`：物理包络裁决、真空泄漏与假读数分片平滑降权隔离，并对高亚麻酸敏感油种低温长尾工况提供保留底权。
4. `column_merge`：多脱臭塔分片确定性归约，采用规范键排序、高精度精确累加与锚点平移二阶矩归并，消除大偏置浮点抵消并实现五态等价。
5. `isomer_accum`：版本锁定的反式酸抑制率分段弹性网微批梯度累积，工艺配方换版时强制清空旧态，按有效权重归一化并执行步长衰减更新。
6. `refinery_store`：SQLite WAL 持久化，维护工艺配方版本、脱臭检查点快照、幂等提交键、乐观锁版本冲突检测与迟到分片撤回回滚。
7. `lipid_reconcile`：批前与批后抑制率误差对账、五态等价回放校验及吞吐、P95 延迟与内存峰值基准度量。

## HTTP 接口一览

服务监听默认 `8080` 端口，仅使用标准库 `http.server.ThreadingHTTPServer` 与 `sqlite3`：

| 方法与路径 | 用途 |
| --- | --- |
| `GET /healthz` | 进程与 SQLite WAL 存储健康检查 |
| `GET /routes` | 返回当前可用接口清单与默认配方版本 |
| `POST /deodor/submit-batch` | 提交脱臭塔微批采样并写入检查点（支持幂等键与乐观锁修订号） |
| `GET /deodor/checkpoints` | 按塔组或配方版本查询脱臭检查点历史 |
| `POST /deodor/revoke-shard` | 撤回迟到或异常塔板分片并回滚至洁净检查点 |
| `POST /deodor/versions` | 注册或查询脱臭工艺配方版本参数 |

详细接口契约与数据模型见 [docs/SPEC.md](docs/SPEC.md)，架构设计与二期规划见 [docs/DESIGN.md](docs/DESIGN.md)。

## 可选容器部署

本工程为单容器自包含服务，不依赖任何外部数据库或消息队列。如需以容器方式启动并映射至宿主机 `18543` 端口，可执行：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18543/healthz
docker compose down
```
