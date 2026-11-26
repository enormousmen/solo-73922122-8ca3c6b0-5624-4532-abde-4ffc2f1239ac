# 内存吃紧也不断更：单进程合批续写 API

FastAPI + NumPy 的单进程续写服务。内置一个固定权重的小型自回归模型；
提交**前缀 token、抽样种子、续写长度**后，请求进入 FIFO 队列，待处理请求
合批运行，**每轮为每单抽一个 token** 并公布。一轮中遇到 `MemoryError`
时，本轮已抽出但尚未公布的 token 全部作废，批次严格缩小后重试同一续写
位置；已公布的 token 始终可查。缩到单条仍 OOM 时只把该单标记为 `failed`，
其余请求继续；内存恢复后可对该单调 `/resume` 从最后一个已公布 token 续跑。

同一个 `(prefix, seed, length)`，无论**单跑、合批、OOM 拆批恢复还是失败后
续跑**，完整续写逐 token 相同。`tests/` 与 `demo/demo.py` 对此有断言。

---

## 1. 做成的功能

- `POST /v1/completions`：提交 `prefix: int[]`（可空，长度 ≤256；非负 token
  id，超出内置小词表的 id 会确定性映射进嵌入表，因此任意前缀都能跑）、
  `seed: int64`（允许负数）、`length: 1..512`，返回 job 快照与查询地址（200）。
  同时接受常见别名字段名：`prefix_tokens/tokens/prompt_tokens`、
  `sampling_seed`、`continuation_length/n_tokens/max_new_tokens/max_tokens`。
- `GET /v1/jobs/{id}`（另有别名 `GET /v1/completions/{id}`）：按单查询状态、进度
  （`progress.published/total/remaining/fraction`）和**已公布的**
  `published_tokens`（同时给别名字段 `tokens`）；失败时带
  `error_code/error`，且已公布 token 保留。
- `GET /v1/jobs`：列出全部单。
- `POST /v1/jobs/{id}/resume`：仅对 `failed` 单生效，从最后公布位置续到原长度。
- 单进程后台 batcher 线程：FIFO 取单、可配 `MAX_BATCH_SIZE`（默认 4）、
  tick + linger 合并并发提交；一轮为每单抽 1 个 token，整轮成功后一次性提交。
- OOM 恢复（`app/batcher.py`）：
  - 抽样先写本轮本地 buffer，整轮成功才 `commit_round` 公布，天然“作废本轮”；
  - 捕获真正的 `MemoryError`（NumPy 分配失败同一路径），事件记录
    `completed_samples` 与被作废的 `discarded_samples`；
  - 缩批规则严格变小：优先缩到“故障前已完成的单数”，0 个完成则减半；
  - 被移出批次的单不丢，下一轮重新入批；
  - 批次为 1 仍 OOM → 仅该单 `failed/out_of_memory_single`，其他单照常调度。
- 确定性（见下节）：单跑 / 合批 / 拆批恢复 / resume 结果逐 token 一致。
- 可观测：`GET /v1/stats`（轮次、OOM、缩批、失败、提交批次大小直方图）、
  `GET /v1/events`（`job_submitted / round_committed / round_oom /
  batch_shrink / job_failed / job_resumed ...` 结构化事件）、
  `GET /v1/model`（权重指纹）、`GET /healthz`。
- OOM 故障注入管理 API（演示/测试用，因为模型很小，真机很难自然 OOM）：
  - `POST /admin/faults/oom-round` `{"after_samples": 2, "times": 1}`
    ：一轮抽满 2 单后抛 `MemoryError`，可武装 N 次；
  - `POST /admin/faults/poison` `{"job_id": "..."}`：让某单的分配永远 OOM；
  - `DELETE /admin/faults`：清除（表示内存恢复）。
- Docker：`Dockerfile` + `docker-compose.yml`（含 healthcheck 与一键演示
  profile `demo`）。
- 测试：16 个 pytest 用例（确定性、合批一致、部分抽样 OOM、连续减半、
  单条失败隔离、resume 一致、HTTP 校验/404/409、真实后台线程端到端）。
- 演示：`demo/demo.py`（仅标准库），4 个场景、27 项断言，打印真实请求/响应
  与 OOM/缩批事件。

## 2. 为什么任何跑法都逐 token 一致

关键有两条（`app/model.py`）：

1. **每一步的随机数只由 `(seed, step)` 决定**：第 `step` 个续写 token 使用
   `np.random.default_rng(blake2b("continuation-step/v1", seed, step))`
   产生的独立 PRNG，不使用跨请求/跨轮共享、会被 OOM 重试打乱的 RNG 流。
2. **每个单的前向计算完全独立**：固定权重（由常量种子 `0x5EED1234` 生成，
   启动信息里有 sha256 指纹）的小型 context-window MLP；输入只取决于
   `prefix + 已公布 token`，不做 batch 维归约、没有 BatchNorm 之类的批次状态。

因此同一续写位置在单跑、4 单合批、OOM 后只跑前 2 单、或失败 resume 时，
执行的 NumPy 运算和抽到的随机数完全相同。被作废的 token 重抽出来也相同
（测试甚至断言了 OOM 事件里作废的 token 等于重试后公布的 token）。

## 3. 目录结构

```
app/
  config.py    # 环境变量配置
  model.py     # 固定小模型 + 按 (seed,step) 派生的确定性采样
  jobs.py      # Job 状态、线程安全注册表、进度快照
  faults.py    # OOM 故障注入 + 结构化事件环
  batcher.py   # 合批调度、整轮提交、OOM 缩批/单条失败/resume
  main.py      # FastAPI 路由与生命周期
tests/         # 16 个 pytest 用例
demo/demo.py   # 标准库端到端演示（27 项检查）
Dockerfile
docker-compose.yml
requirements.txt
```

## 4. 用 Docker Compose 启动并看演示

```bash
cd /path/to/workspace
docker compose up --build            # API 在 http://localhost:8000，/docs 可交互
```

另开一个终端跑内置演示容器（自动等 healthcheck，再打
`http://continuation-api:8000`）：

```bash
docker compose --profile demo run --rm demo
```

或者在宿主机直接跑演示脚本（只需 Python 3，标准库；默认打
`http://127.0.0.1:8000`）：

```bash
python3 demo/demo.py
```

常用环境变量：`MAX_BATCH_SIZE`（默认 4）、`BATCH_TICK_SECONDS`（0.25）、
`BATCH_LINGER_SECONDS`（0.15）、`SAMPLING_TEMPERATURE`（1.0）。
compose 里把 tick/linger 调慢到 0.4/0.2，方便肉眼观察逐轮进度。

### 4.1 curl 走查：一轮抽了 2 单后 OOM，缩批续跑

```bash
B=http://localhost:8000

# 1) 武装一次 OOM：某轮抽完 2 个单之后抛 MemoryError
curl -s -X POST $B/admin/faults/oom-round \
  -H 'Content-Type: application/json' \
  -d '{"after_samples":2,"times":1}'

# 2) 立刻提交 4 个请求（示例用 0..31 的 token；任意非负 id 都接受）
for s in 11 22 25 26; do
  curl -s -X POST $B/v1/completions -H 'Content-Type: application/json' \
    -d "{\"prefix\":[1,2,$s],\"seed\":$s,\"length\":6}"
done

# 3) 看该单进度与已公布 token（轮询）
curl -s $B/v1/jobs/<job_id>

# 4) 看 OOM 与 4 -> 2 缩批事件（含本轮被作废的抽样）
curl -s "$B/v1/events?limit=100"
curl -s $B/v1/stats
```

真实事件长这样（节选自一次实跑）：

```json
{
  "type": "round_oom",
  "batch_size": 4,
  "completed_samples": 2,
  "discarded_samples": [
    {"job_id": "aa255e8313fe", "token": 31},
    {"job_id": "b7869ca7c06e", "token": 1}
  ],
  "error": "simulated OOM after 2 completed sample(s) in this round",
  "source": "armed_oom_round"
}
{
  "type": "batch_shrink",
  "from_batch_size": 4,
  "to_batch_size": 2,
  "kept_job_ids": ["aa255e8313fe", "b7869ca7c06e"],
  "requeued_job_ids": ["37c076642bda", "c8f50ee46bcf"],
  "reason_completed_samples": 2
}
```

这之后无需客户端做任何事：前 2 单用缩小的批次重试并公布该 token，
后 2 单下一轮重新入批，4 单最终全部 `succeeded`，token 与单跑一致。
OOM 前已公布的 token 在 `GET /v1/jobs/{id}` 中原样可查。

### 4.2 curl 走查：缩到单条仍失败，只失败该单，随后续跑

```bash
# 提交并等它先公布几个 token，拿到 <pid>
curl -s -X POST $B/v1/completions -H 'Content-Type: application/json' \
  -d '{"prefix":[9,8,7,6],"seed":555,"length":8}'

# 让这一单持续 OOM；再提交其他请求作为旁观单
curl -s -X POST $B/admin/faults/poison \
  -H 'Content-Type: application/json' -d '{"job_id":"<pid>"}'

curl -s $B/v1/jobs/<pid>
# status=failed, error_code=out_of_memory_single,
# published_tokens=[12,20,19]  <- 已公布部分保留

# 其他单仍正常 succeeded。内存恢复 = 清除故障：
curl -s -X DELETE $B/admin/faults

# 从第 4 个 token 继续，最终结果与单跑完全一致：
curl -s -X POST $B/v1/jobs/<pid>/resume
```

该例最终为 `[12, 20, 19, 28, 19, 9, 13, 16]`，与单跑基线相同。

## 5. 不用 Docker 的本地运行

需要 Python 3.11：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另一个终端
python demo/demo.py
```

跑测试：

```bash
pip install pytest httpx
python -m pytest tests/ -q
```

## 6. 实测情况（交付前在本工作区真实执行）

本环境有 Python 3.11.2、可联网装 wheel，但**没有 docker / compose 可执行文件，
也没有 Docker daemon**，因此 compose 的实际 `up` 未能在本机执行；
`docker-compose.yml` 已通过 YAML 解析校验，Dockerfile 按标准
`python:3.11-slim + pip install -r requirements.txt + uvicorn` 编写。
应用本身用等价的 venv + uvicorn 做了完整实测：

- 依赖：`numpy 2.4.6`、`fastapi 0.165.0`、`uvicorn`、`pytest 9.2.0`、`httpx`。
- `python -m pytest tests/ -q`：**19 passed**。
  - 确定性种子稳定性；同请求两次单跑相同；
  - 4 单合批 == 各自单跑；
  - 抽完 2 单注入 OOM：事件 `batch 4 / completed 2 / discarded 2`、
    `batch_shrink 4→2`、旧 token 前缀不变、作废 token 等于重抽 token、
    最终 4 单全部 == 单跑；
  - `after_samples=0,times=2`：`4→2→1` 减半后成功且结果一致；
  - poison 单：保留 3 个已公布 token、`out_of_memory_single` 失败、
    旁观 2 单成功；清 poison + resume 后完整续写 == 单跑；
  - HTTP：health/model、422 校验（`length=0/-3/513`、负 token、越界 int64
    seed、prefix 非数组、缺 seed）、空前缀/超大 token id/负 seed 放行且确定、
    字段别名与 `/v1/completions/{id}` 别名、404、成功单 resume 返回 409、
    真实后台线程 OOM 恢复与 poison→再失败→清除→resume 全链路。
- `python demo/demo.py`（真实 uvicorn，默认 0.25s tick）：
  **27/27 checks passed，exit 0**。覆盖：5 个单跑基线、4 单合批一致、
  运行中武装 OOM（先公布 3 token → 4→2 拆批 → 已公布内容不变 →
  最终逐 token 一致）、poison 单失败隔离、故障未清时 resume 再失败、
  `DELETE /admin/faults` 后 resume 且结果与单跑一致。
- 额外用 curl 实测了提交/查询/武装 OOM/事件/stats；非法输入（负 token、
  `length=0` 等）返回 422，而超出内部词表的 token id（33、44、10000）会被
  确定性吸收，不会被拒。
- 模型信息实测：`version=fixed-small-numpy-v1`、`vocab=32`、
  `param_count=10864`、
  `weights_sha256=e3d60673e0c4203993c554cddf4d01e6a113d3af239bdc0d116cf3b2c4e7923e`。
- 示例确定性输出（seed=101, prefix=[1,2,3,4], length=10）：
  `[0, 11, 1, 10, 14, 27, 11, 5, 2, 7]`，单跑/合批/拆批恢复均同。

## 7. OOM 模拟与真实内存压力的关系

内置模型只有约 1 万个参数、每次前向分配很小，正常机器上无法稳定自然 OOM，
所以提供了故障注入端点，在精确位置抛出与 NumPy 分配失败同类型的
`MemoryError`。恢复逻辑只依赖 `except MemoryError`，因此：

- 故障注入走到的缩批、作废、单条失败、事件、resume 代码路径，与真实
  `MemoryError` 完全相同；模型前向内部抛出的真实 `MemoryError` 也会被同一
  处理捕获（并附带已完成抽样数）。
- 目前没有读取 cgroup/`MemAvailable` 做主动批次大小预估，也没有真正分配
  大块内存去逼近 OOM；缩批是**出错后的反应式恢复**，这正是题目要求的语义。

## 8. 已知限制 / 剩余工作

- **未在装有 Docker 的机器上实跑 `docker compose up`**（本沙箱无 docker）。
  交付前应在目标环境执行一次第 4 节的 compose + demo 流程做最终确认。
- 任务/事件保存在单进程内存中，重启进程会丢失（题目明确要求单进程；
  如需持久化可加 SQLite/快照，resume 的确定性使重建续写很容易）。
- 缩批策略是“优先缩到故障前完成数，否则减半”，没有结合实时内存指标或
  cgroup limit 做主动准入；生产化可加 `/sys/fs/cgroup` 感知与批次内存预估。
- 没有鉴权；`/admin/faults/*` 仅适合演示/内网，生产应加保护或关闭。
- 生成是 CPU NumPy 小模型、每单独立前向（刻意以少量重复计算换最强确定性
  与最简单的作废语义）；没有做跨单向量化批处理。
- 未实现 SSE/WebSocket 推送，进度靠轮询 `GET /v1/jobs/{id}`。
