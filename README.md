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
  - **可选结束标记 `stop`**（别名 `stop_sequences/stop_token_ids/stops/...`）：
    最多 **4 条**，每条 **1～8 个词表内 token**（id `0..VOCAB_SIZE-1`，当前
    vocab=32；越界/空/过长/非整数返回 422）。也接受裸一维数组 `stop=[28,19,9]`
    表示单条标记。标记**只在续写 token 流中匹配，不匹配 prefix**。
  - **暂存尾部（pending tail）**：每轮提交后，续写末尾“可能长成某条标记前缀”
    的最长后缀不会进入 `published_tokens`（确定正文），而放在独立的
    `pending_tokens`（别名 `pending_tail/staged_tokens/pending`）；下一轮判定
    失配后随该轮一起公布。暂存 token **仍进入下一轮模型历史**，并**计入
    `length`**。
  - **命中规则**：标记首次完整作为续写后缀出现即结束，正文不含标记；同一步
    有多条标记同时命中时按**最长**一条截断。到 `length` 仍未命中则公布剩余
    尾部，`finish_reason="length"`；命中为 `"stop"`，单条 OOM 失败期间为
    `"error"`。快照另给 `end_reason`（同值）、结构化 `finish_detail`、
    `matched_stop/stop_sequence` 与 `sampled_count/sampled_position/next_step`
    （持久抽样位置，含已被标记吃掉的 token）。
- `GET /v1/jobs/{id}`（另有别名 `GET /v1/completions/{id}`）：按单查询状态、进度
  （`progress.published/total/remaining/fraction`，并附加采样口径的
  `progress.sampled/pending/remaining_to_sample`）、**已确定正文**
  `published_tokens`（同时给别名字段 `tokens`）与暂存尾部 `pending_tokens`；
  失败时带 `error_code/error`，且已公布正文与待定尾部都保留。调用方只需在本地
  正文后追加 `published_tokens[已追加长度:]`，不会追加到标记或暂存 token。
- `GET /v1/jobs`：列出全部单。
- `POST /v1/jobs/{id}/resume`：仅对 `failed` 单生效，从**最后一轮成功提交的
  抽样位置**（`steps_committed = 正文 + 待定尾部`）续到原长度；`pending_tokens`
  原样保留并继续参与推理，因此“暂存尾部后单条 OOM 再 resume”与无故障带标记
  单跑的正文、`finish_reason`、命中标记逐 token 一致。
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
  - `POST /admin/faults/poison` `{"job_id": "...", "after_step": 5}`：让某单的
    分配永远 OOM；可选 `after_step`（别名 `after_samples/at_step`）使故障在该单
    持久提交满 N 个抽样后才激活，便于确定性地“先暂存尾部、再 OOM”。`after_step`
    省略或为 0 时立即毒化（旧行为不变）。
  - `DELETE /admin/faults`：清除（表示内存恢复）。
- Docker：`Dockerfile` + `docker-compose.yml`（含 healthcheck、一键全场景演示
  profile `demo`，以及专门演示“暂存尾部→单条 OOM→续跑”的 `demo-stop` 服务）。
- 测试：**62 个 pytest 用例**（原 19 个确定性/合批/OOM/resume/HTTP 用例全保留，
  新增 `tests/test_stops.py` 共 43 项：标记校验、最长命中、暂存/冲刷、自重叠
  回退、长度上限公布尾部、prefix 不匹配、void 轮不动正文/尾部/位置、带标记的
  solo/合批/OOM 拆批/poison+resume 等价矩阵、HTTP 422/别名/全链路）。
- 演示：`demo/demo.py`（仅标准库），**5 个场景、39 项断言**；另有聚焦脚本
  `demo/stop_oom_demo.py`，**19 项断言**，逐请求打印“调用方追加轮询 token”的
  正文、暂存尾部、单条 OOM 与 resume。

## 2. 为什么任何跑法都逐 token 一致

关键有两条（`app/model.py`）：

1. **每一步的随机数只由 `(seed, step)` 决定**：第 `step` 个续写 token 使用
   `np.random.default_rng(blake2b("continuation-step/v1", seed, step))`
   产生的独立 PRNG，不使用跨请求/跨轮共享、会被 OOM 重试打乱的 RNG 流。
2. **每个单的前向计算完全独立**：固定权重（由常量种子 `0x5EED1234` 生成，
   启动信息里有 sha256 指纹）的小型 context-window MLP；输入只取决于
   `prefix + 已抽样续写（确定正文 + 暂存尾部）`，不做 batch 维归约、没有
   BatchNorm 之类的批次状态。

因此同一续写位置在单跑、4 单合批、OOM 后只跑前 2 单、或失败 resume 时，
执行的 NumPy 运算和抽到的随机数完全相同。被作废的 token 重抽出来也相同
（测试甚至断言了 OOM 事件里作废的 token 等于重试后公布的 token）。

结束标记逻辑（`app/stops.py`）是无副作用的纯函数：给定“当前全部已提交抽样 +
markers”，唯一确定正文切点、新暂存尾部与命中标记；`commit_round` 在同一把锁内
原子推进 `published_tokens / pending_tokens / steps_committed`。OOM 作废的轮次
根本不调用 `commit_round`，所以三者不变；resume 从 `steps_committed`（=
正文+暂存尾部，命中后还含标记）继续，所用 `step` 与历史和无故障单跑完全一致，
于是带 stop 的最终正文与 `finish_reason` 也逐字节相同。

## 3. 目录结构

```
app/
  config.py    # 环境变量配置
  model.py     # 固定小模型 + 按 (seed,step) 派生的确定性采样
  stops.py     # 结束标记校验 + 暂存尾部/最长命中纯函数状态机
  jobs.py      # Job 状态、正文/待定尾部/抽样位置、线程安全注册表、进度快照
  faults.py    # OOM 故障注入（含 after_step 毒化）+ 结构化事件环
  batcher.py   # 合批调度、整轮提交、OOM 缩批/单条失败/resume
  main.py      # FastAPI 路由与生命周期
tests/         # 62 个 pytest 用例（test_core/test_api/test_stops）
demo/demo.py            # 标准库端到端全场景演示（39 项检查）
demo/stop_oom_demo.py   # 暂存尾部 -> 单条 OOM -> resume 聚焦演示（19 项）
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
# 只跑“暂存尾部 -> 单条 OOM -> resume”这一个聚焦演示：
docker compose --profile demo run --rm demo-stop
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

### 4.3 curl 走查：暂存结束标记尾部 → 单条 OOM → 原接口续跑命中标记

用确定性样例 `prefix=[9,8,7,6], seed=555, length=8`，无标记单跑为
`[12,20,19,28,19,9,13,16]`。令结束标记 `stop=[[28,19,9]]`：抽完
`[12,20,19]` 后，`28`、`19` 作为标记前缀进入 `pending_tokens` 暂存，第 6 个
抽样 `9` 才完整命中。下面用 `after_step=5` 的定向毒化，让故障恰好在 5 个抽样
（正文 3 + 暂存 2）提交后发生，避免和轮询/合批时序赛跑。

```bash
B=http://localhost:8000

# 1) 提交带结束标记的单
JID=$(curl -s -X POST $B/v1/completions -H 'Content-Type: application/json' \
  -d '{"prefix":[9,8,7,6],"seed":555,"length":8,"stop":[[28,19,9]]}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')

# 2) 立即武装“满 5 个抽样后才生效”的单条毒化
curl -s -X POST $B/admin/faults/poison -H 'Content-Type: application/json' \
  -d "{\"job_id\":\"$JID\",\"after_step\":5}"

# 3) 轮询：先看到 running + 暂存尾部 [28,19]（published 正文只有 [12,20,19]）
curl -s $B/v1/jobs/$JID
# {"status":"running",
#  "published_tokens":[12,20,19], "tokens":[12,20,19],
#  "pending_tokens":[28,19], "sampled_count":5,
#  "progress":{"published":3,"sampled":5,"pending":2,
#              "remaining_to_sample":3,...},
#  "finish_reason":null, ...}

# 4) 下一轮该单在批次 1 仍 OOM -> failed；正文/待定尾部/抽样位置全部停在上轮
curl -s $B/v1/jobs/$JID
# {"status":"failed","error_code":"out_of_memory_single","resumable":true,
#  "published_tokens":[12,20,19],
#  "pending_tokens":[28,19], "sampled_count":5,
#  "finish_reason":"error", ...}

# 5) 内存恢复（清故障），用原来的 resume 接口从抽样位置 5 + 待定尾部续跑
curl -s -X DELETE $B/admin/faults
curl -s -X POST $B/v1/jobs/$JID/resume
# resume 响应仍带 "pending_tokens":[28,19], "sampled_count":5

# 6) 再查：补抽 token 9 命中标记，正文不含 [28,19,9]，原因 stop
curl -s $B/v1/jobs/$JID
# {"status":"succeeded",
#  "published_tokens":[12,20,19],
#  "finish_reason":"stop",
#  "matched_stop":[28,19,9], "stop_index":0,
#  "finish_detail":{"kind":"stop","reason":"stop_sequence",
#                  "matched_stop":[28,19,9],"stop_index":0},
#  "pending_tokens":[], "sampled_count":6, ...}
```

调用方侧的“直接追加新 token”姿势：本地维护 `body=[]`，每轮
`body += resp["published_tokens"][len(body):]`。由于 `published_tokens` 只含
已确定正文且只增不改，失配冲刷时一轮可能追加多个 token，也绝不会追加到暂存
尾部或标记。`demo/stop_oom_demo.py` 把上述请求、追加过程与 19 项断言完整跑了
一遍。

同一步多标记最长截断可用下例直接验证（第 4 个抽样 `28` 同时命中 `[28]` 与
`[19,28]`，按最长 `[19,28]` 截断，正文为 `[12,20]`）：

```bash
curl -s -X POST $B/v1/completions -H 'Content-Type: application/json' -d '{
  "prefix":[9,8,7,6],"seed":555,"length":6,
  "stop":[[28],[19,28]]
}'
# 轮询到 succeeded：published_tokens=[12,20], finish_reason="stop",
# matched_stop=[19,28]
```

（若用 `[[9],[19,9],[28,19,9]]`，三者在最后一个 `9` 处同时命中，最长截断为
`[28,19,9]`；但更早的那个 `19` 已在中间轮失配并公布，所以最终正文是
`[12,20,19]` 而不是 `[12,20]`——“暂缓/失配即公布”的时序如此。）

到长度上限仍未命中时，暂存尾部会在同一轮全部公布，`finish_reason="length"`：
上例把 `length` 改成 `4`，抽到 `[12,20,19,28]`（`28` 暂存后触顶并冲刷），
最终 `published_tokens=[12,20,19,28]`、`finish_reason="length"`。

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

本环境有 Python 3.11.2、可联网装 wheel，但**没有 docker / compose 可执行文件、
没有 Docker daemon/socket，也没有任何容器运行时**，因此 compose 的实际 `up`
未能在本机执行；`docker-compose.yml` 已通过 PyYAML 解析校验（三个 service、
两个 demo profile 命令均正确），Dockerfile 按标准
`python:3.11-slim + pip install -r requirements.txt + uvicorn` 编写，新增的
`app/stops.py` 会被 `COPY app ./app` 一并带入镜像。应用本身用等价的
venv + uvicorn 做了完整实测：

- 依赖：`numpy 2.4.6`、`fastapi 0.165.0`、`uvicorn`、`pytest 9.2.0`、`httpx`
  （另装 `pyyaml` 仅用于校验 compose 文件）。
- `python -m pytest tests/ -q`：**62 passed**（原 19 个全绿，新增
  `tests/test_stops.py` 43 个）。原有覆盖：
  - 确定性种子稳定性；同请求两次单跑相同；
  - 4 单合批 == 各自单跑；
  - 抽完 2 单注入 OOM：事件 `batch 4 / completed 2 / discarded 2`、
    `batch_shrink 4→2`、旧 token 前缀不变、作废 token 等于重抽 token、
    最终 4 单全部 == 单跑；
  - `after_samples=0,times=2`：`4→2→1` 减半后成功且结果一致；
  - poison 单：保留 3 个已公布 token、`out_of_memory_single` 失败、
    旁观 2 单成功；清 poison + resume 后完整续写 == 单跑；
  - HTTP：health/model、422 校验、别名、404、成功单 resume 409、
    真实后台线程全链路。
- 新增 stop/暂存尾部专项测试（`tests/test_stops.py`）：
  - 标记规范化：`None/[]/裸一维/嵌套` 形态、去重；5 条、空标记、长度 9、
    token `-1/32/1.5/"x"/true`、混合形态全部抛错/422；长度 1 与 8 边界放行；
  - 纯状态机：暂存前缀、命中、失配整段冲刷、同一步多标记取最长、短标记在
    长标记未完成时先命中、自重叠标记的回退（KMP 风格边界）；
  - 真实 batcher 单跑：命中排除标记且 `finish_reason=stop`、首 token 即标记
    得到空正文、**prefix 内出现标记不匹配**、`length=4` 触顶冲刷 `28` 得
    `[12,20,19,28]` + `length`、无 stop 时行为同基线；
  - 6 组不同 stop 配置 × （solo / 4 单合批 / 首轮 OOM 拆批 / 中途 poison +
    resume）的正文、`finish_reason`、`matched_stop` **完全一致**；
  - 直接调 `_attempt` 构造“抽完第 5 个抽样后 OOM 作废”，断言作废后
    `published=[12,20,19]`、`pending=[28]`、`sampled_count=4` 分毫不动，重试后
    pending 正确长到 `[28,19]`；
  - `after_step=5` 毒化：失败快照精确保留正文 `[12,20,19]` + 尾部 `[28,19]` +
    位置 5；清故障 resume 后 `stop` 命中；
  - HTTP：8 组非法 stop 负载 422、裸一维与 `stop_sequences` 别名 200、
    length 冲刷、以及完整的 HTTP “暂存尾部→单条 OOM→resume == 无故障参考”。
- 另跑了两个临时随机性质校验（未入库）：300 组随机 stop/length 下逐轮提交与
  `classify_continuation` 完全一致且正文只增不缩；60 组随机 prefix/seed/
  length/stops 与随机 step 毒化+resume 后，正文和结束原因与 solo 全一致。
- `python demo/demo.py`（真实 uvicorn，compose 同款
  `TICK=0.4 / LINGER=0.2`）：**39/39 checks passed，exit 0**，含新场景 5
  （现场轮询到 `pending_tokens=[28,19]` → `out_of_memory_single` 保留尾部 →
  清除 → 原 `/resume` → `finish_reason=stop` 且与无故障带标记参考一致）。
  在 `TICK=0.01/LINGER=0` 的快速服务器上也跑过，仍 39/39（现场窗口极短时由
  失败快照中的确定性尾部兜底断言，不 flaky）。
- `python demo/stop_oom_demo.py`：**19/19 checks passed，exit 0**；在快速
  服务器上连跑 3 次均通过且都现场抓到暂存尾部。脚本同时演示调用方
  `body += published_tokens[len(body):]` 的追加过程。
- 用 curl 实测了第 4.3 节全部请求，真实关键字段依次为：
  running `published=[12,20,19] pending=[28,19] sampled=5` →
  failed `out_of_memory_single`（同正文/同尾部/位置 5，`finish_reason=error`）→
  resume 响应仍带 `pending=[28,19] sampled=5` →
  succeeded `published=[12,20,19] finish_reason=stop matched_stop=[28,19,9]
  sampled=6`。另实测最长多标记截断 `[12,20]` 与 `length=4` 冲刷。
- 额外用 curl 实测了原有提交/查询/武装 OOM/事件/stats；非法输入（负 token、
  `length=0`、非法 stop 等）返回 422，而超出内部词表的 **prefix** token id
  （33、44、10000）仍会被确定性吸收，不会被拒（stop 标记则严格要求词表内）。
- 模型信息实测：`version=fixed-small-numpy-v1`、`vocab=32`、
  `param_count=10864`、
  `weights_sha256=e3d60673e0c4203993c554cddf4d01e6a113d3af239bdc0d116cf3b2c4e7923e`
  （`model.py` 未改动，指纹与基线相同）。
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

- **未在装有 Docker 的机器上实跑 `docker compose up`**（本沙箱无 docker CLI、
  daemon/socket 或任何容器运行时）。已做的替代验证：compose YAML 通过 PyYAML
  解析；用 Dockerfile 的同一条 uvicorn 命令在 venv 中真实起服务，并分别用
  compose 同款慢节拍（0.4/0.2）与极快节拍跑通 `demo/demo.py` 与
  `demo/stop_oom_demo.py`。交付前仍建议在目标 Docker 环境执行一次
  `docker compose up --build` + `docker compose --profile demo run --rm demo`
  （以及 `demo-stop`）做最终确认。
- 结束标记只支持**词表内 token id 序列**（题目明确“由 1～8 个词表内 token
  组成”）；没有接入 tokenizer，因此不接受字符串标记，也没有
  大小写/空白归一化。标记只在续写流中匹配，刻意不跨 prefix 边界。
- 结束标记命中后，被吃掉的标记 token 可由 `sampled_count` 与
  `matched_stop`/事件还原，但快照不再提供包含标记在内的完整
  `sampled_tokens` 列表（正文 + `pending_tokens` 在未命中阶段即完整抽样流）。
- 任务/事件保存在单进程内存中，重启进程会丢失（题目明确要求单进程；
  如需持久化可加 SQLite/快照，resume 的确定性使重建续写很容易）。
- 缩批策略是“优先缩到故障前完成数，否则减半”，没有结合实时内存指标或
  cgroup limit 做主动准入；生产化可加 `/sys/fs/cgroup` 感知与批次内存预估。
- 没有鉴权；`/admin/faults/*` 仅适合演示/内网，生产应加保护或关闭。
- 生成是 CPU NumPy 小模型、每单独立前向（刻意以少量重复计算换最强确定性
  与最简单的作废语义）；没有做跨单向量化批处理。
- 未实现 SSE/WebSocket 推送，进度靠轮询 `GET /v1/jobs/{id}`。
