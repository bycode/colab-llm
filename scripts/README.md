# WSL 脚本用法：`apply.sh` / `serve.sh`

在 **WSL** 里用官方 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) 抢 Colab 运行时、挂载 Drive、启动推理服务（含 Cloudflare 隧道）。  
不要在 PowerShell / CMD 里直接跑这些 `.sh`。

```
WSL
 ├─ 1. apply.sh  → 抢机器 → 挂 Drive → rsync 模型到 /content/models（只在这里拷）
 └─ 2. serve.sh     → 起 llama-server + CF 隧道（本机已有模型则不再同步）
         │
         ▼
Colab VM：llama-server + cloudflared ──隧道──▶ 你的域名 / trycloudflare
         ▲
本地客户端（chat.py / Magpie 等）读 .env 调用
```

## 用 profile 复用配置

一份 JSON 文件可以同时配置申请、启动和关闭。[完整示例](../profiles/example.json) 列出了所有可用字段，可以复制后按需修改。[T4 冒烟配置](../profiles/t4-smoke.json) 只设置运行模式和尝试次数，机型、显存、模型和路径都从默认值取得。

```bash
./scripts/apply.sh --profile profiles/t4-smoke.json &&
  ./scripts/serve.sh --profile profiles/t4-smoke.json

./scripts/serve.sh close --profile profiles/t4-smoke.json
```

已有会话时可以直接执行 `serve.sh --profile`。配置文件路径相对于 WSL 当前目录，配置里的模型路径指向 Colab VM。`--profile` 使用 WSL 自带的 `python3` 解析 JSON。显式命令行参数优先，其次是 profile、已有的路径环境变量和内置默认值。以下字段均可省略。

| 字段 | 作用 |
| --- | --- |
| `mode` | `gpu` 正式模式、`test-gpu` GPU 冒烟、`cpu` CPU 冒烟。默认 `gpu`。 |
| `session` | 会话名。默认随模式选择 `grab-gpu`、`grab-gpu-test` 或 `grab-cpu`。 |
| `gpu`、`min_vram` | `apply.sh` 申请的机型和最低显存（GB，整数）。默认正式模式 G4 / 90，GPU 冒烟 T4 / 14。 |
| `high_mem`、`max_tries`、`no_copy` | `apply.sh` 是否申请高内存、最多尝试次数（`0` 表示不限）、是否跳过模型复制。 |
| `drive_mount`、`models_dir` | Drive 挂载点和模型根目录。省略 `models_dir` 时使用 `<drive_mount>/MyDrive/models`。服务也在根目录查找 `secrets.json` 和 `bin/`。 |
| `model_dir`、`model_file` | 根目录下的模型子目录和 `.gguf` 文件名。`org/repo` 对应 Drive 中的 `org__repo`。 |
| `local_models` | VM 本地权重目录，默认 `/content/models`。 |
| `chat`、`no_monitor` | `serve.sh` 是否在启动后测速、是否跳过保活。冒烟模式会自动测速。 |

例如用 `./scripts/apply.sh --profile my-model.json --min-vram 20` 临时覆盖显存门槛。服务端可以用显式会话名、`--model-file` 等参数覆盖对应配置。

## 使用命令行参数

标准两步（模型参数两边保持一致）：

```bash
./scripts/apply.sh \
  --model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  --model-file Inkling-2-Mini-Q4_K_M.gguf

./scripts/serve.sh grab-gpu \
  --model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  --model-file Inkling-2-Mini-Q4_K_M.gguf

./scripts/serve.sh close grab-gpu
```

默认 27B 时更短：

```bash
./scripts/apply.sh          # 抢 G4 + 拷默认 Q8
./scripts/serve.sh             # 直接开服，不再拷
./scripts/serve.sh close
```

---

## 前置条件

1. **WSL** + 已安装 Colab CLI：
   ```bash
   uv tool install google-colab-cli
   # 或: pip install google-colab-cli
   colab version
   ```
2. **已登录 Colab**（浏览器授权一次即可）：
   ```bash
   colab sessions
   ```
3. **Google Drive** 与 Colab 同一账号；模型放在 Drive 的 `MyDrive/models/`（中文桌面版常见为 `我的云端硬盘/models`）。
4. （正式服务）Drive 里已有大模型 GGUF；（冒烟）已有  
   `models/bartowski__Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`。
5. （固定域名，可选）先跑一次 `./scripts/setup_tunnel.sh`，生成 `models/secrets.json` 与仓库根目录 `.env`。

仓库根目录下执行（或给脚本绝对路径）：

```bash
cd /path/to/colab-llm   # 换成你的实际路径
chmod +x scripts/apply.sh scripts/serve.sh
```

---

## 推荐工作流

### A. 先冒烟（CPU，不耗 GPU 计算单元）

```bash
# 1) 抢 CPU session（默认名 grab-cpu），挂载 Drive
./scripts/apply.sh --cpu

# 2) 用 0.5B 跑通：复制模型 → 预编译 CPU llama-server → 对话 → CF 隧道
./scripts/serve.sh grab-cpu --test

# 3) 用完关闭（停止计费/释放）
./scripts/serve.sh close grab-cpu
```

`--test` 会：

- 模型：`bartowski__Qwen2.5-0.5B-Instruct-GGUF` 的 `Q4_K_M`
- 引擎：官方预编译 **CPU** `llama-server` 及后端库（缓存到 Drive `models/bin/llama-cpu/`）
- 默认再打一句本地对话，并起 Cloudflare 隧道
- 打印的模型名 alias：`qwen2.5-0.5b`

### A2. GPU 冒烟（最低档 T4，验证 CUDA 链路）

```bash
# 1) 自动申请最低档 GPU（T4、≥14GB），session=grab-gpu-test，拷 0.5B
./scripts/apply.sh --test-gpu

# 2) CUDA 预编译 llama-server + -ngl 99 + 小模型
./scripts/serve.sh grab-gpu-test --test-gpu

# 3) 用完关闭
./scripts/serve.sh close grab-gpu-test
```

`--test-gpu` 会：

- 抢卡：默认 **T4**、`min-vram=14`、session `grab-gpu-test`（可用 `--gpu L4` 等覆盖）
- 模型：同 `--test` 的 0.5B `Q4_K_M`
- 引擎：官方 **CUDA** 预编译（缓存 `models/bin/llama-cuda-*`），`-ngl 99`，上下文 4096
- 默认本地对话 + CF 隧道

### B. 正式 GPU 服务（27B）

```bash
# 1) 抢 GPU（默认 G4、要求 ≥90GB 显存；不达标会自动断连重抢）
./scripts/apply.sh
# 或 A100：
# ./scripts/apply.sh --gpu A100 --high-mem --min-vram 40 -s grab-a100

# 2) 启动正式服务（默认 session 名 grab-gpu）
./scripts/serve.sh
# 或指定 session：
# ./scripts/serve.sh grab-a100

# 3) 用完关闭
./scripts/serve.sh close
# 或 ./scripts/serve.sh close grab-a100
# 或关掉当前账号下全部 session：
# ./scripts/serve.sh close all
```

正式模式默认：`Qwen3.8-27B` Q8_0、官方 CUDA 预编译 `llama-server`（缓存到 Drive `models/bin/llama-cuda-*`）、alias `qwen3.8-27b`。

---

## `apply.sh` — 抢运行时

### 做什么

1. `colab stop` 清掉同名旧 session  
2. `colab new` 申请 GPU 或 CPU  
3. **探测实际硬件**：型号/显存不达标（Colab 自动降档）→ stop → 随机等 1–3 分钟再抢  
4. 抢到后：`colab drivemount` 挂载 Drive，确保 `MyDrive/models` 存在  
5. **立刻把模型 rsync 到 VM 本地** `/content/models/`（**只在这一步拷大文件**）  
6. （可选）向 ntfy 发成功通知  

抢到符合要求之后，**Ctrl+C 不会再自动 stop**，避免误杀已到手的机器。

### 用法

```bash
./scripts/apply.sh
./scripts/apply.sh --gpu G4 --min-vram 90
./scripts/apply.sh --gpu A100 --high-mem --min-vram 40
./scripts/apply.sh --gpu H100 -s my-gpu --max-tries 50
./scripts/apply.sh --cpu
./scripts/apply.sh --test-gpu
./scripts/apply.sh --cpu --high-mem -s download
./scripts/apply.sh -h
```

### 选项

| 选项 | 说明 | 默认 |
| --- | --- | --- |
| `--gpu NAME` | `T4` / `L4` / `G4` / `A100` / `H100` | `G4`（`--test-gpu` 时 `T4`） |
| `--cpu` | 申请 CPU（不加 `--gpu`）；默认 session 名变为 `grab-cpu` | 关 |
| `--test-gpu` | GPU 冒烟：默认 T4、≥14GB、`grab-gpu-test`、拷 0.5B | 关 |
| `--min-vram GB` | 最低显存；不达标视为失败重抢（`--cpu` 时忽略） | `90`（`--test-gpu` 时 `14`） |
| `--high-mem` | 申请高内存机型（需 Pro/Pro+） | 关 |
| `-s, --session NAME` | session 名，后续 `serve.sh` / `colab *` 都用这个 | `grab-gpu` 或 `grab-cpu` |
| `--max-tries N` | 最大尝试次数；`0` = 无限 | `0` |
| `--wait-min SEC` / `--wait-max SEC` | 失败后随机等待区间 | `60` / `180` |
| `--drive-mount PATH` | Drive 挂载点 | `/content/drive` |
| `--models-dir PATH` | Drive 模型根目录 | `/content/drive/MyDrive/models` |
| `--no-copy` | 抢到后不复制模型 | 默认会拷 |
| `--model-dir NAME` | `models/` 下子目录：`org__repo` **或** `org/repo`（`/`→`__`） | GPU→27B；CPU→0.5B |
| `--model-file NAME` | GGUF **全文件名**（须 `.gguf`） | GPU→Q8_0；CPU→0.5B Q4_K_M |
| `--ntfy URL` | 通知地址；未指定时读 `NTFY_URL` / `.env`，空字符串可关掉 | 空（不发） |
| `--fail-notify-every N` | 每 N 次失败发一次 ntfy 进度；`0`=关 | `5` |

`--model-dir` 两种写法等价：

```bash
--model-dir AtomicChat__Inkling-2-Mini-Uncensored-GGUF
--model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF
```

都会解析到 Drive：`…/models/AtomicChat__Inkling-2-Mini-Uncensored-GGUF/`。

默认拷贝目标：

| 模式 | Drive 路径（在 `models/` 下） | 本机 |
| --- | --- | --- |
| GPU（默认） | `JonathanColetti__Qwen3.8-27B-Uncensored-GGUF/…-Q8_0.gguf` | `/content/models/…-Q8_0.gguf` |
| `--cpu` / `--test-gpu` | `bartowski__Qwen2.5-0.5B-Instruct-GGUF/…-Q4_K_M.gguf` | `/content/models/…-Q4_K_M.gguf` |

指定其它模型示例：

```bash
./scripts/apply.sh \
  --model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  --model-file Inkling-2-Mini-Q4_K_M.gguf
```

环境变量（可选覆盖）：`DRIVE_MOUNT`、`MODELS_DIR`、`LOCAL_MODELS`、`NTFY_URL`、`COLAB_BIN`。

### 成功之后

终端会打印类似：

```text
session=grab-gpu  hardware=...  models=/content/drive/MyDrive/models
继续操作: colab exec/ssh/status -s grab-gpu
```

接着用同名 session 跑 `serve.sh`。

### 常见问题

| 现象 | 处理 |
| --- | --- |
| `找不到 colab CLI` | WSL 里 `uv tool install google-colab-cli`，新开终端或刷新 PATH |
| 一直「型号不匹配 / 显存不足」 | Colab 在降档；脚本会主动丢掉重抢。可换时段或改 `--gpu` / 降低 `--min-vram`（不推荐为了「抢到」而放宽到跑不动模型） |
| Drive 挂载要浏览器 | 打开 WSL 终端里 `colab drivemount` 打印的 Google 授权链接，用 `colab whoami` 显示的账号授权，再回终端按 Enter。失败时 `apply.sh` 会退出并保留 session，可手动 `colab drivemount -s <名> /content/drive`，挂载成功后直接运行 `serve.sh`。 |
| 想停掉循环抢 | `Ctrl+C`（未抢到前会清理当前尝试中的 session） |

---

## `serve.sh` — 启动服务 / 关闭 session

### 做什么

- **启动**：`colab exec -f scripts/serve.py`。假定 `apply` 已把模型放到 `/content/models/`；本机已有则**不再同步**，只做：准备 `llama-server` → 起服务 → 可选对话 → Cloudflare 隧道 → 保活。若本机缺失才从 Drive 补拷一次。  
- **关闭**：先尽量 `pkill` 掉 `llama-server` / `cloudflared`，再 `colab stop` 释放 VM。

### 重要限制（必读）

`colab exec -f` **不能**给 Python 脚本传 `sys.argv`（kernel 里仍是 `colab_kernel_launcher.py -f kernel.json`）。  
因此 `--test` / `--test-gpu` / `--chat` / `--no-monitor` 由 `serve.sh` 转成环境变量再传给远端：

| 你在 shell 写的 | 实际注入 |
| --- | --- |
| `--test` | `SERVE_TEST=1` |
| `--test-gpu` | `SERVE_TEST_GPU=1` |
| `--chat` | `SERVE_CHAT=1` |
| `--no-monitor` | `SERVE_NO_MONITOR=1` |

不要手写 `colab exec ... -- --test`，会报错。

### 用法：启动

```bash
./scripts/serve.sh                         # session=grab-gpu，正式 GPU 服务
./scripts/serve.sh grab-gpu                # 同上，显式写 session
./scripts/serve.sh --test                  # CPU 冒烟，默认 grab-cpu
./scripts/serve.sh --test-gpu              # 最低档 GPU 冒烟，默认 grab-gpu-test
./scripts/serve.sh my-gpu --test-gpu       # GPU 冒烟，使用已申请的自定义会话
./scripts/serve.sh grab-gpu --chat         # 正式服务启动后再本地流式测一句
./scripts/serve.sh grab-cpu --test --no-monitor
./scripts/serve.sh -h
```

启动时可在选项前写 **session 名**。省略时使用 profile 或当前模式的默认会话名。

### 启动开关

| 开关 | 作用 |
| --- | --- |
| `--profile FILE` | 加载 JSON 运行配置 |
| `--test` | CPU 冒烟：默认 0.5B + 预编译 CPU 二进制 + 默认做一次对话 |
| `--test-gpu` | GPU 冒烟：默认 0.5B + CUDA 预编译 + `-ngl 99` + 默认对话 |
| `--production` | 使用正式 GPU 模式，覆盖 profile 的冒烟模式 |
| `--chat` | 启动后额外做一次本地流式对话测速（`--test` / `--test-gpu` 已默认会聊） |
| `--no-monitor` | 隧道起来后退出 `colab exec`，**不**进入 5 分钟保活循环 |
| `--model-dir NAME` | 覆盖模型目录（`org__repo` 或 `org/repo`） |
| `--model-file NAME` | 覆盖 GGUF 全文件名；API alias 取自文件名（去 `.gguf`） |
| `--drive-mount PATH`、`--models-dir PATH`、`--local-models PATH` | 覆盖 Drive 挂载点、Drive 模型根目录和 VM 本地权重目录 |

与 `apply` 指定同一模型时应对齐，例如：

```bash
./scripts/serve.sh grab-gpu \
  --model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  --model-file Inkling-2-Mini-Q4_K_M.gguf
```

不加 `--no-monitor` 时，进程会一直占着 `colab exec`（保活：隧道挂了会尝试拉起）。停监控用 `Ctrl+C`；**这不会自动 `colab stop`**，要用下面的 `close`。

WSL 终端每次打印保活状态时，通过 `colab usage` 查询剩余 CU。已用 CU 是这次启动以来的账号余额净减少量，包含同账号的其他会话，充值或退款后可能为负。查询失败时会显示 `CU 暂不可用`，保活继续运行。

### 用法：关闭

```bash
./scripts/serve.sh close                 # 关闭默认 grab-gpu
./scripts/serve.sh close grab-cpu        # 关闭指定名
./scripts/serve.sh close grab-a100
./scripts/serve.sh close all             # 关闭 colab sessions 列出的全部（跳过 [? ]）
```

`close` 会尝试释放计算单元；用完务必 close，否则空闲 VM 仍可能继续扣费。

### 正式服务 vs 冒烟

| | 正式（默认） | `--test` | `--test-gpu` |
| --- | --- | --- | --- |
| 运行时 | GPU（如 `grab-gpu` / G4） | CPU（`grab-cpu`） | 最低档 GPU（`grab-gpu-test` / T4） |
| 模型目录 | `JonathanColetti__Qwen3.8-27B-Uncensored-GGUF` | `bartowski__Qwen2.5-0.5B-Instruct-GGUF` | 同左 |
| 权重文件 | `...-Q8_0.gguf` | `...-Q4_K_M.gguf` | 同左 |
| llama-server | 兼容当前驱动的 CUDA 预编译 → `llama-cuda-*`（失败才编译） | 官方 CPU 预编译 → `llama-cpu/` | 兼容当前驱动的 CUDA 预编译 → `llama-cuda-*` |
| `-ngl` | `99` | `0` | `99` |
| 上下文 | 按显存（65K–256K） | `4096` | `4096` |
| API 模型名 | `qwen3.8-27b` | `qwen2.5-0.5b` | `qwen2.5-0.5b` |
| 隧道 | 有 `secrets.json` 用固定域名，否则 trycloudflare | 同左 | 同左 |

### 和 Cloudflare / 本地客户端

1. 服务起来后终端会打印类似：
   ```text
   COLAB_LLM_URL=https://llm.example.com/v1
   COLAB_LLM_KEY=...          # 固定 secrets 时可能不打印 key
   COLAB_LLM_MODEL=qwen3.8-27b
   ```
2. 固定隧道：本地 `.env` 一般不用改。  
3. 临时 trycloudflare：每次 URL（和可能的 key）会变，需要更新 `.env` 或客户端。  
4. 本地测：`python3 chat.py`（读 `.env`）。

`secrets.json` 字段：`CF_TUNNEL_TOKEN`、`CF_HOSTNAME`、`LLM_API_KEY`（也可用 Colab Secrets，优先级更高）。

---

## 端到端示例

```bash
# —— CPU 冒烟 ——
./scripts/apply.sh --cpu
./scripts/serve.sh grab-cpu --test --no-monitor   # 看完公网自检就结束 exec
# 本地：把打印的 URL/KEY/MODEL 写入 .env 后
python3 chat.py
./scripts/serve.sh close grab-cpu

# —— GPU 冒烟（T4）——
./scripts/apply.sh --test-gpu
./scripts/serve.sh grab-gpu-test --test-gpu --no-monitor
./scripts/serve.sh close grab-gpu-test

# —— 正式 ——
./scripts/apply.sh --gpu G4 --min-vram 90
./scripts/serve.sh grab-gpu                       # 保持监控挂着
# 另一终端随便用；用完：
./scripts/serve.sh close grab-gpu
```

查看状态：

```bash
colab sessions
colab status -s grab-gpu
colab url -s grab-gpu          # 浏览器附着到同一 VM（可选）
```

---

## 故障排查

| 现象 | 原因 / 处理 |
| --- | --- |
| `Got unexpected extra argument(s) (--test)` | 不要把 `--test` 直接传给 `colab exec`；用 `./scripts/serve.sh <session> --test` |
| `unrecognized arguments: -f ...kernel.json` | 旧版 `serve.py` 用了 argparse；请更新仓库后再跑 |
| 卡在「编译 llama-server」很久 | 正式 / `--test-gpu` 应先下官方 CUDA 预编译（约 200MB）；只有预编译不可用才本地编译。`--test` 走 CPU 预编译 |
| 找不到模型 | 确认 Drive 已挂载且路径下有对应 GGUF；`--test` / `--test-gpu` / `--cpu` 看 `bartowski__Qwen2.5-0.5B-Instruct-GGUF` |
| 想换量化再拷 | `./scripts/apply.sh --model-file …-Q4_K_M.gguf`（目录用 `--model-dir`） |
| 隧道临时地址 / 公网自检失败 | 没配 `secrets.json` 或刚起来未连上；等几十秒重跑 serve，或检查 CF token |
| `serve.sh close` 关不掉 | `colab sessions` 看真实名字；`[?]` 残留需在网页/账号侧清理，或 `colab stop -s <名>` |

---

## 相关文件

| 文件 | 角色 |
| --- | --- |
| `scripts/apply.sh` | 抢 GPU/CPU + 挂载 Drive |
| `scripts/serve.sh` | 启动 / 关闭入口 |
| `scripts/serve.py` | 远端实际执行逻辑（由 `serve.sh` 经 `colab exec -f` 下发） |
| `scripts/setup_tunnel.sh` | 一次性配置 Cloudflare → `secrets.json` + `.env` |
| `scripts/download_models.py` | （可选）往 Drive 拉模型 |
| `chat.py` | 本地 OpenAI 兼容客户端 |
