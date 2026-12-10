# friday-llm 协议

本地大模型 Power。OpenAI 兼容的对话补全，加上几个给 Friday 用的扩展。启动、就绪、stdin、令牌照 [power-spec.md](power-spec.md) §2。

```
friday-llm serve --models <模型库目录> [--models <另一个目录>]… --host 127.0.0.1 --port 0 --token <T> --parent-stdin
                 [--parallel 0] [--sequences 0] [--ctx 0] [--per-sequence 0] [--speculative auto|on|off] [--draft-max 3]
                 [--llama-arg <llama-server 的参数>]…
```

- `--models`：Friday 模型库的目录（魔搭布局 `<目录>/<组织>/<仓库>/*.gguf`，HF 布局 `models--组织--仓库/snapshots/*/`）。
- `--parallel`：同时在算的请求最多几个，其余排队。0（缺省，0.2 起）= 按显存定，最多 8 个（见 [llm-design.md](llm-design.md) §4）；没给时看环境变量
  `FRIDAY_LLM_PARALLEL`（Friday「设置 › 能力」里选的，清单的 `options`，见 [power-spec.md](power-spec.md) §1）。0.1 是固定 4 个。
- `--sequences`：缓存着的序列（对话 / 前缀）最多几条；0 = 自动（见 llm-design.md §4：放得下训练上下文时按显存最多 64 条；放不下时纯注意力 32、
  混合 / 循环 / 滑窗模型 parallel + 4）。
- `--ctx`：KV 池大小；0 = 自动（见 llm-design.md §4：放得下训练上下文时按剩下的显存放大，最多装 32 个会话；放不下时是模型的训练上下文，
  按显存往下调——llama.cpp 的 fit）。序列之间共用前缀，池子不必是「序列数 × 单序列上限」。
  fit 往下调时最低压到 32K（再不够才把层挪到内存里）；0.1.2 起 MoE 模型（GGUF 的 `<架构>.expert_count` > 0）最低 128K——fit 挪的是专家张量、注意力留在显卡上，只激活一小部分，挪了也不怎么慢（实测 RTX 5080 16 GB：Qwen3.6-35B-A3B IQ4_XS 从 32K 到 128K，生成 46 tok/s）。
- `--speculative`（0.5）：投机解码（MTP，见 [llm-design.md](llm-design.md) §6）。`auto`（缺省）= 模型自带 MTP 层（GGUF 的
  `<架构>.nextn_predict_layers` > 0）或旁边有 MTP 草稿文件、权重放得进内存（系统内存 + 独立显卡显存的 85%）就开，每步按实测挑草稿长度、
  不划算就不起草；`on` = 放不进也开（测试用）；`off` = 不开。没给时看环境变量 `FRIDAY_LLM_SPECULATIVE`。出的字和不开时一样（同一个采样器逐个验证；浮点上不逐位相同，贪心时偶尔在两个候选几乎一样大的地方
  选到另一个，同 llama-server，见 llm-design.md §6.2）。
- `--draft-max`：每步最多起草几个（缺省 3，0 = 不开；混合模型每个序列按这个数多存最后一批的投影输入，见 llm-design.md §6.3）。
- `--moe-cache off|auto|<MiB>`（0.5，试验，缺省 `off`）：放不下显存的 MoE 模型的专家缓存（llama.cpp b13132 的 `moe_cache_size`，
  见 [llm-design.md](llm-design.md) §4.4）。fit 把专家挪到内存后，在显卡上留一块缓存，把常用的专家按专家换进来。`auto` 只用 fit 剩下的显存
  （独立显卡才开，Apple 芯片 / Jetson / 核显不开）；`<MiB>` 先把这么多加进 fit 的余量、让 fit 多挪专家腾出来。没给时看环境变量
  `FRIDAY_LLM_MOE_CACHE`；`--moe-cache-cpu-share 0…1`（`FRIDAY_LLM_MOE_CACHE_CPU_SHARE`，缺省 0）是缓存满了以后没命中的专家交给 CPU 算的比例。
  开着投机解码（上面的 `--speculative`）时不开（要试缓存加 `--speculative off`）。还没在独立显卡上实测，所以缺省关、清单的 `options` 里也没放开关。
- 环境变量 `FRIDAY_LLAMA_ARGS`（空格分开）追加给 llama 的参数，调试用（里面给了 `-c` / `-np` 就不按显存定；`--spec-type`、`-md`
  不认，投机解码只按上面两个开关；`--spec-draft-p-min` 照用；`--moe-cache-mib` 当成 `--moe-cache <MiB>`）。

## 1. 接口

| 接口 | 说明 |
|---|---|
| `GET /health` | `{"status":"ok"}`；模型按请求加载，不等模型 |
| `GET /v1/info` | `{id, version, "llama.cpp", capabilities, devices[{name,description,type,total,free}], model{loaded, loading, last_error, reserved_mib, loaded_reserve_mib}, in_flight}`；`model.loaded` 有调度统计 `cache`（见 §3） |
| `GET /v1/models` | 模型库目录里的 GGUF：`{data:[{id:"组织/仓库:量化档", path, size, vision, loaded}]}` |
| `POST /v1/chat/completions` | OpenAI 兼容（流式 SSE / 不流式），工具调用、思考（`reasoning_content`）、看图（`image_url` 的 data URL），字段与 llama-server 的 `/v1/chat/completions` 一样 |
| `POST /v1/models/load` | 先把模型加载好（用户在 Friday 里选了它时预热）：`{model, x_friday}` → `{model: <loaded 的信息>}` |
| `POST /v1/memory/release` | 卸载模型、腾显存：→ `{unloaded: <模型 id 或 null>}` |
| `POST /v1/memory/reserve` | 给别的程序留显存（Friday 生图 / 生视频前调，见 §1.1）：`{mib, seconds}` → `{reserved_mib, seconds, unloaded}`；`mib: 0` 取消 |

### 1.1 显存预留

本地大模型和 friday-diffusion 共用一张显卡。大模型按 llama.cpp 的 fit 加载：上下文开到模型的训练长度、按空闲显存往下调，
几乎会占满显卡，生图 / 生视频就只剩自己的权重挪到内存里、计算空间都拿不到（Wan2.2 直接失败）。光卸载也不行：
智能体紧接着的下一个请求又会把模型按满显存加载回来。所以 Friday 在提交生图 / 生视频任务前调 `reserve`：

- 之后加载模型时每张卡至少空出 `mib` MiB（`--fit-target`，放不下就少放几层到显卡、上下文小一些），最多留到整张卡的九成；
- 现在加载着的模型留得不够就卸掉（等在途请求结束），下个请求按新的预留加载；
- `seconds`（缺省 900）后失效；到期或调小后，下个请求来时没有别的请求在算就重新加载，把显存要回来。

Friday 的预留 = 生图 / 生视频模型文件的大小（主模型 + VAE + 文本编码器）+ 计算空间（生图 1.5 GB、生视频 5 GB），
15 分钟（friday-diffusion 闲置 10 分钟才放模型），生视频轮询时续、做完就取消（同时让 friday-diffusion 放掉视频模型）。

## 2. 请求里的 `model` 与 `x_friday`

```json
{
  "model": "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
  "messages": [...], "tools": [...], "stream": true,
  "x_friday": {
    "model_path": "D:/…/Qwen3.5-9B-Q4_K_M.gguf",
    "mmproj_path": "D:/…/mmproj-F16.gguf",
    "draft_path": "D:/…/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    "session": "conversation-<uuid>",
    "priority": 1000,
    "main": true
  }
}
```

- 模型：`x_friday.model_path` 直接给文件；没有就按 `model`（文件路径，或「组织/仓库[:量化档]」在 `--models` 目录里找）。
  `mmproj_path` 不给时在模型旁边找 `*mmproj*.gguf`，给空字符串 = 不看图。同一时间只加载一个模型：要的和加载着的不一样时，
  等加载着的那个的请求都结束再换，换的时候来的请求等换完。
- `draft_path`（0.5）：MTP 草稿文件（unsloth 仓库 `MTP/` 下的 `mtp-<模型>-<量化>.gguf`，和模型一起下载）。不给时在模型旁边找：
  同目录的 `mtp-*.gguf`、同目录或上一级目录的 `MTP/mtp-*.gguf`，几个量化档时 Q8_0 > Q6_K > Q5_K > Q4_K > BF16；给空字符串 = 不用单独的
  草稿文件（模型自带 MTP 层的照样开）。`mtp-*` / `dflash-*` / `eagle3-*` 和 `MTP/` 目录里的文件不当主模型列在 `/v1/models` 里，
  主模型那条多一个 `draft_path`。
- `session`：同一段对话 / 同一个子智能体的请求带同一个值。调度器把它们放在同一个序列上接着算（上一轮的 KV 原样复用）。
  **旁路请求（完成核对、预测下一步、起标题…）不要带主对话的 session**（带了会原地截断主对话的缓存）：不带或带自己的，
  调度器会从主对话分叉出去，只算最后那几百 token。
- `priority`：排队时大的先（主智能体 1000，子智能体用层数，旁路请求放中间）。
- `main`：主智能体的对话。KV 池满时最后腾它。

思考（0.4 起同 llama-server b13132）：顶层的 `enable_thinking`（Friday 的本地引擎这样发）或 `chat_template_kwargs.enable_thinking`
开关思考；`reasoning_effort` 选档，`none` 或 `off`（0.4 起）= 关，模板认这一档时照样交给模板（Qwen4 的模板只认 xhigh / high / low / off，
`enable_thinking: true` 配 `off` 会报错，所以 `off` 也要关掉 `enable_thinking`），模板会报错的档回 400。
模板不看 `enable_thinking`、只认 `reasoning_effort` 的（Inkling 2、gpt-oss 一类，加载时同一句话开 / 关各渲染一次比出来）：
关思考又没给档时自动补 `reasoning_effort: none`（模板只认 `off` 时补 `off`，0.4 起）（Inkling 2 渲染成「Thinking effort level: 0」：想得少，但模型仍会先想一小段，
模板没有跳过思考的写法，llama-server 也一样；实测 Mini 算 17×23，缺省 0.9 档想 454 字、0 档 220 字）。
模板认哪些档在 `/v1/info` 的 `model.loaded.reasoning_effort_levels`（低到高）。

工具（0.4 起同 llama-server b13132）：`tool_choice` 除了 `auto` / `none` / `required`，还可以指定工具
`{"type":"function","function":{"name":…}}`（只许调这一个、必须调）或 `{"type":"allowed_tools","allowed_tools":{"mode":"auto|required","tools":[…]}}`
（只把这几个交给模板和解析器）；名字要正好对上 `tools` 里的一个，否则 400。只有通用的自动解析器和 qwen3-coder（Qwen3.5、Qwen4）、
functionary、kimi-k2、ministral3 的解析器按名字限定，Inkling 2 等专用解析器还不管（llama-server 一样；实测 Inkling-2-Mini 指定 get_time
仍调了 get_weather）。`none` 时工具照样交给模板、只是不解析工具调用，模型还写工具调用的话原样出现在正文里（llama-server 一样，
实测 Qwen4）；不想让它调就别带 `tools`。带工具（`tool_choice` 不是 `none`）时不能再给
`grammar`、`response_format` / `json_schema`（400）。采样的 `repetition_penalty` 是 `repeat_penalty` 的别名。

## 3. 返回

和 llama-server 一样（`usage.prompt_tokens_details.cached_tokens`、`timings`）。另外：

- 流式：`[DONE]` 之前多一块 `{"object":"chat.completion.chunk","choices":[],"x_friday":{"cache":{…}}}`；
- 不流式：回复里多一个 `x_friday.cache`；
- `cache`：`{seq, how, reused, prefilled}`——用的哪个序列、怎么放的（同一会话 / 接着 / 分叉自序列 N（共用 K 项）/ 新序列）、
  复用了多少、实际预填了多少。

出错：`{"error":{"message","type","code"}}`。HTTP 状态：请求不对 400（超长 `type: exceed_context_size_error`）、
模型找不到 404、**KV 池放不下 / 排队太多 429**（Friday 的请求闸门见到 429 会减并发、等一会儿重试）、正在换模型 503、其它 500。
0.2 起 KV 池不够时新请求先排队（KV 余量放行，llm-design.md §4），只有在算的请求自己把池子撑满了才回 429。

0.2 起对话补全的响应头带 `X-Friday-Parallel: <同时能算几个>`（按显存定的或选的）：Friday 的请求闸门照它定这个本地引擎的并发
（多发的也只是在这里排队，Friday 那边看不出在排队）。
流式已经开始以后出错：发一块 `data: {"error":…}` 再 `[DONE]`。

`/v1/info` 的 `model.loaded.cache`：

```json
{"parallel":8, "sequences":64, "sequences_used":7, "active":2, "queued":0, "requests":42, "forks":11, "dedupe_waits":3,
 "evictions":1, "kv_waits":0, "kv":{"cells":524288, "used":41022, "committed":30211},
 "tokens_reused":182340, "tokens_shared":66012, "tokens_prefilled":20391,
 "tree":{"nodes":12, "items":41022, "logical":203118, "cells":41022}}
```

0.5 起开着投机解码时 `cache` 里多一个 `speculative`（`model.loaded.speculative` 是开没开：`{"type":"mtp","draft_max":3,"draft_path":""}`，
没开时 `{"type":null,"why":"模型没有 MTP 层"}`）：

```json
{"draft_max":3, "drafted":5120, "accepted":3410, "accept_rate":[0.86,0.66,0.51], "expected_tokens":[1,1.86,2.42,2.66],
 "buckets":[{"generating":"1","steps":2200,"best":3,"step_ms":[41.2,44.0,46.1,48.3],"samples":[12,40,120,2028]}],
 "draft_steps":2180, "fallbacks":0, "sync_failures":0, "sync_skipped":0, "draft_resets":0,
 "step_ms":{"steps":2200,"draft":4.1,"verify":38.0,"sync":3.2,"total":47.9}, "separate_model":false}
```

`accept_rate[k]` 是第 k+1 个草稿在前面都对上时也对上的比例（滑动平均），`expected_tokens[n]` 是起草 n 个时期望每步出几个 token；
`buckets` 按「这一步同时在生成的请求数」分档，`step_ms[n]` 是起草 n 个时一步的用时、`best` 是现在挑的长度（0 = 不起草）；
`fallbacks` 是没对上的草稿删不掉、退回检查点重算的次数（应为 0），`draft_resets` 是草稿上下文删不掉改成清空的次数，
`sync_skipped` 是不起草、MTP 也不跟的步数（llm-design.md §6.4）；`step_ms` 是纯生成的步（没有预填、没重试）平均每步起草、
验证（目标模型算这一批）、MTP 跟上、整步各多少毫秒；设了 `FRIDAY_LLM_DRAFT_FIXED`（测试用）时多一个 `fixed`。
每个请求的 `timings` 同 llama-server 多 `draft_n`、`draft_n_accepted`（起草过才有）。

`tree.items` 是树里的项数（共用的只算一次，≈ KV 里真正占的格子），`tree.logical` 是各序列账本加起来（不共用时要占的），
`tree.cells` 同 `items` 但图片块按 KV 格子算。`kv`（0.2）：`cells` 池子多大，`used` 现在占了多少，`committed` 在算的请求占的加上
它们还要的（KV 余量放行按它算）；`kv_waits` 是因为池子不够先排着的请求数。`model.loaded` 另有 `capacity`：按显存定容量时怎么量的。

MoE 模型的 `model.loaded` 另有 `moe_cache`（0.5，专家缓存，llm-design.md §4.4）：

```json
{"mode":"auto", "bytes":2147483648, "planned_bytes":2415919104, "cpu_share":0, "why":"2304 MiB：CUDA0 空闲 15872 MiB、要 12288 + 余量 1024 MiB"}
```

`mode`：`off`（缺省）/ `auto` / `reserve`（给了大小）/ `manual`（`-fit off` 时照给的大小）；`planned_bytes` 是交给 llama 的大小，
`bytes` 是加载后实际占的（llama 按槽位取整、太小的层组不缓存；0 = 没开或 llama 没找到整层在内存里的专家）；`why` 是怎么定的 / 为什么没开。
命中率 llama 只在卸载模型时记进日志（`--verbose`）。
