# friday-llm 的设计：多并发与基数树前缀共享

## 1. 为什么自己调度

Friday 的请求天然是一棵树：主智能体和同时派出的几个子智能体共用系统提示 + 工具说明（几千 token）；完成核对、预测下一步、
起标题这些旁路请求都是从当前对话分出去的叉；多轮对话每轮都是上一轮的延长。

llama-server（b11541）有多槽位、连续批处理、统一 KV、每个槽位自己的前缀复用、内存里的提示缓存和混合模型的检查点，
但同一段前缀在每个槽位里各算一遍、各存一份，槽位之间不共享。SGLang 的 RadixAttention（2024）和 2026-08 的 Unified Radix Cache
用一棵基数树把所有请求的 KV 串起来：公共前缀只算一次、只存一份。friday-llm 在 llama.cpp 上做同样的事。

内核来自 Friday v1 的进程内运行时 friday-llama（Friday 仓库 `7555bc9^:qt/src/runtime/llama`，当时在 Qwen3.5-9B 上实测过）：
连续批处理的调度器、混合模型的 P / B / E 检查点（`SequenceCache`）、落盘（`StateFile`）、看图（`Media`）；
聊天模板与解析改用 b11541 的 `common_chat_session`。v2.7 在它上面加了基数树（`RadixTree`）和序列的自动分配。

## 2. llama.cpp 的版本

`CMakeLists.txt` 的 `LLM_LLAMA_TAG`（现在 b13132，0.4 起；0.3 是 b12708；0.1–0.2 是 b11541）。照着 server 写的几处（换版本时对一遍）：
`ChatFormat::prepare` ↔ `server-common.cpp` 的 `oaicompat_chat_params_parse` 与 `server-schema.cpp` 的采样字段；
`ChatStream` ↔ `server-task.cpp` 的 `task_result_state::update_chat_msg`、`to_json_oaicompat_chat*`；
`Scheduler` ↔ `server-context.cpp` 的 `update_slots` / `process_token`；`Runtime::load` ↔ `server.cpp` 的 `main` / `load_model`。

b11541 → b12708（0.3，为了 Inkling 2：`inkling2` / Mini 的 `inkling2_loop`，b12406 起支持、b12622 修正确性、11-23 改进工具调用解析）
对过的差别：渲染结果从字符串改成按模板文字 / 用户输入分段的 `common_chat_prompt`（server 照样 `.str()` 拼成一段再分词，这里同它）；
`common_chat_templates_get_caps` 改返回 JSON，多了模板认的思考档 `reasoning_effort_levels` / 会报错的 `reasoning_effort_rejected`
（`reasoning_effort` 的处理照 server 改，另外模板不看 `enable_thinking` 时关思考补 `none`，见 llm-protocol.md §2）；
`common_get_device_memory_data` 收模型路径数组、多一个 `hp_ngl_skip`；采样的 `dry_sequence_breakers` 先去重、最多 64 个；
`response_format` 的 `json_schema` 可以不包一层。`update_chat_msg`、流式输出、`process_token` 没变；`update_slots` 只多了
TTS / 实时语音的槽位，与这里无关。server 的检查点复用改成了 `get_reuse`（循环 / 混合模型按 0 窗口算），这里本来就只在检查点分叉。

Inkling 2 是「混合 + 滑窗」：每层既有短卷积（`shortconv`，固定大小的循环状态）又有注意力，注意力 5 层滑窗（1024）1 层全注意力，
还有按距离的相对位置偏置（新的 `hybrid_iswa_rel` 内存）。`guessMemoryKind` 按 `.shortconv.` 认成 hybrid，`seq_rm` 是 full，
走 §3.3 的检查点分叉；Mini 的 6–18 层循环 3 遍、每遍各有一份 KV 和卷积状态（48 个缓存层），这些都在 llama.cpp 里，调度器不用管。
Mini 是 MoE（128 选 8），按 §「MoE 上下文下限」保 128K：16 GB 的 M1 上 Q2_K_XL 放不下 128K，专家挪到内存后只有 0.7 tok/s。

b12708 → b13132（0.4，为了 Qwen4：12-03 发布的 Qwen4-35B-A3B 架构仍是 `qwen4exp`，但 GGUF 的分词器是新的 `qwen4`——
b12708 加载就报 `unknown pre-tokenizer type: 'qwen4'`；另外解析器认它的紧凑思考 `<think></think>`、`<|im_start|>tool` 角色，
修了空字符串参数，支持没有专家的稠密版）。新架构 `minicpm5_moe`、`raon1`、`hy_v4_flash`、`ergo`、`clef-omni`（打分模型，不能对话）。
对过的差别：`tool_choice` 从枚举变成「模式 + 允许的工具名」（`common_chat_tool_choice`），`common_chat_tool_choice_parse_oaicompat`
收 JSON 和工具列表——可以指定工具（`{"type":"function",…}`、`allowed_tools`），探针缓存的键带上允许的工具名；server 的
`reasoning_effort` 把 `off` 也当关思考（Qwen4 的模板只认 xhigh / high / low / off），带工具时 `response_format` / `json_schema` 回 400，
采样多了 `repetition_penalty` 别名；`mtmd_helper_support_video` 弃用，改 `mtmd_helper_get_capabilities`。媒体标记改成渲染时按
`COMMON_CHAT_MARK_MEDIA` 标出（common 从消息里的 `media_marker` 部件收集标记，这里每个运行时一个标记照样行；Inkling 2 的看图
分段跟着改对了）。`update_chat_msg`、流式输出、`process_token` 没变；server 的 `update_slots` 改了检查点淘汰（这里自己管检查点）、
decode 失败清掉槽位的缓存（这里本来就 `rollback`）。llama.h 只多一行注释，`_WIN32` 段用到的 `common_get_env` 还在，没有新的量化类型；
Qwen4 用的 `llama_memory_hybrid_idx` 只许整条 `seq_cp`，分叉改了（§3.3）。

实测（2026-12-10，16 GB M1，`-c 16384`）：Qwen4-35B-A3B UD-IQ2_XXS（23.4 GB，比内存大）带 mmproj 加载、对话、`reasoning_effort: low`、
关思考（不出思考）、工具调用和回填复用、指定工具（问天气只许调 get_time 就调 get_time）、`off`、两个 400、看图（7395）都对，短回答 8–25 秒，
从前缀分叉的第二个会话 2.4 秒（不分叉 26 秒）。模板报的档是 low / high / xhigh（`off` 不在档里，关思考走 enable_thinking）。
`tool_choice: none` 时工具照样交给模板，Qwen4 会把工具调用写成正文（同 llama-server）。Inkling-2-Mini 回归：对话、工具、复用、
分叉、看图同 0.3；它的专用解析器不管指定工具（llama-server 一样）。Qwen3-4B 全过。

## 3. 基数树

### 3.1 KV 怎么共享

开统一 KV（`kv_unified`）。统一池里一个格子可以同时属于几个序列，`llama_memory_seq_cp(src, dst, p0, p1)` 只给 `[p0, p1)` 的格子
加上 `dst` 这个序列号，不拷数据（`llama-kv-cache.cpp` 的 `seq_cp`，同一个 stream 时只改元数据）。所以：

- 每条缓存着的对话 / 前缀占一个序列号（`--sequences`，最多 255），它的账本是从根到某个节点的一条路径；
- 几条账本的公共前缀，KV 里那段格子同时挂着这几个序列号——只存一份；
- 腾掉一个序列（`seq_rm`）只去掉它的序列号：别的序列还挂着的格子留着，只有它独占的那段真的空出来。

`RadixTree` 是这些账本的索引（纯数据结构，不碰 KV）：节点的边是一段账本项（文本 token 或整个图片块），分叉处才断开；
每个节点记经过它的序列。`match` 找新提示的最长公共前缀和经过那里的序列，`exclusive` 算一个序列独占的尾巴有多长。

### 3.2 排到一个请求时给它挑序列（`Scheduler::place`）

1. **同一会话**（`x_friday.session`）上次用的空闲序列：原地接着用（账本截到公共前缀 / 退回检查点，== v1）。
2. **正在预填的请求里有和它共用得更多的**（同时派出去的几个子智能体）：等那个请求算过分叉点，再从它分叉，不重复算。
   值不值得等按「现在就能分叉拿到多少」算：注意力模型是树上已经匹配到的长度；混合模型只能从检查点分叉，是匹配范围内最近的检查点——
   要等到对方在分叉点**取好检查点**才放行（只看对方预填到哪的话，它离分叉点不到 dedupeMin 项时就不等了，可那时检查点还没取、分不了叉，
   只能整段重算：2026-10-11 实测 Friday 同时派三个子智能体，8.8K 的公共前缀一点没共用上，修好后两个都从第一个分叉，三个请求 5.1 秒 → 1.7 秒）。
3. **整个账本就是这次提示前缀的空闲序列**：原地接着算，什么都不丢。
4. **分叉**：树上的公共前缀 ≥ 64 项时，新序列先 `seq_cp` 那段前缀（零拷贝），只预填剩下的。
5. 都没有：空序列，或者腾掉最久没用的空闲序列（非主会话优先）。

同时在算的请求最多 `--parallel` 个，排队时优先级高的先（`x_friday.priority`），同级先来先走；预填也按这个顺序填批。

### 3.3 混合 / 循环 / 滑窗模型

Qwen3.5 这类线性注意力（Gated DeltaNet）+ 全注意力的混合模型，循环状态是每个序列一份、固定大小、不能回退。
分叉只能在存了检查点的地方：先整条 `seq_cp` 过来（统一 KV 里只给格子添序列号；循环状态这时跟着来源序列的末尾），再像同会话回退那样
用检查点（`llama_state_seq_set_data_ext(PARTIAL_ONLY)`）盖掉循环部分——它先 `seq_rm(dst)` 再分配新的格子，不会改到来源序列——
最后 `seq_rm(dst, 检查点位置, -1)` 删掉检查点之后的注意力 KV（和 StateFile 存盘时的回退同一套）。0.3 之前是只拷检查点之前那段
（`seq_cp(src, dst, 0, pos)`），b13132 的 `llama_memory_hybrid_idx`（Qwen4、Kimi K3.1、GLM-5 Next 的稀疏注意力 + 索引缓存）只许整条拷，
拷一段直接 `GGML_ASSERT`（实测 Qwen4 第二个会话分叉时进程退出），所以改成整条拷再回退；只能拷一段的 PART 型照旧。
检查点放在 v1 实测过的边界：系统提示末尾 P、每轮用户消息之前 B、提示末尾 E；分叉出来的序列共用来源的检查点字节（`StateBlob`，不拷贝）。
这类模型每个序列多占一份循环状态（Qwen3.5-9B 约 50 MiB），所以序列数少（parallel + 4）。滑窗模型（Gemma）同理（PARTIAL_ONLY 存的是窗口）。
这就是 SGLang Unified Radix Cache 里的 MAMBA / SWA 组件：只有检查点处能复用。

### 3.4 KV 池满

`llama_process` 返回 1：先腾空闲序列（只腾自己独占格子的、非主会话、最久没用的优先），再减半批大小重试，
批大小 1 仍放不下就只让一个请求失败（非主会话里 token 最多的，回 429）。

## 4. 按显存定容量与 KV 余量放行（0.2）

### 4.1 为什么不是「显存越大并发越高」

统一 KV 池里，每一步（预填的一块、生成的一个 token）的注意力都要扫到池里最高的已用格子（`llama-kv-cache.cpp` 的 `get_n_kv`
= `used_max_p1`），别的序列的格子只是被遮掉、照样要算。所以同时算的请求越多、缓存越多，每一步越慢。实测：

RTX PRO 6000（96 GB），Qwen3.6-35B-A3B（混合 MoE，NVFP4 的 Q4_K_M GGUF），16 个智能体同时干活、每个 4 轮
（第一轮约 2 万 token 的独有内容，之后每轮补约 3 千、生成 300）：

| 配置 | 用时 | 预填 |
|---|---|---|
| 0.1.2：同时 4 个、序列 8 条、池子 = 训练上下文 262K | 678 秒 | 148 万 |
| 同时 8 个，序列 12 条，池子 262K | 727 秒 | 96 万 |
| 同时 16 个，序列 20 条，池子 262K | 761 秒 | 113 万 |
| 同时 4 个，序列 24 条，池子 60 万 | 481 秒 | 46 万 |
| 同时 8 个，序列 24 条，池子 60 万 | 463 秒 | 46 万 |
| **0.2 自动：同时 8 个，序列 64 条，池子 52 万** | **453 秒** | 46 万 |

独立的单轮请求（各约 7K 提示，生成 256）总生成速度：同时 1 / 4 / 8 / 16 / 32 个，0.1.2 是 56 / 62 / 78 / 79 / 76 tok/s；
同时最多 64 个、池子 1M 时是 57 / 67 / 81 / 53 / 36——过了 8 个反而掉。大头是缓存装得下所有会话（混合模型每条序列一份循环状态，
0.1 只留 parallel + 4 条，16 个会话轮着来，每轮整段重算）。

### 4.2 怎么定（`Capacity`，`Runtime::load` 里量、`planCapacity` 算）

没给 `-c`、开着 fit 时，先用 `common_get_device_memory_data`（no_alloc 加载，不占显存）量三次：训练上下文、上下文多 128K、
序列多 16 条（混合 / 循环 / 滑窗模型才量），得出每张卡放下训练上下文要多少、每个 token / 每条序列各多占多少。
放不下训练上下文的照旧交给 fit 往下压（同 0.1）。放得下时，多出来的显存（减去 `--fit-target`、视觉投影、给生图 / 生视频的预留）
拿六成（和内存共用的显卡四分之一，剩下的留给别的程序和 friday-voice）：

1. 序列：纯注意力模型留 64 条（不占显存）；混合 / 循环模型每条一份循环状态，最多拿四分之一，上限 64 条；
2. KV 池：装得下这些会话，每个按 16K 格算、最多 32 个（52 万格）；
3. 同时几个：池子按每个请求 16K 格能放几个，自动最多 8 个。用户选的（`--parallel`、`FRIDAY_LLM_PARALLEL`）不受这个上限管。

### 4.3 KV 余量放行

池子再大也会满。0.1 是满了再说（先腾空闲序列、再减半批大小，最后让一个请求失败回 429，Friday 减并发重试）。
0.2 放行前先算：在算的请求已经占的格子（基数树上共用的只算一次，`RadixTree::cells`）加上它们还要的
（没预填完的提示 + 给生成留的，`max_tokens` 有就按它、最多 4096），再加这个请求要的（和在算的请求共用的前缀不算），
超过池子的 95% 就和后面的一起排队（按优先级排，不让小请求一直插到前面；没有在算的请求时总放一个）。满了的兜底照旧。

另外试过、实测没有收益而没留下的：空闲缓存设上限（PRO 6000 上不设更快）、排队请求的会话不腾、同优先级最长前缀优先
（同时干活的会话比池子装得下的多时照样来回腾）。

## 5. 以后

- 落盘一层：被腾掉的会话序列按回合边界存到 `<数据目录>/kv/`（v1 的 `StateFile`，已经编进来了），同一会话再来时先读回来；
- 投机解码：b13132 有 `draft-mtp` / `draft-eagle3` / `ngram-*`、DSpark（含 Inkling 2）、DFlash2（含 Inkling-2-Mini），带 MTP 头的模型（Qwen3.5 MTP 版）可以直接用；
  unsloth 的 Qwen4 仓库在 `MTP/` 下另给了 `mtp-*.gguf`、`dflash-*.gguf` 草稿。
