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
Qwen4 用的 `llama_memory_hybrid_idx` 只许整条 `seq_cp`，分叉改了（§3.3）。b13132 还带着试验性的专家缓存
（`llama_context_params.moe_cache_size` / `moe_cache_cpu_share`，`src/llama-moe-cache.cpp`）：放不下显存的 MoE 模型把挪到内存的专家里常用的
按专家放进显存，0.5 接上了但缺省关（§4.4）。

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

### 4.4 放不下的 MoE：专家缓存（0.5，试验，缺省关）

MoE 模型放不下显存时，fit 先把上下文压到 128K（MoE 的下限，见 llm-protocol.md 开头），还不够就**整层**把专家挪到内存
（`blk.N.ffn_*_exps` 放 CPU，注意力和共享专家留在显卡上），这些层的专家由 CPU 算。每个 token 每层只用 128 / 256 个专家里的 8 个、
而且用得很偏（Strata 在 12 GB 卡上实测：按专家挑热的放 17% 进显存，命中 64%；整层放同样多只「命中」约 17%），
所以按专家缓存比按层放划算。b13132 新加的专家缓存（`src/llama-moe-cache.cpp`，`llama_context_params.moe_cache_size` /
`moe_cache_cpu_share`，命令行 `--moe-cache-mib` / `--moe-cache-cpu-share`，标着 EXPERIMENTAL）就是做这个的：

- **放什么**：只缓存「整层专家都在主机内存里、层分在某张显卡上」的层。同一张卡上专家张量布局一样的层分成一组，共用一块显存
  （bank，`n_slots + 1` 个专家大小的槽位）和一个 LRU；预算按各卡空闲显存分、卡内按各组专家的字节数分。一组放不下一个 token
  选中的专家数（`n_expert_used`）就不缓存这组，全都放不下时建上下文失败（llama 抛异常）。
- **换入换出**：每层的「专家 → 槽位」表在主机内存里，调度器把它拷到显卡时走拷贝回调（`llama_moe_cache::copy`）：读回这一层选中的专家
  （每层同步一次）、按「使用频次（半衰期 128 个 token 的衰减计数）取 log2 分 8 级，每级一个 LRU」挑牺牲者（`age / 2^级` 最大的，
  本批要用的不挑），没命中的从内存传进槽位（相邻的合并成一次；内存放不下整个模型时用直接 I/O 读文件、钉住的中转区流水上传，
  mmap 的专家在原地页锁定（后端的 `ggml_backend_register_host_buffer`，最多内存的一半减 4 GiB）加快上传）。缓存满了以后没命中的可以按 `cpu_share` 的比例不传、直接让 CPU 算（只在 CPU 那一路
  不会被卸到显卡的小批次上，即 < `op_offload_min_batch_size`，CUDA / Vulkan / Metal 都是 32）。
- **和批大小**：一个 ubatch ≤ 32 个 token、选中的专家数不超过槽位时才查缓存。更大的批（预填）不查、不换入（免得把生成用的热专家
  挤掉），照旧把用到的专家整块传到显卡算（`op_offload`），只是在缓存里的那些改成卡内拷贝（`sched_copy_experts` → `copy_experts`）。
  friday-llm 的连续批处理里，几个会话同时生成时一步就是几个 token（≤ 32，查缓存）；有请求在预填时，那一步的 ubatch 混着预填的块
  （通常 > 32），那几步的生成照旧整块传 / CPU 算。
- **后端**：要有 GPU / iGPU 类型的设备（CUDA、Vulkan、Metal 都报 GPU）；不支持按张量切分（`-sm tensor`），开了缓存就不开多卡流水并行。
  它的「统一内存」分支只在 iOS（直接 I/O 的中转区用 CPU buffer）。Mac 上 Metal 报 GPU、挪到 CPU 的专家也是主机内存，技术上开得起来，
  但 Apple 芯片的「显存」和内存是同一块：缓存只是把专家多拷一份，还和放不下的那部分模型文件抢页缓存（M1 上实测见下）。

**接入（`Runtime::load` → `prepareMoeCache`，`Capacity::planMoeCache`）**：common 的 fit 不知道这块缓存，而 no_alloc 量出来的缓存记在
「上下文」里——带着缓存大小 fit，fit 会为了腾缓存多挪专家（一个槽位和一个常驻专家一样大，常驻的总是命中，划不来）。所以：

1. 先不带缓存自己跑一遍 fit（`common_fit_apply`，== `common_init_from_params` 里那步），把定好的放法写回 params（fit 只改
   `tensor_split`、覆盖规则（都在 params 自己的数组里）、`n_gpu_layers`、`n_ctx`），关掉 fit；
2. 覆盖规则里没有把 `*_exps` 放到主机内存的（专家都在显卡上）就不开；挪了的话按 fit 之后的参数再 no_alloc 量一次，
   每张卡 `空闲 − 要用的 − fit 的余量（--fit-target、视觉投影、给生图 / 生视频的预留） − 256 MiB`（缓存多出来的查表 / CPU 那一路的
   计算空间、分配器零头）加起来，小于 256 MiB 不开；和内存共用的显卡（Apple 芯片、Jetson、核显）自动时不开；
3. 开缓存时关掉 CPU 的权重重排（`no_extra_bufts`）：x86 上 Q4_K / Q5_K / Q6_K / Q2_K / Q4_0 / IQ4_NL / Q8_0 / MXFP4 挪到 CPU 的专家会被
   重排进 `CPU_REPACK`，那个 buffer 不算主机内存，llama 就认为没有能缓存的层（不报错，只是一层都不缓存）；
4. 带缓存建上下文失败时不带缓存再加载一次（要重新读权重）；加载后用每张卡的上下文减去第 2 步量的，得出缓存实际多大（llama 按槽位取整、
   组太小的不缓存），报在 `/v1/info` 的 `model.loaded.moe_cache`。

开了投机解码时不走这条路：fit 把 MTP / 草稿的上下文和主模型一起算，按主模型量出来的剩余显存不准；0.5 起带 MTP 头、权重放得进
内存加显存的模型缺省就开投机解码（§6），这时要试缓存得加 `--speculative off`。KV 池在 fit 之后不再变（放不下训练上下文时不放大，§4.2），不用另外留增长的余地。

用法：`--moe-cache off|auto|<MiB>`（环境变量 `FRIDAY_LLM_MOE_CACHE`），缺省 `off`。`auto` 只用 fit 剩下的显存——fit 按层挪、留 1 GiB
余量，剩下的通常不到一层专家，缓存很小；`<MiB>` 先把这么多加进 fit 的余量（按各卡空闲显存分），让 fit 多挪几层专家腾出来，再按剩下的
定大小（Strata 那种「专家全放内存、显存全给缓存」相当于给得够大，或 `FRIDAY_LLAMA_ARGS="--cpu-moe"` 加 `auto`）。
`--moe-cache-cpu-share`（`FRIDAY_LLM_MOE_CACHE_CPU_SHARE`）缺省 0（没命中的都传）。`FRIDAY_LLAMA_ARGS` 里的 `--moe-cache-mib` 当成
`<MiB>`。llama 在卸载模型时把命中率记进日志（`llama_moe_cache: ubatch <= 8: hits = …, hit rate = …`，`--verbose` 才看得到）。

**为什么缺省关**：还没在独立显卡上实测（2026-12-10 手边能用的那台是 RTX 2060 6 GB、磁盘放不下模型，用户定了先不测）。
要定缺省值得在 CUDA / Vulkan 卡上比：`off`（现在的整层挪、CPU 重排开着）、`auto`、`<MiB>` 2 / 4 / 8 GiB、`--cpu-moe` + `auto`，
各自单会话生成、长提示预填、同时 4 个会话的 tok/s，再看 `cpu_share` 0 / 0.25 / 0.5；模型用 Qwen3.6-35B-A3B 或 Qwen4-35B-A3B
（16 GB 卡上要挪专家）。值得注意的是 `off` 和其他几档的差别里混着「CPU 重排关了」，CPU 算专家那部分会慢一些，所以还要比一档
`off` + `--no-repack`。

M1 上的结果（16 GB，Metal，Inkling-2-Mini UD-Q2_K_XL 约 18 GB，`FRIDAY_LLAMA_ARGS="-c 16384 --cpu-moe"`，2026-12-10）：

| | 单会话生成 | 预填 | 2 个会话合计 | 加载 |
|---|---|---|---|---|
| 不开缓存 | 0.63 tok/s | 10.9 tok/s | 0.27 tok/s | 58 s |
| `--moe-cache 1024`（实际 1217 MiB） | 0.40 | 8.8 | 0.11 | 169 s |

命中率 ubatch ≤ 8 是 41%、> 8 是 9%，一共往「显存」传了 155 GiB——统一内存上这只是把专家从一处内存拷到另一处，还占掉了本来给页缓存
放模型文件的内存，所以自动时不开。开着缓存的输出正常（温度 0 问同一个问题，思考的文字通顺）。（对照：不加 `--cpu-moe`、128K 上下文的缺省 fit 是 1.8 / 19 / 1.1。）同一台上另有模型在跑时，
带 1 GiB 缓存的那次 Metal 直接报内存不够（`kIOGPUCommandBufferCallbackErrorOutOfMemory`），请求回 500——在 Mac 上手动给大小要留够内存。

## 5. 以后

- 落盘一层：被腾掉的会话序列按回合边界存到 `<数据目录>/kv/`（v1 的 `StateFile`，已经编进来了），同一会话再来时先读回来；
- 投机解码：0.5 做了 MTP（§6）。b13132 另有 `draft-eagle3`、`ngram-*`、DSpark（含 Inkling 2）、DFlash2（含 Inkling-2-Mini，
  unsloth 的 Qwen4 仓库 `MTP/` 下也有 `dflash-*.gguf`）：草稿器换一个实现，验证 / 回退 / 挑长度照 §6 用。

## 6. 投机解码（MTP，0.5）

### 6.1 什么时候开

`--speculative auto`（缺省）时，模型自带 MTP 层（GGUF 的 `<架构>.nextn_predict_layers` > 0，unsloth 的 Qwen4 每个量化档都带）
或旁边有 MTP 草稿文件（`MTP/mtp-*.gguf`，`x_friday.draft_path`，llm-protocol.md §2）就开，`--draft-max`（缺省 3）是每步最多起草几个。
再要满足几条，不满足就不开（加载日志和 `/v1/info` 的 `model.loaded.speculative.why` 写原因）：

- 权重（模型文件 + 草稿文件）不超过系统内存 + 独立显卡显存的 85%（Apple 芯片、核显不另加显存；`weightsExceedMemory`）。
  放不下时每步都要从硬盘读专家 / 层，验证几个 token 就要多读几批（实测每多一个多 50 ms，只有代码这种好猜的划算，§6.6），
  挑长度多半挑 0，开着还要白花预热、试探，MTP 层也多占内存、挤掉主模型的页缓存。`--speculative on` 不管这条（测试用）；

- 没对上的草稿删得掉：纯注意力（`seq_rm` 是 PART）随便删；混合 / 循环模型（RS）要 llama 的 `n_rs_seq` ≥ 草稿数（§6.3）；
  滑窗 / 其它 FULL 型删不掉，不开；
- 草稿上下文是一个 MTP 头、不和主模型共用 KV（`llama_get_ctx_other` 为空）：Qwen3.5 / Qwen3-Next / Qwen4 / Ling 3 都是。
  共用 KV 的（Gemma 4 的 MTP）和多头链式的（Step 3.5）要另做，现在不开。

只认 MTP：`FRIDAY_LLAMA_ARGS` 里的 `--spec-type`、`-md` 不认（`--spec-draft-p-min` 照用，缺省 0 = 只要是 top-1 就起草）。

### 6.2 一步怎么走（`Scheduler::buildBatch` / `afterDecode`，照 server-context.cpp 的投机解码与 common/speculative.cpp 的 draft-mtp）

1. **起草**（组批之前，`draftAll`）：`DraftPolicy` 按这一步生成中的请求数挑长度 n（§6.4）。每个生成中的请求一个任务：
   上一步采样出来的 token（还没进 KV）放在它的位置上，配上目标模型在前一个位置的隐藏状态，进 MTP 头；取 top-10 里最大的那个，
   概率低于 `p_min` 就停，否则拿它 + MTP 自己输出的隐藏状态接着猜，最多 n 个（`max_tokens` 剩下的、单序列上限也算上）。
   所有请求的同一步放在一个批里（`Speculator::draft`）。起草完把草稿上下文里草稿那段删掉。
2. **验证**：[上一步采样的, 草稿 1..n] 和预填放进同一批（每项都要 logits），一次 `llama_process`。账本只记上一步采样的那个，
   草稿不进账本。
3. **MTP 跟上**（`syncDraft`）：这一批算完，整批 token 配上目标模型的隐藏状态（错开一个位置，每个序列的第一个配上一批留下的）
   喂给草稿上下文（`common_speculative_process`），MTP 头自己的 KV 和目标模型对齐。被拒的草稿也会喂进去，下面回退时一起删。
   不起草（也不快要试）的步不跟（§6.4），这一批涉及的序列在草稿上下文里清空——位置要连续，空的序列从哪接着都行。
4. **采样**（`verify`）：从第 0 项起用请求自己的采样器采样，和下一个草稿一样就接着采下一项，不一样或 EOG 就停；采出来的逐个交给
   `processToken`（停止词、`max_tokens`、单序列上限照不开时那样一个一个判）。采样器调用的次数、顺序、每次看的 logits 的位置
   和不开时一样（贪心、带温度固定种子都一样），所以出的字一样；起草的接受率只影响快慢。
   一样指的是算法上：logits 在浮点上不逐位相同——验证的批一次算 1 + n 个 token（矩阵乘走 mul_mm 不走 mul_mv，DeltaNet 分块算），
   混合模型开了回退以后 DeltaNet 走 `build_recurrent_attn_replay`（先重放留着的几个 token，不起草的步也走这条）。贪心时两个候选
   几乎一样大的地方偶尔会选到另一个，之后就不一样了；不开投机解码时也有这种事（同一个请求旁边有别的请求一起算、前面跑过别的请求
   预填分段不同），llama-server 一样。实测见 §6.6。
5. **回退**：对上的草稿追加进账本（只追加，不改「代」，基数树只接新的那段），`seq_rm(序列, 下一个位置, -1)` 删掉没对上的 KV
   （目标 + 草稿上下文，`MirroredMemory`），最后采出来的那个 token 下一步才进批（同不开时）；MTP 记下的隐藏状态改成最后留下的那个位置的。

删不掉（不该有）时退回不晚于账本的检查点、把缺的那段 + 刚采出来的 token 当提示重新预填（`replayAfterRejectFailure`，出的字不变，
`fallbacks` 计数）。这一步被取消、出错的请求草稿直接删（`dropDrafts`）。

### 6.3 混合模型怎么回退（rs_replay）

Qwen3.5 / Qwen4 的 Gated DeltaNet 循环状态不能回退（§3.3）。llama b13132 的做法（同 Strata）：上下文开 `n_rs_seq` = 草稿上限时，
每个序列的循环状态旁边多存最后一个 ubatch 的投影输入（`rs_pend`），`seq_rm` 只删最后几个时从批开始前的状态把留下的那几个重放一遍
（几个 token 的 DeltaNet 更新，很便宜）。限制：一步只能回退一次、最多 `n_rs_seq` 个，所以每步的草稿 ≤ `--draft-max` = `n_rs_seq`；
序列的格子被别的序列共用时也删不掉（分叉出来、还没算过新 token 的序列——那一步不会有草稿，`seq_cp` 之后先预填）。
开了 `n_rs_seq` 循环状态多存一块，状态文件格式和不开时不通用：存档头里的记忆类型带 `+rs3`（`SequenceHost::memoryKind`），
不一样的不读。检查点（PARTIAL_ONLY）照旧，分叉照 §3.3。

草稿上下文是 MTP 头自己的 KV（Qwen3.5 / Qwen3-Next / Ling 3 是普通 KV；Qwen4 是 `llama_memory_hybrid_idx`，循环部分没有层）。
目标上下文的序列增删拷贝经 `MirroredMemory` 同步过去：分叉在草稿上下文里也是整条 `seq_cp` 再删尾巴（hybrid_idx 不许只拷一段）；
整条拷过之后两条序列共用循环 cell，只删一条的尾巴会失败，先 PARTIAL_ONLY 取出再放回让它单独占一个 cell 再删，还不行就清空这条
（只影响接受率，`draft_resets` 计数）。目标上下文的工作序列（存状态文件用）不同步；读状态文件、看图（图片块 MTP 跟不上）之后清空
这条序列的草稿 KV，接着的 token 照样补上。

### 6.4 草稿多长（`DraftPolicy`）

期望每步出 E(n) = 1 + Σ_{k≤n} Π_{j≤k} a[j] 个 token（a[k]：第 k 个草稿在前面都对上时也对上的比例，滑动平均），每步用时 T(n)
按「这一步生成中的请求数」分档（1、2、3–4、5–8、9+）、每档每个长度一个滑动平均（起草 + 验证 + MTP 跟上 + 采样，只记没有预填、
没重试的步）。挑 E(n) / T(n) 最大的 n，0 = 不起草：

- 每档先逐级量：0 和 1 轮着各量 3 步（刚加载完页缓存是冷的，头几步慢好几倍，一个长度连着量会让它吃亏），量完的里头最长的
  那个最好时再量下一个长度（起草 1 个都不划算时多起草几个基本也不划算，专家在 CPU 上的 M1 起草 3 个一步要 1.5 秒，量一遍要好几秒）；
- 之后每 16 步试一下当前最好的相邻长度（左右轮着），接受率和用时会变（换了话题、别的程序占了内存、并发变了）；
- 不起草时 MTP 也不跟（`wantsSync`），隔一段试一次 1，试之前 8 步先跟上（MTP 的输入有目标模型的隐藏状态，带着整段上下文，
  自己的 KV 只差前面那段，接受率差不多）。间隔从 32 步起，试一次没变好就翻倍，最多 1024 步（跟上一次要一两百毫秒时，每 32 步跟 9 步
  反而占掉三成）；试的那步单看就比不起草划算（别的程序退出、内存宽了）时下一步接着试，几步就挑回来、挑回来了间隔才退回 32
  （一步的用时抖得厉害，偶尔一步快就退回 32 的话又成了老跟着；实测出过）。
  T(0) 记的是不跟的用时（跟着的步扣掉跟上那段）；
- KV 池紧（批大小减过）时这一步不起草。

不跟这一条是实测出来的：MoE 的专家在 CPU 上时（显存放不下，fit 把专家挪到内存），MTP 那一层的专家也在 CPU 上，而且 Q4_K 的
专家会被重新打包（`CPU_REPACK`，从文件映射拷成匿名内存）。16 GB 的 M1 内存紧，这 432 MB 匿名内存被压缩 / 换出，每步跟上要
150 ms 以上（`--no-repack` 时 31 ms），比目标模型一个 token（约 115 ms）还贵；一直跟着的话开了比不开慢一半多。

批大了以后验证不再白送（GPU 上批 1 和批 4 几乎一样快，批 32 和批 128 不一样），所以分档；专家要从 SSD 读的 MoE（16 GB 的 M1 跑
23 GB 的 Qwen4），验证 4 个 token 要读的专家是 1 个的好几倍，见 §6.6 实测。

### 6.5 其它

- `FRIDAY_LLM_DRAFT_FIXED=n`（测试用）每步固定起草 n 个，0 = 一直不起草也不跟；`cache.speculative.step_ms` 给纯生成的步平均每步
  起草、验证（目标模型算批）、跟上、整步各多少毫秒，`sync_skipped` 是不跟的步数；
- 输出行：`n_outputs_max` = min(n_batch, max(序列数, 同时几个 × (1 + 草稿上限)))，`n_outputs_max_per_seq` = 1 + 草稿上限
  （== server_output_limits）；
- 单独的草稿文件（`-md`）时主模型自带的 MTP 层照样加载（mmap，没用到的不进内存），草稿文件的权重另占；按显存定容量没算草稿上下文的
  KV（只有一层，在 1 GiB 余量里）；
- `/v1/info` 的 `cache.speculative`、每个请求 `timings` 的 `draft_n` / `draft_n_accepted`，见 llm-protocol.md §3；
- 单测 `tests/test_speculative.cpp`：挑长度（轮着逐级预热、挑最快的、验证贵时不起草但隔一段试、试的间隔翻倍和偶尔一步快不退、
  只在快要试时跟 MTP、变了跟着变、分档各挑各的）、
  `MirroredMemory`（跟着目标上下文、工作序列不同步、目标删不掉不动草稿、共用 cell 先让它单独占）。

### 6.6 实测

16 GB M1、Qwen4-35B-A3B UD-IQ2_XXS（23.4 GB，模型自带 MTP 层；fit 把专家放内存、每步从 SSD 读一部分）、`-c 16384`、同时 2 个、
温度 0、每个最多 160 token。`spec_bench.py`（scratchpad）：单个（代码 / 散文 / 列表）、同会话两轮、两个会话分叉、三个并发、
带温度固定种子，开 / 关各起一次服务。这台机器上不同时间起的服务之间快慢差两成（页缓存的状态），开关对比要交替着跑。

| 每步起草（`FRIDAY_LLM_DRAFT_FIXED`） | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 一步验证（目标模型算这一批）ms | 104 | 165 | 201 | 253 |
| 一步总共（起草 + 验证 + MTP 跟上 + 采样）ms | 105 | 268 | 365 | 496 |
| 平均每步出 token | 1 | 1.75 | 2.37 | 2.63 |
| 每 token ms | 105 | 153 | 154 | 188 |
| 代码 / 散文 / 列表 比不开 | — | ×1.25 / ×0.58 / ×0.77 | ×1.27 / ×0.57 / ×0.72 | ×1.21 / ×0.43 / ×0.62 |

- 专家在 CPU 上时验证不白送：每多验证一个 token 多约 50 ms（每个 token 走不同的专家），接受率代码 87%、列表 100%、散文 55%，
  只有代码这种好猜的划算；MTP 跟上一步 40–75 ms（MTP 层的专家也在 CPU 上），起草一个 50 ms。
- 只加载、一个也不起草（固定 0）和不开比不出差别：交替跑两轮，单个四题合计 不开 9.92 / 8.84 tok/s、固定 0 6.09 / 7.99、
  挑长度（那时还没有内存那条）6.65 / 7.25，可配置完全一样的两次（auto 被内存那条关掉 / off）也是 6.85 / 9.75——这台机器上起服务
  之间的抖动比它大。挑长度在不起草时几乎不花（`sync_skipped` 982 / 1014 步），花在每档的预热（起草 1 个量 3 步，一个请求一步
  0.6 s、两个请求一起一步 2 s）和试探上。这台机器上起草不划算（上表），所以加了 §6.1 的内存那条，auto 不开。
- 内存装不下时挑长度也量不准：`--speculative on` 跑单个四题 ×0.33–0.79（出的字 4 / 4 一样）——一直起草时 MTP 层的专家和主模型的
  专家抢页缓存，连不起草的步也被拖到 300 ms（平时 105），挑长度以为起草 1 个（291 ms）划算，一直在这个状态里出不来。
- MTP 层 Q4_K 的专家被 CPU 后端重新打包（`CPU_REPACK`，从文件映射拷成匿名内存，432 MB），内存紧时被压缩 / 换出，一直跟着时
  每步跟上 150 ms，`--no-repack` 时 31 ms；不开投机解码时 `--no-repack` 也快 10–35%（主模型里也有被重新打包的），没改缺省。
- 出的字（12 题，贪心为主）：开 / 关 11 / 12 一样（另一轮 10 / 12），不一样的是并发那题（第 25 字）、带种子那题；但关 / 关两次之间
  并发那题也在第 109 字分开（三个请求谁和谁一起算看时机），同一个请求单独算两次一样、旁边有别的请求一起算在第 123 字分开；
  带种子那题前面跑过别的请求和单独跑在第 12 字就分开，单独跑时只加载 MTP 不起草也在第 64 字分开（§6.2 的 replay 算子）。
  同会话复用、分叉（第二个会话共用 448 项）、并发、工具调用都对（`llm_e2e.py` 开着投机解码全过），`fallbacks`、`sync_failures`、
  `draft_resets` 一直是 0。
- 显存放得下专家的机器（验证几乎白送，挑长度会挑长的）本机没有，没量；unsloth 说 B200 上单独的 Q8_0 MTP 文件 1.63 倍。
