# Friday.Powers

Friday 的**按需能力**（Powers）。

Friday 主程序只接在线模型、保持小巧；要用到本机 GPU 的重能力（实时语音识别、流式语音合成……）做成一个个独立的 Power，
放在这个仓库里，由 Friday **按需下载、启动，随时热加载 / 卸载**，不打进主程序。

## 一个 Power 是什么

- 一个目录 `<id>/`：清单 `power.json` + C++ 代码，每个平台编成**一个可执行文件**（推理库静态链接进去，不带 Python、不装运行库）。
- 运行起来是一个本地服务（独立进程）：Friday 用 `serve --port 0 --parent-stdin` 拉起，从 stdout 读到地址，
  Friday 退出它就跟着退出；换版本就是停掉旧进程、换文件、再拉起。
- 通过 HTTP / WebSocket 提供能力：一次性的（听录音、说话，OpenAI 兼容接口）和实时的（边说边识别、边写边读）。
- 模型不打进包里：清单里列出各平台要的模型（ModelScope 地址、sha256），Friday 第一次用时下载。
- 发布：推 `<id>-vX.Y.Z` 标签由 GitHub Actions 编各平台、发 Release；`index` Release 里的 `index.json`
  列出所有 Power、各平台下载地址和校验值，Friday 从这里取。

规范见 [docs/power-spec.md](docs/power-spec.md)。

## 第一个 Power：`voice`（本地实时语音）

- **实时听写**：SenseVoice-Small + FSMN-VAD。边说边出字幕，一句说完马上给出带标点的定稿（RTX 5080 上一句约 40 毫秒）。
- **边写边读**：CosyVoice3（[cosyvoice.cpp](https://github.com/Lourdle/cosyvoice.cpp)）。大模型边出字，服务端攒够一句就合成、
  音频边出边发，随时可以打断（5080 上实时率约 0.22，第一块音频约 250 毫秒）。
- **声纹**（v0.2）：CAM++（CosyVoice 自带的 campplus.onnx，ggml 上跑，权重直接读 ONNX，和 onnxruntime 结果一致）。实时听写的每句话带上
  说话人特征，Friday 的语音模式据此只听登记过的人：旁边的人说话不交给助手、也不打断它（5080 上一句约 10 毫秒）。
- **中英混说**（v0.3）：一句说完后再交给 Whisper large-v3-turbo（[whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.5，同一份 ggml）
  出定稿，和 SenseVoice 的对齐合起来：中文用 SenseVoice 的、英文词用 Whisper 的（「C亏欠」→「Secret Chat」），客户端给的热词
  （项目名之类）交给 Whisper（5080 上一句多花约 0.05 秒，M1 上约 1 秒）。Windows、Mac、Linux x64、Jetson Orin 的包带它，ARM64 Vulkan 不带。
- **自己的音色**（v0.5）：一段 8～15 秒的录音克隆出这个人的声音（CosyVoice3 零样本：语音分词器 int8 + CAM++ 跑在 ONNX Runtime 上，
  M1 上一次约 2 秒；没给底稿就自己听写），或者导入别处克隆好的音色文件（.gguf）；存在模型目录的 `user-voices/`，热生效。
  ONNX Runtime 是动态库，放在可执行文件旁边（所以 v0.5 起包里不再只有一个 exe）。
- **自适应分块**（v0.5.1）：边写边读每块多少个语音 token，按客户端手里还剩多少没放、这台机器这个音色每块要多久（边念边学）来挑——
  第一块小（第一声早），之后用大块（总速度快）。慢显卡上原来固定 28 个一块跟不上实时（RTX 2060 + Vulkan + 克隆音色 1.3 倍速实时率 1.6，
  说一截停一下；84 个一块 0.76），`segment_end` 多报每块大小和估的断档，见 docs/voice-protocol.md「分块」。
- **DiT 缓存**（v0.5.2）：flow 的每个扩散步留一份 KV 缓存，再加上音色提示的前缀（给 cosyvoice.cpp 打的补丁，`voice/patches/`，配置时自动打），
  块与块之间、段与段之间不再把音色的提示和前面念过的重算。M1 + Metal 上合成快一倍多（gentle-female 1.3 倍速实时率 3.2 → 1.4，第一块 7 → 3.6 秒）；
  多占约 1.4 GB 显存（放不下就少开或不开）。合成步数可选（`--diffusion-steps`，Friday 的「设置 › 能力」里「标准 10 步 / 快 5 步」）：
  M1 上 5 步实时率 1.1。见 docs/voice-protocol.md「flow 的 DiT 缓存和合成步数」。
- 用在 Friday 的：桌面端语音模式、助手的 SChat 通话、会议 / 听课的连续听写 + 逐句分析。

| 平台 | 加速 | 说明 |
|---|---|---|
| `windows-x64-vulkan` | Vulkan | 单个 exe（约 49 MB），NVIDIA / AMD / Intel 都能用；默认 |
| `windows-x64-cuda13` | CUDA 13 | cuBLAS 在共用的运行库 `cuda13` 里（约 380 MB，各 Power 的 CUDA 版共用一份，见 docs/power-spec.md §1.1）；RTX 5080 上 Vulkan 反而更快，留作备选 |
| `macos-arm64-metal` | Metal | Apple 芯片的 Mac |
| `linux-x64-vulkan` | Vulkan | x64 Linux（glibc 2.35 起，同 Friday 的 Linux x64 包）；NVIDIA / AMD / Intel 都能用；默认 |
| `linux-x64-cuda` | CUDA 13 | x64 Linux + NVIDIA；cudart、cuBLAS 静态链接，留作备选 |
| `linux-arm64-jetson-orin` | CUDA（L4T） | JetPack 6.x；CUDA 运行库和 cuBLAS 静态链接 |
| `linux-arm64-vulkan` | Vulkan | 高通 Adreno 等 ARM64 板子（如 Arduino VENTUNO Q），要 ARMv8.2 |

接口和协议见 [docs/voice-protocol.md](docs/voice-protocol.md)。本机开发：

```
pwsh voice/scripts/build-windows.ps1 -Backend cuda      # 或 vulkan / cpu
voice/build-cuda/bin/friday-voice serve --models <模型目录> --port 0
python voice/tools/stream_test.py --url ws://127.0.0.1:端口/v1/realtime/transcribe 一段.wav
python voice/tools/speak_test.py  --url ws://127.0.0.1:端口/v1/realtime/speak "要念的文字"
```

## 第二个 Power：`llm`（本地大模型，v2.7）

- llama.cpp（0.4 起 b13132，支持 Qwen4；0.3 是 b12708，支持 Inkling 2；之前 b11541）+ 自己的调度器：连续批处理，同时算好几个请求（`--parallel`；0.2 起缺省按显存定，最多 8 个，
  也可以在 Friday 的「设置 › 能力」里选）；0.2 起按显存多缓存会话、放大 KV 池，池子不够时新请求先排队（KV 余量放行），
  见 [docs/llm-design.md](docs/llm-design.md) §4；
- **基数树前缀共享**：所有序列的账本建成一棵基数树，统一 KV 池里共用前缀的格子只存一份（`llama_memory_seq_cp` 只改元数据）。
  主智能体和同时派出的子智能体共用系统提示与工具说明、旁路请求（完成核对、预测下一步）从主对话分叉，都只算自己那段；
  同时到的几个同前缀请求只算一次（后来的等先来的算过分叉点）。混合模型（Qwen3.5 的线性注意力）在检查点处分叉。
  设计见 [docs/llm-design.md](docs/llm-design.md)，接口见 [docs/llm-protocol.md](docs/llm-protocol.md)。
- 模型不打进包：Friday 的模型库从魔搭 / Hugging Face 下 GGUF，请求里告诉它用哪个文件；同一时间加载一个，换模型时等在途请求结束。
- 实测（RTX 5080，Qwen3.5-0.8B / Qwen3-1.7B，1 万 token 的系统提示 + 工具说明）：主智能体 + 同时 4–6 个子智能体 + 2 个旁路请求，
  预填量省下 87–91%，KV 实际占用是不共享时的 13–15%。

```
pwsh llm/scripts/build-windows.ps1 -Backend cuda        # 或 vulkan
llm/build-cuda/bin/friday-llm serve --models <模型库目录> --port 0
python llm/tools/concurrency_test.py --url http://127.0.0.1:端口 --model 组织/仓库:量化档
```

## 第三个 Power：`diffusion`（本地生图 / 生视频，v2.7）

- stable-diffusion.cpp（master-951，带它自己那份 ggml）：生图（Z-Image-Turbo、FLUX.2 klein、Qwen-Image）、按参考图改图、生视频（Wan2.2 TI2V 5B，WebM）；
- 一个模型要的配套文件（VAE、文本编码器）由清单里的**模型家族**（`families`）说明：Friday 的模型库据此认仓库、一起下载；
- 任务异步（`/v1/jobs`，进度、取消），也有 OpenAI 兼容的同步生图；空闲 10 分钟释放模型、腾显存给大模型。
- 实测（RTX 5080）：Z-Image-Turbo 768×768 一张 5.5 秒；Wan2.2 TI2V 5B 832×480 17 帧约 65 秒。接口见 [docs/diffusion-protocol.md](docs/diffusion-protocol.md)。

```
pwsh diffusion/scripts/build-windows.ps1 -Backend cuda   # 或 vulkan
diffusion/build-cuda/bin/friday-diffusion serve --port 0
```
