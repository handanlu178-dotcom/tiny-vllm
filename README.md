# tiny-vllm · 单机多卡大模型推理引擎

| 组员姓名 | 学号 | 分工 |
|---|---|---|
| 范雨轩 | 241098143 | 单人独立完成。负责请求入口、Engine、Scheduler、KV 与递归状态管理、GPUExecutor、Worker、模型与算子、TP 通信，以及测试和实验报告。 |

## 选题背景

vLLM 是一个开源的大语言模型推理与服务引擎。在线服务中，用户请求陆续到达，每个回答的长度也不同。vLLM 可以在生成过程中把新请求加入批次，并按需为每个请求分配 KV 缓存，让有限的 GPU 显存能够同时服务更多用户，提高推理吞吐量。

为了弄清楚这些机制怎样配合，我从零写了一个简化版 vLLM，用 Qwen3.8-27B 跑通从接收提示词到逐个生成 token 的完整过程。

## 系统设计

固定模型为 **Qwen3.8-27B Dense BF16**，使用纯文本生成路径。其 FFN 为稠密层，64 个解码层中有 16 层全注意力和 48 层线性注意力。前者为历史 token 保存 K/V，后者为每个活跃请求保存卷积历史和递归状态。两类缓存共同决定一批请求能否被接纳。

| 模块 | 职责 |
|---|---|
| Entrypoint、Tokenizer、Engine | 接收文本或 token IDs，跟踪每个请求，返回新增 token、最终文本和结束原因。 |
| Scheduler、KVCacheManager | 查找可复用的前缀，按剩余 prefill token、空闲页和状态槽组批。支持 static batching、continuous batching、chunked prefill 和自动前缀缓存。 |
| GPUExecutor、Worker | 每张 GPU 一个 Worker。所有 TP rank 执行同一轮计划，prefill 和 decode 共用 Worker 与缓存池。 |
| Model、算子后端 | 加载固定权重，手写线性层、归一化、位置编码、门控 FFN、paged attention 和线性注意力状态更新。 |
| TP 通信 | 各 rank 按头、FFN 宽度和词表分片，自行实现双卡 AllReduce 和 AllGather。 |

**自动前缀缓存（prefix cache）。** 多个请求使用相同的系统提示或文档开头时，Scheduler 从最长可用前缀之后继续 prefill。以完整 token 页为匹配单位，缓存键包含模型版本、前序页哈希和本页 token IDs。对这个混合注意力模型，一个可恢复的位置同时需要以下两类数据：

- 16 层全注意力共享前缀的只读 KV 页，通过引用计数保护仍在使用的页。
- 48 层线性注意力在同一 token 边界保存卷积历史和递归状态快照。命中后复制到各请求的私有状态槽，两段不同的后缀可独立更新。

快照间隔取页长的整数倍，并设置独立显存预算。Scheduler 只选择所有 TP rank 都已完成、两类状态都齐全的边界，至少留下最后一个 prompt token 用来计算首个输出的 logits。容量不足时，按最近最少使用顺序淘汰空闲缓存项，再释放失去引用的页和快照。[vLLM 自动前缀缓存](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

**Decode CUDA Graph。** Worker 对常用的纯 decode 批大小预热并捕获 CUDA Graph。重放前把本轮 token IDs、位置、页表和状态槽编号写入固定地址的输入缓冲。混合 prefill/decode 批次和未覆盖的批大小走 eager 路径。TP=2 时两张卡选择相同的执行路径；需要 CPU 协调的自写通信放在图外，两端按相同顺序执行。

**请求抢占与重算。** 活跃请求需要扩页、回收闲置前缀后仍缺少空间时，Scheduler 暂停一个较晚接纳的请求，让较早的请求继续生成。保留被抢占请求的 prompt、已输出 token 和已完成前向的位置；等所有 rank 完成本轮，再归还其私有 KV 页、共享页引用和线性状态槽。恢复时从最近可用的前缀快照开始（无快照则从头开始），分块重算到暂停位置，重建全注意力 KV、卷积历史和递归状态。随后从尚未计算的 token 继续 decode，已发给用户的内容只发送一次。单个请求独占资源仍无法完成时直接返回容量错误，避免反复抢占。

**异步调度。** GPU 执行第 N 轮时，CPU 同时接收新请求、挑选下一轮候选并准备页表等元数据。第 N+1 轮依赖上一轮采样的 token、EOS 或取消结果；Engine 收到完成事件后修正候选并提交给所有 rank。相邻轮次使用独立的元数据缓冲，等上一轮用完再复用，避免提前覆盖图输入或回收仍在使用的状态槽。

## 环境与运行命令

实验使用 Linux、Python 3.12 和 NVIDIA RTX PRO 6000 Blackwell Workstation Edition。PyTorch 2.11 管理张量，Triton 3.6 执行手写算子，safetensors 0.7 加载权重，Transformers 5.6.0 加载模型的分词器。双卡运行时，两张卡各存一半权重，通过 CUDA Runtime 交换计算结果，需要支持双向 P2P 访问。

**环境与权重检查**。将 `MODEL_DIR` 设为模型权重目录。

```bash
jq '.metadata.total_size, (.weight_map | [.[]] | unique | length)' "$MODEL_DIR/model.safetensors.index.json"
jq '.text_config.layer_types | group_by(.) | map({type: .[0], layers: length})' "$MODEL_DIR/config.json"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
nvidia-smi topo -p2p r
```

**自研入口**（从仓库根目录执行）。

```bash
python -m tiny_vllm generate \
  --model "$MODEL_DIR" --tp-size 1 --batching static --max-new-tokens 32 \
  --prompt '解释什么是张量并行。' --prompt '一句话解释 KV cache。'
```

在线服务复用同一个 Engine，启动后可以运行下方的官方压测命令。

```bash
python -m tiny_vllm serve \
  --model "$MODEL_DIR" --tp-size 2 --port 8000
```

默认使用 eager 和同步调度。用 `--cuda-graph`、`--async-scheduling` 开启对应实验，用 `--no-prefix-cache` 关闭自动前缀缓存。用 `--num-pages` 调节 KV 页数，用 `--snapshot-slots` 单独调节快照预算。`GET /stats` 返回输入、复用、重算 token 数、抢占次数和各卡峰值显存（PyTorch 预留显存峰值加本卡 IPC 缓冲区，GiB）。

## 实验设计与结果

三项实验都用同一份 Qwen3.8-27B Dense BF16 权重。单卡运行整个模型。双卡把同一个模型拆到两张卡上，两张卡一起生成每个 token。token 是模型一次生成的文本片段，可能是一个字、一个词，也可能只是一个字的一部分。

### 1. 跑通端到端推理

给模型同一个问题，每一步都选得分最高的 token。用模型自带的对话模板，关闭思考模式后，输入一共是 17 个 token。

单卡运行记录（节选）

```text
输入    一句话解释什么是 KV cache
上限    128
输出    KV Cache 是 Transformer 模型在自回归生成过程中，缓存已处理 token 的 Key 和 Value 向量，以避免重复计算并加速后续 token 生成的优化技术。
结束    生成 39 个 token，最后一个是结束标记 248046（stop）

上限    8
输出    KV Cache 是 Transformer 模型在
结束    生成 8 个 token，达到长度上限（length）
```

第二次输出的 8 个 token 正好是第一次的前 8 个。把同一个问题交给双卡，两次输出也都和单卡逐个一致，包括完整回答最后的结束标记。

### 2. 单卡和双卡推理速度

用 vLLM 0.21.0 的 `vllm bench serve` 发送随机输入。快测每组 **8 条请求，每条生成 32 个 token**，预热后测一次。并发 1 表示收到一个完整回答才发下一条，并发 8 表示同时发出 8 条。

前三个时间列取中位数。首次等待是从发出请求到收到第一个 token 的时间，生成间隔是相邻两个 token 之间的时间，整条耗时包括排队和生成。输出速度是整组生成的 256 个 token 除以整组用时。显存每 0.25 秒采样一次，列出服务进程在每张卡上的最大读数。

| 配置 | 输入 token 数 | 并发 | 首次等待（秒） | 生成间隔（毫秒） | 整条耗时（秒） | 输出速度（token/秒） | 显存（GiB） |
|---|---|---|---|---|---|---|---|
| 单卡 | 128 | 1 | 0.10 | 49.0 | 1.63 | 19.7 | 53.63 |
| 双卡 | 128 | 1 | 0.15 | 62.5 | 2.12 | 14.9 | 27.13、27.13 |
| 单卡 | 128 | 8 | 0.52 | 51.5 | 2.25 | 110.2 | 53.63 |
| 双卡 | 128 | 8 | 0.66 | 60.1 | 2.64 | 93.7 | 27.15、27.15 |
| 单卡 | 512 | 8 | 1.91 | 51.7 | 4.14 | 57.4 | 53.63 |
| 单卡 | 2048 | 1 | 1.77 | 54.8 | 3.48 | 9.1 | 53.63 |
| 单卡 | 2048 | 8 | 8.14 | 183.8 | 13.30 | 17.3 | 53.63 |

**并发能提高总吞吐量。** 单卡、输入 128 个 token 时，并发从 1 增到 8，整组输出速度提高到原来的 5.6 倍，但首次等待的中位数从 0.10 秒增至 0.52 秒。并发保持在 8，输入变长到 2,048 个 token 后，首次等待增至 8.14 秒。

**双卡能减轻单张卡的显存压力。** 输入 128 个 token、并发 8 时，双卡把权重分开存，每张卡占用的显存从 53.63 GiB 降到 27.15 GiB。这组测试中双卡更慢，输出速度从 110.2 降到 93.7 token/秒。

**异步调度的差别很小。** 单卡、输入 128 个 token、并发 8 时，开启异步调度后，输出速度从 110.2 变为 112.3 token/秒。只测了 8 条请求，无法判断这点提升是否稳定。

### 3. 缓存能省多少计算，空间不足时会怎样？

**复用相同的开头。** 单卡同时处理 8 条请求，每条都有相同的 1,024 个 token，后面各接 128 个不同的 token，再生成 32 个 token。每组从空缓存开始。开启前缀缓存后，9,216 个输入 token 中有 6,144 个不用重算，省了三分之二。首次等待的中位数从 4.33 秒降到 2.03 秒，输出速度从 30.1 提高到 64.8 token/秒。

另取两条开头相同、后半段不同的请求。先让缓存存好共同的 1,024 个 token，再分别生成 32 个 token。两条回答彼此不同，各自都和关闭缓存时的输出逐个相同。

**缓存用满后暂停再继续。** 这项用之前已经跑完的一组数据。单卡、并发 8，共 128 条请求，每条输入和输出各 128 个 token。把可用的 KV 缓存从 1,152 页减到 112 页，每页放 16 个 token。

| 可用页数 | 暂停次数 | 恢复时重算的 token 数 | 完成请求 | 输出速度（token/秒） |
|---|---|---|---|---|
| 1,152 | 0 | 0 | 128/128 | 138.6 |
| 112 | 36 | 5,631 | 128/128 | 114.0 |

所有请求都收到了 128 个 token，但只有 94 条回答和缓存充足时完全相同。另一次前缀缓存测试用了 128 条请求，并发 16，每条生成 128 个 token，开关缓存前后有 75 条回答完全相同。

从回答有变化的请求里选出 8 条，一起跑两次，结果逐条一致。把它们分成 3 条、3 条、2 条三批，即使没有抢占，也有 5 条回答发生变化。临时提高归一化计算中求平均值的精度后，这 8 条换分组也得到相同回答。这说明计算精度会影响结果，还不能解释所有差异。

### 复现实验

先启动服务。双卡把 `--tp-size 1` 改为 `--tp-size 2`。实测时为切换实验预留了 4 个快照槽，关闭缓存时不使用它们。直接按下面的命令关闭缓存，显存占用可能略低。

```bash
python -m tiny_vllm serve --model "$MODEL_DIR" --tp-size 1 --port 8000 \
  --max-requests 8 --max-batch-tokens 256 --chunk-size 128 \
  --num-pages 1152 --no-prefix-cache
```

等服务启动后，在另一个终端先发一条无关的请求预热。`bench` 的三个参数依次是每条请求独有的输入长度、并发数和共同开头的长度。没有共同开头时省略第三个参数。双卡只跑前两组。

```bash
curl -s http://127.0.0.1:8000/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"你好","max_tokens":4}'

bench() {
  vllm bench serve --model "$MODEL_DIR" --port 8000 --endpoint /completions \
    --dataset-name random --random-input-len "$1" --max-concurrency "$2" \
    --random-prefix-len "${3:-0}" --random-output-len 32 --num-prompts 8 \
    --seed 0 --temperature 0 --ignore-eos --request-rate inf --ready-check-timeout-sec 0 \
    --percentile-metrics ttft,itl,e2el --metric-percentiles 50,95
}

bench 128 1
bench 128 8
bench 512 8
bench 2048 1
bench 2048 8
```

- 测异步调度时，启动服务加 `--async-scheduling`，运行 `bench 128 8`。
- 测前缀缓存时，先关缓存运行 `bench 128 8 1024`，再把启动参数中的 `--no-prefix-cache` 换成 `--snapshot-interval 1024 --snapshot-slots 4`，重启后重跑。每组从空缓存开始，预热用不同的输入。
- 测抢占时，将请求数和输出长度都改为 128，运行 `bench 128 8`。再将服务的 `--num-pages` 改为 112，重启后重跑。在 `GET /stats` 查看抢占次数和重算量。

## 参考资料

- 分页 KV 和逻辑页表。[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- 逐轮调度。[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- 分块 prefill 与混合批次。[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- 层内张量并行。[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
