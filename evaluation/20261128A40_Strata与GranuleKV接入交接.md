# A40：Strata 基线与 GranuleKV 接入交接

更新时间：2026-11-28。本文供在 A40 机器上执行的用户或 AI 阅读。当前只推进 A 阶段：核实 Strata 机制并建立基线；GranuleKV 仅准备源码，尚不接入。

本文目前仅保存在原机器，未提交远端。将本文单独复制到A40，拉取上述两个仓库不会自动得到本文。示例（在A40执行，先确认主机名可访问）：

```bash
mkdir -p "$HOME/llm-inference"
scp 'xhk@g124:/home/xhk/llm-inference/vllm-granulekv/evaluation/20261128A40_Strata与GranuleKV接入交接.md' \
  "$HOME/llm-inference/"
```

## 1. 目标与目前结论

- 最终目标：复现 Strata 的关键机制，在 SGLang 中接入 GranuleKV，再评估同一波 SSD 提交分别送往 GPU/CPU 的 mixed 方案。
- 当前阶段：固定代码与环境，先验证普通生成、GPU 前缀复用、CPU KV 恢复、GPU 辅助搬运和布局转换；调度机制需与论文逐项核实。
- 不把“HiCache 能启动”“DirectLinker 存在”“两次输出相同”写成完整 Strata 复现成功。
- 论文：[Strata: Hierarchical Context Caching for Long Context Language Model Serving](https://arxiv.org/abs/2508.18572)。论文实验基于 SGLang v0.4.5；当前源码是后续版本。本机实验先复现机制和收益趋势，不承诺论文绝对性能。
- Mooncake 不是 A 阶段必需条件。先不部署 Mooncake，也不使用外部 SSD 后端。
- 当前没有经过 A40 验证的完整 Strata runner。本文的安装和服务命令是待执行模板，正式 CPU 命中对照与调度消融入口仍需补齐。

## 2. 已确认的仓库与提交

| 仓库 | 开发分支 | 本次固定 SHA |
| --- | --- | --- |
| [Xhkkji/sglang](https://github.com/Xhkkji/sglang) | `xhk/GranuleKV-sglang-cache-linker` | `cb6dd58fbeca2df1fce2c6ca90c4553aec099f60` |
| [Xhkkji/GranuleKV](https://github.com/Xhkkji/GranuleKV) | `xhk/GranuleKV-sglang-cache-linker` | `1e2eaa2fb583a3ed4f2c41db04ab0506ea68927d` |

两边分支已推送，尚无 SGLang 接入代码。SGLang 原 `xhk/dev` 已改名。GranuleKV 新分支来自纯核心代码 main，GPU_CPU 研究分支不动。

在 A40 的新目录执行，若同名目录已存在，先检查，勿覆盖：

```bash
mkdir -p "$HOME/llm-inference"
cd "$HOME/llm-inference"

git clone --single-branch --branch xhk/GranuleKV-sglang-cache-linker \
  git@github.com:Xhkkji/sglang.git sglang
git clone --single-branch --branch xhk/GranuleKV-sglang-cache-linker \
  --recurse-submodules git@github.com:Xhkkji/GranuleKV.git GranuleKV

git -C sglang remote add upstream https://github.com/sgl-project/sglang.git
git -C sglang status --short --branch
git -C GranuleKV status --short --branch
git -C sglang rev-parse HEAD
git -C GranuleKV rev-parse HEAD
git -C GranuleKV submodule status --recursive
```

本次不使用浅克隆，便于查接口引入历史和固定旧基线。SSH 无权限时使用相应 HTTPS 地址及正常认证，不把 token 写入文档或命令行 URL。

继续前验证 SHA：

```bash
python - <<'PY'
import subprocess
expected = {
    'sglang': 'cb6dd58fbeca2df1fce2c6ca90c4553aec099f60',
    'GranuleKV': '1e2eaa2fb583a3ed4f2c41db04ab0506ea68927d',
}
for repo, sha in expected.items():
    actual = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
    assert actual == sha, (repo, actual, '远端已变化，先核对，勿直接用新提交替代基线')
    print(repo, actual)
PY
```

不要自动更新 upstream/main、merge、reset、commit 或 push。后续改动留在接入分支；不要改 main 或现有 vLLM 性能检查点。

## 3. A40 环境门禁

原 V100 机器已实测 FP16 矩阵运算、锁页内存 H2D/D2H 正常；这不是 A40 或 SGLang kernel 的验证结果。

当前 SGLang `python/pyproject.toml` 声明 Torch 2.13.0、CUDA 13 系列组件、FlashInfer 0.6.18、Transformers 5.12.1。默认内核构建不覆盖 V100 SM70。A40 是 Ampere SM86，可避开主要架构障碍，但仍需核对实际 wheel/JIT 和 Attention 支持。

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,pci.bus_id --format=csv
nvcc --version
free -h
df -h "$HOME/llm-inference" /tmp
python --version
```

- 默认 CUDA 13 路线应使用符合该运行时要求的驱动（通常 R580 或更新，具体以所选组件要求为准），并准备匹配的 nvcc 供 JIT 使用。
- `nvidia-smi` 中 CUDA Version 不是已安装 Toolkit 版本；分别记录驱动、nvcc 和 PyTorch runtime。
- 旧 535 驱动不能直接承载此默认 CUDA 13 路线。不要自行升级宿主驱动、停止他人任务或覆盖已有环境。
- 若机器只能使用 CUDA 12，先阅读固定提交的 `docs/docs/get-started/install.mdx`，核对其 CUDA 12.9 替代组件组合；单独替换 torch 不算兼容完成。
- A40 显存48GB，容量是否足够以实际 profile 为准。先确认空闲 GPU；记录 MPS 状态和是否与其他任务共享。
- 建议至少16GB可用 CPU 内存用于8GB host KV及运行开销，实际还需为模型加载留余量；新环境、编译缓存、模型和数据需预留足够磁盘。

### 独立环境安装模板

仅在驱动和工具链门禁通过后执行。不要修改原 vLLM 环境。

```bash
conda create -n sglang-strata-a40 python=3.11 -y
conda activate sglang-strata-a40
python -m pip install --upgrade pip uv

export STRATA_ROOT="$HOME/llm-inference"
export STRATA_RUN="$STRATA_ROOT/experiments/strata_a40_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$STRATA_RUN"
cd "$STRATA_ROOT/sglang"

# 先检查解析，不改变分支或依赖声明；失败时保存日志并定位。
uv pip install --prerelease=allow --dry-run -e ./python
# dry-run 通过且确认安装目标为当前独立环境后执行：
uv pip install --prerelease=allow -e ./python
uv pip install pytest
python -m pip check
python -m pip freeze > "$STRATA_RUN/pip-freeze.txt"
```

包不可用、冲突或编译失败时保留首次错误，不自动升级源码、不用 `--no-deps` 强行绕过，也不把最新发行版替换成当前源码。安装完记录 `sglang.__file__`，确认使用本地 clone。

### 轻量运行检查

```bash
python - <<'PY'
import torch, sglang
print('sglang:', sglang.__file__)
print('torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available()
print('GPU:', torch.cuda.get_device_name(0), 'CC:', torch.cuda.get_device_capability(0))
print('arch list:', torch.cuda.get_arch_list())
x = torch.randn(256, 256, device='cuda', dtype=torch.float16)
y = x @ x.T
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
h = torch.arange(65536, dtype=torch.float32, pin_memory=True)
d = h.to('cuda', non_blocking=True)
back = torch.empty_like(h, pin_memory=True)
back.copy_(d, non_blocking=True)
torch.cuda.synchronize()
assert torch.equal(h, back)
print('FP16 and pinned-memory roundtrip: PASS')
PY
python -m sglang.launch_server --help > "$STRATA_RUN/server-help.txt"
```

通过后仍需模型生成和 HiCache kernel 实测，不能凭此宣布兼容完成。

## 4. 模型与数据搬运

原机器：`xhk@g124`（以新机器实际可访问的 SSH 主机名为准）。建议在 A40 执行拉取：

```bash
export STRATA_ROOT="$HOME/llm-inference"
export STRATA_SOURCE=xhk@g124
mkdir -p "$STRATA_ROOT/models/Qwen2.5-7B-Instruct"
mkdir -p "$STRATA_ROOT/datasets/tutti/organized/qwen25/full"

rsync -avh --partial --progress \
  "$STRATA_SOURCE:/home/xhk/llm-inference/models/Qwen2.5-7B-Instruct/" \
  "$STRATA_ROOT/models/Qwen2.5-7B-Instruct/"
rsync -avh --partial --progress \
  "$STRATA_SOURCE:/home/xhk/llm-inference/datasets/tutti/organized/qwen25/full/all.jsonl" \
  "$STRATA_ROOT/datasets/tutti/organized/qwen25/full/all.jsonl"
```

不使用 `--delete`，不搬运旧 conda 环境、编译产物或整个 vLLM 工作区。模型目录若有软链接，先确认目标也会被搬运；执行后必须检查四个权重分片、tokenizer和config齐全。原模型分片总计15231271888字节。

数据 SHA256 必须为：

```text
a27cc84ed33822a0535d75261d50df1fa2e6f8d5ef13104296a239f136c9181d
```

```bash
sha256sum "$STRATA_ROOT/datasets/tutti/organized/qwen25/full/all.jsonl"
export STRATA_MODEL="$STRATA_ROOT/models/Qwen2.5-7B-Instruct"
```

如无法访问 g124，可使用 scp/rsync 中转同一份文件。重新下载数据时必须重新记录来源版本和样本映射，不能假定第三方数据的行号与这里一致。

### 数据定义与长度

来源版本（沿用已有 manifest）：LEval `cd34b050269148aed75acbbe4a599873ad0f37e9`，LooGLE `6734382215bea3a63f055ffd7873b2967b6a2477`。

按 JSON 中的 `source_dataset/source_task/source_record_idx` 选择样本，不能按 all.jsonl 文件行号取样。问题按 `source_question_idx` 排序，取前两个不同的 `input`。

| 数据与原记录编号 | 正文 token | 完整 A/B prompt token | 原始公共 token 前缀 |
| --- | ---: | ---: | ---: |
| LEval natural_question，11 | 33402 | 33419 / 33423 | 33408 |
| LooGLE shortdep_cloze，1 | 35267 | 35477 / 35412 | 35273 |
| LEval narrative_qa，19 | 76315 | 76330 / 76337 | 76321 |
| LEval narrative_qa，13 | 191504 | 191525 / 191524 | 191510 |

这些长度来自原机器 Transformers 4.51.3 和本地 tokenizer。在新环境重新分词并比较 token 哈希；Transformers版本变化可能改变处理细节，不能只核对字符数。

原机器完整正文token的参考SHA256如下。算法：`sha256(json.dumps(token_ids, separators=(',', ':')).encode()).hexdigest()`；tokenizer调用使用 `add_special_tokens=False`。完整prompt需另行记录其哈希，不能用正文哈希代替。

| 样本 | 完整正文 token SHA256 |
| --- | --- |
| natural_question 11 | `d2e060329dc1a9bee70ca0ef114ae93adbe9c32475e9672236f34725403f6dcc` |
| shortdep_cloze 1 | `9ae2fdb9b051baa5020828a167183b3de3fa8360b9267a4f0be77bdcb0163f37` |
| narrative_qa 19 | `03ee983490dd27667c54dc01ceb8f7a0c5a79e660d27b7d9dc12862491e21424` |
| narrative_qa 13 | `ad2c07a352b5e7ca067d49976318a2e85e6a3a047678db200a19423d96bf1358` |

- 固定长度负载：正文分词后取前1024/8192/32768 token，不循环填充、不拼接其他文档，尽量通过 `input_ids` 提交，避免 decode/re-encode 改变长度。
- 共享前缀不同问题：构造完整 `Passage / Question / Answer` prompt后分词，再计算最长公共前缀；按实际 page size向下对齐，后缀token原样保留。截取正文后的问题只作系统负载，不计算原QA分数。
- 自然任务：使用完整存储的 `prompt`，保留答案；报告实际长度，不标成精确32K/128K。
- 原 vLLM `real_documents.py` 可参考来源与哈希规则，不能直接复用其16-token切分、CPU容量公式、预测注入或512-token配置。
- manifest至少记录：样本ID、来源版本、问题编号、模型config/tokenizer文件哈希、完整输入token及哈希、截取规则、公共前缀、page size、生成参数、随机种子。
- 本地config为 `max_position_embeddings=32768`、`rope_scaling=null`。精确32K输入再输出64 token已超限，完整自然样本也超限。先跑1K/8K；长上下文另行核对实现和质量，不静默改config或启用缩放。

## 5. 第一轮启动检查

以下参数来自固定源码的参数声明；仍需检查 `server-help.txt` 和启动后的有效配置。第一轮仅单卡、FP16、全量Attention，page size16，最大运行请求2，KV token容量上限20000，context16384，CPU KV8GB。

8GB是命令预算，不保证等于实际分配；记录实际host slot/token/字节。Qwen2.5-7B的FP16完整KV理论约56KiB/token，20000 token约1.07GiB，不含权重和其他运行开销。

### 普通服务 smoke（前台，单独终端）

```bash
cd "$STRATA_ROOT/sglang"
set -o pipefail
python -m sglang.launch_server \
  --model-path "$STRATA_MODEL" \
  --dtype float16 \
  --context-length 16384 \
  --max-total-tokens 20000 \
  --max-running-requests 2 \
  --page-size 16 \
  --mem-fraction-static 0.80 \
  --host 127.0.0.1 --port 30000 \
  2>&1 | tee "$STRATA_RUN/server_plain.log"
```

先不强制Attention后端，检查自动选择的后端与A40兼容；正式各组必须固定相同后端，不允许某组静默换实现。若容量或参数被改写，记录原因后重新确定共同配置。

另一终端检查服务并请求（仅启动 smoke，不是正式样本）：

新终端中如需运行Python或写日志，先激活同一conda环境并设置相同 `STRATA_ROOT`、`STRATA_MODEL`、`STRATA_RUN`；不要为同一次实验重新生成不同的日志目录。

```bash
curl --fail --max-time 10 http://127.0.0.1:30000/health
curl --fail --max-time 120 http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Explain what a KV cache is in one sentence.","sampling_params":{"temperature":0,"max_new_tokens":2,"ignore_eos":true}}'
```

### HiCache smoke

先在原终端正常停止自己启动的服务，再用相同参数重启，增加：

```text
--enable-hierarchical-cache
--hicache-size 8
--hicache-host-memory-mode cache
--hicache-write-policy write_through
--hicache-io-backend kernel
--hicache-mem-layout page_first
```

日志另存 `server_hicache.log`，不要覆盖普通服务日志。不要加 `--enable-hisparse`、Mooncake或任何SSD存储参数。

核对实际选择的I/O kernel及布局。若日志报告JIT失败后使用其他路径，应明确记录；不能把后备实现的结果写成目标kernel性能。

可先运行一个相关单元测试（环境齐全后）：

```bash
python -m pytest -q test/registered/unit/mem_cache/test_unified_cache_linker.py \
  > "$STRATA_RUN/linker_unit.log" 2>&1
```

这是接口生命周期单测，使用fake linker，不验证真实SSD、CPU搬运或模型数值。不要直接启动整个HiCache测试目录，其中部分测试会下载其他大模型或要求额外服务。

## 6. 正式实验入口待完成的部分

执行者先完成代码核对与短测试，再补测试入口，不能跳过以下要求直接跑全矩阵：

1. 1K短输出：独立重算、GPU命中、CPU恢复，对比实际命中长度、KV与logits/token。数值容差须在性能测试前固定，不因失败放宽。
2. CPU恢复样本必须证明GPU中相应前缀已不在、CPU仍有可用副本，并观察实际H2D；不能把重复请求的GPU命中误当CPU恢复。
3. 先核实缓存清理API语义。不能假设 `/flush_cache` 只清GPU；若会清CPU，需要测试侧受控驱逐/准备方法。正式请求运行期间不主动清缓存。
4. 8K固定负载B1/B2，每请求64 token；另跑同文档不同问题及不同文档。客户端同时提交不等于真实同批，记录实际forward大小。
5. 普通复制路径与GPU辅助搬运分别核实实际实现，做相同布局对照；再做布局转换对照。参数名 `direct` 不直接等同于“纯cudaMemcpy基线”，应沿调用链确认。
6. 论文调度核对完成后再加混合prefill/decode和少量RPS测试。单纯LPM或B2完成不代表复现缓存感知调度。

缓存状态分为GPU命中、CPU命中、全未命中。预热/填充单独计时，正式记录TTFT、ITL p50/p95、实际输出数量、请求吞吐、服务完成及排空时间、GPU/CPU峰值、搬运字节与关键路径等待。

数值检查和profiler独立运行，不进入正式性能样本。1K/8K短实验建议预设每样本180秒、无输出进展120秒；模型首次加载/JIT单列，不套用输出进展限制。异常保留首次现场，不临时延长样本或反复全矩阵重跑。

## 7. 后续 GranuleKV 接入边界

A阶段不需要编译/运行GranuleKV，也不触碰SSD设备。后续B阶段再处理：

- `UnifiedCacheLinker`：SGLang统一前缀目录、GPU分配、逐层依赖；GranuleKV实现独立后端，Mooncake保留为对照。
- 当前 `init_cache_linker()` 搜索结果仅见定义与单测调用，正式服务接线尚未确认；不要假设设置Mooncake参数即可走DirectLinker。
- 当前Rust TreeCore明确不支持external linker，接入先使用支持该功能的Python TreeCore。
- GranuleKV `gids_module/granulekv/io.py` 支持注册外部CUDA allocation；daemon/client现有路径则是daemon分配、客户端导入，需要明确选择并核对资源生命周期。
- 地址映射要适配SGLang的K/V缓冲区、页粒度、各层偏移与SSD对齐，不能照抄vLLM布局。
- **工具链问题：** GranuleKV `gids_module/CMakeLists.txt` 当前固定架构70并显式含sm70/sm80编译项。CUDA13不支持编译sm70；简单传 `-DCMAKE_CUDA_ARCHITECTURES=86` 未必覆盖硬编码。后续应审查构建目标适配，或核实独立CUDA12构建方案，不把V100二进制直接复制过来。
- A40机器的NVMe设备、驱动、权限和直通条件尚未验证；A40可运行SGLang不等于可运行GranuleKV SSD直通。不得使用系统盘做写入测试。

源码导航（均为仓库内相对路径）：

| 内容 | 路径 |
| --- | --- |
| SGLang依赖与安装 | `python/pyproject.toml`；`docs/docs/get-started/install.mdx` |
| HiCache设计与配置 | `docs/docs/advanced_features/hicache_design.mdx`；`hicache_best_practices.mdx` |
| Host KV与搬运 | `python/sglang/srt/mem_cache/memory_pool_host.py`；`python/sglang/kernels/ops/kvcache/hicache.py` |
| Linker接口与树侧依赖 | `python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py` |
| Mooncake直接读取参考 | `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` |
| GPU页地址组织 | `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` |
| GranuleKV原生I/O | `gids_module/granulekv/io.py`；`gids_module/include/direct_kv_io.h` |

## 8. 交接后的第一份结果

先返回以下信息即可，不要求一次完成全套实验：

- 两个仓库SHA、分支及工作区状态。
- A40驱动、nvcc、PyTorch runtime、Python依赖清单与GPU占用。
- 模型/数据检查、重新分词与token哈希对照。
- 基础GPU测试、普通生成smoke、HiCache启动及实际kernel选择。
- 首次失败日志或1K CPU恢复门禁证据。
- 论文机制清单：已确认、缺失、未验证分别列出。

代码不自动commit/push，不改主要分支，不覆盖已有环境。测试侧可增加小体积脚本与记录；生产修改应先说明具体缺口，再按接入目标实施。当前阶段不引入稀疏策略，不以fallback掩盖兼容错误。
