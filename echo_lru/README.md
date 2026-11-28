# echo_lru

面向昇腾解码的 KV 缓存规划算子。输入是 indexer 选出的 TopK token 索引；算子在每个请求的驻留缓存池（LRU）里查出各 token 的槽位，输出去重后的待搬入清单，并原地更新池状态。框架拿到输出后即可调度 KV 搬运。

## 为什么需要这个算子

稀疏注意力每步只使用 TopK 个 KV。KV 驻留在设备外时，每一步、每一层都要先把选中的 KV 搬上设备，于是需要一个确定的答案：哪些 token 要搬、放到哪个槽、哪些旧槽让位。这个答案由每个请求的 LRU 池决定，必须与 KV 的真实驻留位置逐槽一致。

规划本身处在 decode 的关键路径上，所以有两个要求：延迟低；能和上游 indexer 在同一条流上零拷贝衔接。

设计上沿用 [Echo（OSDI'26）](https://www.usenix.org/conference/osdi26/presentation/liu-guangda) 的思路：把 KV offload 的管理面做成独立的阶段，为之后用其他计算掩藏它留出空间。本目录据此给出两条路径，外加一个对输入没有排序要求的回退版本。

## 三种变体

| 目录 | 定位 | TopK 输入 | 每次调用的 kernel | 容量（槽 / 请求） | 位置数 P |
|---|---|---|---|---|---|
| [`plan/`](plan/INTEGRATION.md) | 当前主要交付版本 | 每行有效前缀升序 | 分片形态：prepare、commit；其余形态：k1、k2。都在调用流上 | 1–16384 | 分片形态 1–4；其余 1–8 |
| [`plan_deferred/`](plan_deferred/INTEGRATION.md) | 储备版本，为后续掩藏准备 | 每行有效前缀升序 | 分片形态：prepare、commit；其余形态：k1、k2′ 在调用流上，k3 默认在侧流 | 1–8192 | 分片形态 1–4；其余 1、2、4 |
| [`plan_unordered/`](plan_unordered/INTEGRATION.md) | 回退保证 | 任意顺序 | k1、k2，依次在调用流上 | 1–8192 | 实测 1–4 |

P = MTP + 1，是一个请求在一步内预测的位置数；同一请求的所有位置共用一个池。实测均取 topk = 2048、容量 = P × 2048。“分片形态”指满足这几个条件的调用：topk = 2048、请求数不超过 32、P 不超过 4、容量 2048–8192、没有启用投机后缀作废。

三个变体注册的是同一个 torch 算子名，一个进程只能加载其中一个。

## 工作原理

`plan` 和 `plan_deferred` 各有两条执行路径，宿主侧根据张量形状自动选择，接口不变。

### 分片查找路径（分片形态）

生产形状走这条路，一次调用是同一条流上的两个 kernel（`echo_lru_decode_tiles.h`）：

1. **prepare，并行查表。** 每个请求的 P × K 个查询按位置切成若干连续区间，分给多个 AIV 同时查表。每个分片把查到的 (token, 原位置, 槽位) 打包成定长记录，顺序写进 GM 工作区。分片数是设备 AIV 数除以请求数：64 AIV 的卡上，batch 32 时每个请求 2 个 AIV，batch 8 时 8 个。
2. **commit，归并与提交。** 每个请求由一个 AIV 读回它的全部记录；P > 1 时用硬件归并把 P 个升序列表合成一条升序去重序列。然后在这一条序列上完成分类、LRU 淘汰和按 token 升序的准入，更新全部池状态，并把三个输出整理成连续段写回。

之前的路径是一个 AIV 包办一个请求的全部工作，batch 小的时候大多数 AIV 空闲。分片把其中最容易并行的查表分了出去。

`plan` 另外提供 `echo_lru_qli` 入口，签名与 `echo_lru` 相同。`echo_lru` 的 `pos` 是上游索引加一（编号 0 保留）；`echo_lru_qli` 直接接受上游的原始有序索引（零基，尾部用 −1 填充），在 prepare 里完成加一，省掉一步独立的转换。它只用于分片形态。

同一条路径上可以选择把 `htd` 从 int32 换成 int16：每一项只是一个候选槽位，命中还要求 `dth[候选槽位]` 等于该 token。这样 `htd` 的体积减半，而且清池时不再需要重写整张表，过期的候选值留到之后被覆盖即可。调用方把 `htd` 张量的 dtype 设为 int16 就启用。

### 通用路径（其余形态）

不满足分片条件的调用（P 大于 4、topk 不是 2048、容量大于 8192、启用投机后缀作废）走这条路径。P 大于 4 时按 2×4 分块处理：



1. **k1，查找与分类**（`echo_lru_kernel.h`）。每个 block 负责一段连续的请求。对每个请求，先把 P 行升序 TopK 合成一份升序的去重 token 表（P = 1 直接建表，P > 1 用硬件归并排序后去重）；再沿驻留槽的 LRU 顺序扫描，把每个槽的 token 在表里二分，得到本步命中的槽位；最后写出每个查询的槽位、升序的 miss 清单，以及 victim / survivor / hit 掩码。
2. **k2，合并、准入与簿记**（`echo_v2_kernel2.cpp`）。按 LRU 顺序淘汰最旧的未命中槽，miss 按 token 升序从空闲栈取槽准入，更新 htd / dth，重建 LRU 顺序，并补齐 miss 清单的输出格式。

`plan_deferred` 在通用路径上把第 2 步拆开：k2′ 做完本步的输出（槽位、miss 清单）就返回，只影响下一步的簿记交给 k3。k3 默认发到侧流，可以和后面的计算重叠；`echo_lru_join` 在需要时让调用流等待 k3。分片路径上没有 k3。

`plan_unordered` 不要求输入升序，miss 按首次出现的顺序准入；代价是不支持 P = 8 和更大的容量。高性能的去重与扫描依赖升序输入，所以它基于较早的实现。

## 上游 QLI

算子的输入是上游 indexer（QLI）给出的 TopK 索引。QLI 的源码**不在本仓库里**，需要单独获取：

| 用途 | 版本 | 源码 |
|---|---|---|
| `plan`、`plan_deferred` 的输入（升序 TopK） | 保序 QLI V2，算子 `quant_lightning_indexer_v2_ordered`，配套的 `quant_lightning_indexer_v2_metadata`；实测提交 `e1f34b63` | [计算算子](https://gitcode.com/sparse/ops-transformer/tree/e1f34b63d0c4d2c5b85a2abb6967bb4ca38c09d9/attention/quant_lightning_indexer_v2_ordered) · [metadata 算子](https://gitcode.com/sparse/ops-transformer/tree/e1f34b63d0c4d2c5b85a2abb6967bb4ca38c09d9/attention/quant_lightning_indexer_v2_metadata) · [分支 `wzj_qli_v2_order`](https://gitcode.com/sparse/ops-transformer/commits/wzj_qli_v2_order) |
| 测试里的原版基线 | 原版 QLI V2，`quant_lightning_indexer_v2`；实测提交 `ed8d1265` | [`cann/ops-transformer`](https://gitcode.com/cann/ops-transformer/tree/ed8d12656e6a0854ced3e1c1c33ce32f04528fe6/attention/quant_lightning_indexer_v2) |
| 通用路径的早期测量（取自 V1） | 保序 QLI V1，算子 `quant_lightning_indexer_ordered` | [`sparse/ops-transformer`，分支 `wzj_qli_order_fused`](https://gitcode.com/sparse/ops-transformer/tree/wzj_qli_order_fused/attention/quant_lightning_indexer_ordered) |

构建和安装方法见 [tests/README.md](tests/README.md)。

## 构建

已验证环境：Linux aarch64、Ascend950DT、CANN 9.2.1、PyTorch 2.10.0、torch_npu 2.10.0.post7。先初始化 CANN 开发环境（提供 bisheng），并在已安装 torch / torch_npu 的 Python 下执行：

```bash
bash plan/build.sh             # -> plan/build/libecho_lru_plan.so
bash plan_deferred/build.sh    # -> plan_deferred/build/libecho_lru_plan_deferred.so
bash plan_unordered/build.sh   # -> plan_unordered/build/libecho_lru_plan_unordered.so
```

每个脚本用 bisheng 编译两个设备编译单元，再用系统 C++ 编译器把宿主侧的 torch 算子和它们链接成一个库。编译选项与测量结果时使用的完全相同，写在脚本里。

```python
import torch
import torch_npu

torch.ops.load_library("plan/build/libecho_lru_plan.so")
aiv = torch.ops.sparse_kv_plan_op.echo_lru_core_count()   # 当前设备的向量核数
```

`plan` 还注册了 `echo_lru_qli`，参数与 `echo_lru` 相同，区别只在 `pos` 的编号。

接口见各变体的 `INTEGRATION.md`。

## 测试

`tests/` 是一套联合测试脚本：对每个 (batch, 序列长度, MTP, 缓存状态) 先用上游 QLI 生成 TopK，再逐项核对算子输出和全部状态张量与 CPU 参考是否一致，通过后才采集 kernel 耗时。另有一个不依赖上游的图回放检查。运行方法见 [tests/README.md](tests/README.md)。

## 结果

[RESULTS.md](RESULTS.md) 给出本版本三个变体的设备实测数据：测量环境、口径、逐形状的 plan 设备耗时，以及正确性覆盖范围。每个版本的改动见 [CHANGELOG.md](CHANGELOG.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `plan/src/` | 主交付版本的源码；`echo_lru_decode_tiles.h` 是分片查找路径 |
| `plan_deferred/src/` | 储备版本的源码（多一个 k3） |
| `plan_unordered/src/` | 无序输入回退版本的源码 |
| `plan*/src/echo_v2_sort_tu_launch.h` | 早期方案遗留的声明头，被 `echo_v2_kernel2_launch.h` 引用。对应的 kernel 已不再发射，它的源文件不在仓库里 |
| `*/build.sh`、`*/INTEGRATION.md` | 构建脚本和接口说明 |
| `tests/` | 联合测试脚本和 CPU 参考 |
| `RESULTS.md`、`CHANGELOG.md` | 实测结果、版本说明 |
