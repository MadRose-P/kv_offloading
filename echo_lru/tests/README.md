# 联合测试

这套脚本对 `plan`、`plan_deferred`、`plan_unordered` 做两件事：

1. **正确性。** 对每个 (batch, 序列长度, MTP, 缓存状态)，先让上游 QLI 生成 TopK，再调用算子，把 6 个状态张量和 4 个输出与 CPU 参考逐项比对。任何一个用例不一致都会记为失败。
2. **性能。** 校验通过后，用 torch_npu profiler 采集链路里各 kernel 的耗时，输出 plan 设备耗时 P50、完整链设备耗时，以及相对原版 QLI 的增量。

`check_echo_decode.py` 另外提供一个不依赖上游的检查：生成合成 TopK，把算子调用捕获成 NPU 图并连续回放 7 步，每一步都和 CPU 参考比较。`run_decode_check.sh` 用它覆盖 `plan` 的 `echo_lru`（含 MTP 4–7）、`echo_lru_qli` 和 `plan_deferred`。

## 前置条件

- 已按 [README](../README.md) 构建好要测的库。
- 已初始化 CANN 运行环境，`npu-smi info` 能看到空闲卡。
- **上游 QLI V2 的两个包**（原版和保序版）：第三方，不在本仓库里，获取方法见下一节。
- 只跑 `run_decode_check.sh` 不需要 QLI。

### 上游 QLI

| 包 | 源码 | 实测提交 | Python 包名 |
|---|---|---|---|
| 原版 QLI V2，算子 `quant_lightning_indexer_v2` | [`cann/ops-transformer`](https://gitcode.com/cann/ops-transformer/tree/ed8d12656e6a0854ced3e1c1c33ce32f04528fe6/attention/quant_lightning_indexer_v2) | `ed8d1265` | `cann_ops_transformer_gptv2base` |
| 保序 QLI V2，算子 `quant_lightning_indexer_v2_ordered` | [`sparse/ops-transformer`](https://gitcode.com/sparse/ops-transformer/tree/wzj_qli_v2_order/attention/quant_lightning_indexer_v2_ordered)，分支 [`wzj_qli_v2_order`](https://gitcode.com/sparse/ops-transformer/commits/wzj_qli_v2_order) | `e1f34b63` | `cann_ops_transformer_gptv2ordered` |

在各自的检出里构建并安装。`<算子>` 和 `<vendor>` 按上表取 `quant_lightning_indexer_v2` / `gptv2base` 或 `quant_lightning_indexer_v2_ordered` / `gptv2ordered`，两者都要带上 metadata 算子：

```bash
bash build.sh --pkg --soc=ascend950 --ops=<算子>,quant_lightning_indexer_v2_metadata --vendor_name=<vendor> -j16
./build_out/cann-ops-transformer-<vendor>_linux-aarch64.run --install-path=<INSTALL_DIR>
( cd torch_extension && TORCH_EXTENSION_OPS=<算子> TORCH_EXTENSION_VENDOR=<vendor> python3 setup.py bdist_wheel )
pip install --no-deps torch_extension/dist/cann_ops_transformer_<vendor>-*.whl
export KV_BASE_ENV=<原版 INSTALL_DIR>/vendors/gptv2base_transformer/bin/set_env.bash
export KV_ORDER_ENV=<保序 INSTALL_DIR>/vendors/gptv2ordered_transformer/bin/set_env.bash
```

用自己的 vendor 名构建时，Python 包名会随之变化，用 `KV_BASE_PACKAGE`、`KV_ORDER_PACKAGE` 指定。

## 运行

```bash
cd tests
bash run_decode_check.sh               # 图回放检查：plan（含 MTP 4–7）、echo_lru_qli、plan_deferred
bash run_standard.sh                   # 2 号卡，标准矩阵，三个变体
bash run_standard.sh 3 --htd-dtype int16          # 分片路径用 int16 htd
bash run_tiling.sh                     # 长序列形状：batch 32、1M、MTP 0–3，int16 htd
bash run_tiling.sh plan                # 只测主交付版本
```

标准矩阵：GLM-5.2 和构造两种数据 × batch 8、16 × 序列长度 102,400、358,400 × MTP 0、1、3 × 冷重置和热满池约 90% 命中。`plan` 支持 `--mtps 0,1,2,3,4,5,6,7`，容量按 MTP 取 4096、4096、8192、8192、16384……（`config.py` 的 `ADAPTIVE_CAPACITY`）。orchestrator 先分别测原版和保序 QLI，并核对两者选出的 TopK 一致，再逐个跑候选。完整跑一遍约 35–40 分钟，大部分时间花在解析 profiler 的 CSV 上。

结果写到 `tests/results/` 下的 `standard/` 或 `tiling/`。先看每个用例的 `golden.ok`，再看耗时。

## 单独跑一个用例

```bash
source $KV_ORDER_ENV
python3 bench_unified.py --worker --kind plan --method plan \
  --data glm --device 3 --batches 32 --seqs 1048576 --mtps 3 --htd-dtype int16 \
  --scenarios cold_reset,full_cache_90pct --samples 2 --profile-steps 1 --part-out /tmp/one.json
```

## 说明

- 三个库注册的是同一个算子名，所以 orchestrator 为每个候选单独起一个 worker 进程。
- `--htd-dtype int16` 只对分片路径有效（`plan`、`plan_deferred`）。默认的 int32 同样可以走分片路径。
- `plan_deferred` 通用路径的 k3 默认走侧流。测试脚本把 `ECHO_PATH2_ASYNC` 设为 0，让 k3 回到调用流上，这样三个变体的耗时是同一口径。分片路径上没有 k3。
- CPU 参考在 `ref/` 下，是只读文件：`plan_reference.py` 按 token 升序准入，对应 `plan` 和 `plan_deferred`；`plan_unordered_reference.py` 按首次出现的顺序准入。
- 输入模板缓存在 `/dev/shm/union_kv_fixtures/`（`KV_FIXTURE_CACHE` 可改），profiler 的临时文件在 `/dev/shm/unionprof.*`（`UNION_PROFILE_ROOT` 可改）。
- 耗时是共享机器上的读数，重复运行会有 ±2–5 µs 的漂移。
