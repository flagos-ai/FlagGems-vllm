---
title: 后端开发
weight: 30
---

# 硬件后端开发指南

为 FlagGems-vllm 增加新的异构硬件加速器后端支持。

## 概述

FlagGems-vllm 具备统一的多后端运行时架构，目前已支持 17 个硬件后端。每个后端模块主要承担：
- 芯片与设备识别逻辑；
- 架构特化的自动调优配置（如 Ampere vs Hopper）；
- 硬件专属算子或定制实现覆盖（可选）。

## 后端目录布局

后端目录位于 `src/flaggems_vllm/runtime/backend/`：

```
backend/
├── device_finder.py          # DeviceDetector 统一检测单例
├── common.py                 # 厂商注册与能力特性
├── _nvidia/                  # NVIDIA 后端
│   ├── tune_configs.yaml     # 预调优配置
│   ├── ampere/               # Ampere 架构配置
│   └── hopper/               # Hopper 架构配置
├── _amd/                     # AMD 后端
├── _ascend/                  # 华为昇腾后端
└── _<vendor>/                # 待新增的厂商后端
    ├── __init__.py
    └── tune_configs.yaml     # 可选调优配置
```

## 新增后端的标准步骤

### 步骤 0：添加环境搭建配置

在 `src/flaggems_vllm/backends.yaml` 中新增条目，`tools/setup.sh` 会据此构建厂商环境。
配置记录 Python 版本、厂商 torch/加速库、Triton/FlagTree、vLLM 来源、环境变量、
厂商 env 脚本和后端专用测试依赖：

```yaml
backends:
  myvendor-myhw:
    vendor: myvendor
    python: "3.12"
    deps:
      - torch==2.10.0+myvendor
      - myvendor-torch==1.2.3
    triton: triton==3.6.0+myvendor
    flagtree: flagtree==0.7.0+myvendor
    # 如果厂商镜像自带 vLLM，可省略；在镜像内使用 --no-venv
    vllm:
      - vllm-myvendor==0.24.0
    env:
      MYVENDOR_HOME: /opt/myvendor
      LD_LIBRARY_PATH: $MYVENDOR_HOME/lib:$LD_LIBRARY_PATH
    env_source:
      - /opt/myvendor/set_env.sh
    # 可选的后端专用测试依赖（NVIDIA 用它安装 cupy）
    test_deps:
      - "some-vendor-test-helper>=1.0"
```

如需通过厂商名直接选择该配置，在 `aliases:` 下添加别名。然后验证：

```bash
bash tools/setup.sh --list
bash tools/setup.sh --dry-run myvendor
```

### 步骤 1：创建后端目录

```bash
mkdir src/flaggems_vllm/runtime/backend/_myvendor
touch src/flaggems_vllm/runtime/backend/_myvendor/__init__.py
```

### 步骤 2：注册厂商并配置设备检测

1. 在 `src/flaggems_vllm/runtime/common.py` 中注册厂商信息：
   - 添加 `VendorInfo`（厂商名称、设备名称、调度键、FP64/BF16 特性支持标志）；
   - 在 `_VENDOR_TORCH_ATTR` 中添加对应的 PyTorch 扩展属性或在 `tools/` 提供检测脚本。
2. 如需扩展环境检测，在 `src/flaggems_vllm/runtime/backend/device_finder.py` 中添加自定义探测逻辑。

### 步骤 3：实现后端模块与特性能力

在 `src/flaggems_vllm/runtime/backend/_myvendor/__init__.py` 中：

```python
"""MyVendor backend for FlagGems-vllm."""

DEVICE_NAME = "myvendor"

def initialize():
    """在后端加载时调用"""
    pass

SUPPORTS_FP8 = False
SUPPORTS_BF16 = True
```

### 步骤 4：提供自动调优配置 (可选)

创建 `src/flaggems_vllm/runtime/backend/_myvendor/tune_configs.yaml`：

```yaml
grouped_topk:
  gen: true
  param_map:
    num_warps: [4, 8]
    num_stages: [2, 3]
    BLOCK_M: [64, 128]
    BLOCK_N: [64, 128]
```

### 步骤 5：在目标硬件上运行验证

```bash
export DNN_VENDOR=myvendor
PYTHONPATH=src pytest -q tests --quick
```

### 步骤 6：运行基准测试并对比性能

```bash
PYTHONPATH=src pytest -q benchmark/test_grouped_topk.py \
    --level core --iter 100 --warmup 20 \
    --record --output myvendor_results.json
```

## CI 集成

后端 CI 由数据文件驱动，不需要在 workflow 中为每个厂商单独写 job。
不要在 `.github/workflows/unittest.yaml` 中新增 job。接入一个后端的步骤：

1. 在 `src/flaggems_vllm/backends.yaml` 中添加 profile，供 `tools/setup.sh` 构建环境；
2. 在 `.github/backends.json` 中添加条目（`backend`、`runner_label`、`label`、`gpu_check`、`enabled`），并提供健康检查脚本 `tools/gpu_check_<vendor>.sh`；
3. 在 `.github/backend-capabilities.json` 中列出该后端已验证的测试。该文件中 `auto_select` 为 `true` 之前，只有显式的 `vendor/*` 标签会调度该后端，仅修改路径不会触发。

Pull Request 如何触发后端 CI：

- `unittest.yaml` 以 `preprocess` job 开始：等待 triage workflow 完成，读取 PR 标签，并选择测试（`tools/select_tests.py`）与后端（`tools/select_backends.py`、`tools/select_ci_backends.py`）；
- 当 PR 修改了 `src/flaggems_vllm/runtime/backend/_<vendor>/`（且 `auto_select` 为 `true`），或维护者添加了对应的 `vendor/*` 标签时，该后端会运行；`ci/all-vendors` 会选中所有已启用的后端；
- H20 任务（`python-op`）对来自本仓库的 PR 运行；fork PR 需要维护者添加 `ci/nvidia` 标签；
- 分支保护中只需要要求 `unittest-required`。应运行的 job 被跳过，或任一 job 失败，该检查都会失败。

Runner 部署与信任模型详见 `.github/MULTI_BACKEND_CI.md`。

## 编译器选择

### `torch.library.custom_op` 的厂商 launcher

部分 vLLM 融合算子需要 PyTorch custom-op 边界，以便 `torch.compile` 表示
算子副作用并使用 fake 实现。注册应放在公共算子模块中；同一个完整名称
`namespace::operator` 只注册一次。不要在厂商模块重复注册相同名称：
PyTorch custom-op 注册是进程级的，而后端模块选择只会替换 Python 函数绑定。

公共模块保留 custom-op schema、fake 实现和用户调用的 wrapper。内部实现通过
`SpecOpRegistrar` 从公共 launcher 开始解析，并允许厂商模块覆盖同名私有
launcher：

```python
LAUNCHER_NAME = "_launch_my_fused_op"

@lru_cache(maxsize=1)
def get_launcher():
    registry = {LAUNCHER_NAME: launch_generic}
    SpecOpRegistrar(registry, vendor=device.vendor_name).apply()
    return registry[LAUNCHER_NAME]

def custom_op_impl(x: torch.Tensor) -> None:
    get_launcher()(x)

registered_op = torch.library.custom_op(
    "flaggems_vllm::my_fused_op", custom_op_impl, mutates_args=("x",)
)
```

厂商 `ops/__init__.py` 以相同私有名称导入对应 launcher。仓库 registrar
随后会替换公共 launcher，无需重复创建 PyTorch schema 或 fake 实现。测试应
覆盖目标后端选择、fake/compile 行为和 mutation 声明。

- **Triton 原生编译器**：主要支持 NVIDIA 与 AMD ROCm；
- **FlagTree 统一编译器**：面向广大国产芯片，通过多后端统一中间表示生成芯片目标代码。

## 下一步

- [贡献指南概述](overview.md)
- [算子开发协议](workflow.md)
- [单元测试指南](../testing/unittest.md)
