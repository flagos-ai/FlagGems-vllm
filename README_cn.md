<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

[中文版|[English](./README.md)]

## 介绍

FlagGems-vllm 是 [FlagOS](https://flagos.io/) 的一部分，是一个使用 OpenAI 推出的 [Triton 编程语言](https://github.com/openai/triton) 实现、面向多种芯片后端的高性能算子库。它提供了常见 vLLM 算子的高性能实现，支持多种主流模型的高性能推理及部署。

## 特性

- 算子已经过深度性能调优
- Triton kernel 调用优化
- 灵活的多后端支持机制
- 支持常见 vLLM 算子（如 `moe_align_block_size`、`grouped_topk` 等）

## 与 FlagGems 和 vllm-plugin-fl 的关系

三个仓库在 FlagOS 生态中协同配合，但分工不同：

- **FlagGems**：通用 FlagGems 算子库。提供通用的 PyTorch/Triton 算子替换，并通过 `flag_gems.enable()` / `flag_gems.use_gems()` 将算子注册到 PyTorch dispatch。**FlagGems-vllm 依赖 FlagGems**，当前部分 FlagGems-vllm 算子在底层执行时会直接调用 FlagGems 中的算子。
- **FlagGems-vllm**（本项目）：聚焦 vLLM 推理场景的特化与融合算子库。通过 `flaggems_vllm` Python 包导出算子，例如 `flaggems_vllm.grouped_topk`、`flaggems_vllm.fused_experts_impl` 和 `flaggems_vllm.moe_align_block_size`。
- **vllm-plugin-fl**：vLLM 插件层。通过导入 FlagGems 并调用 `flag_gems.enable()` 作为全局通用算子后端；对于未挂接在 PyTorch dispatch 上的 vLLM 专用融合内核，则显式导入并调用 FlagGems-vllm 提供的算子。

在典型的 vLLM 插件环境中，调用链路如下：

```text
vLLM
	-> vllm-plugin-fl
			-> flag_gems.enable() 注册通用 FlagGems 算子
			-> flaggems_vllm.<operator>() 调用 vLLM 专用融合算子 (部分内部调用 flag_gems 算子)
```

因此，`FlagGems-vllm` 建立在 `FlagGems` 之上：`FlagGems` 提供通用算子底座与部分底层核函数，而 `FlagGems-vllm` 提供 vLLM 特化内核以及供给 `vllm-plugin-fl` 使用的兼容性测试与性能评测。

## 快速上手

### 快速安装

```shell
python -m pip install -U "setuptools>=64,<82" wheel packaging
python -m pip install --no-deps "flag-gems==5.4.0" \
  --extra-index-url https://resource.flagos.net/repository/flagos-pypi-daily/simple/
python -m pip install --no-build-isolation -e .
```

### 多后端环境搭建

`tools/setup.sh` 读取 `src/flaggems_vllm/backends.yaml` 中的后端注册表，创建
`uv` 虚拟环境并安装匹配的 torch/vLLM/编译器栈：

```shell
bash tools/setup.sh --list          # 查看配置和别名
bash tools/setup.sh nvidia          # 也可使用 ascend、metax、hygon 等
source tools/setup.sh nvidia        # 一步完成创建和激活
```

在已经提供 torch/triton/vLLM 的厂商镜像中，使用
`bash tools/setup.sh --no-venv <backend>` 只安装本仓库和测试依赖。

完整安装流程（包含不创建虚拟环境的手动安装、测试依赖安装以及与 FlagGems、
vllm-plugin-fl 协同安装等），请参阅[安装指南](docs/content/zh-cn/getting-started/install.md)。

### OPTest 镜像与基线依赖

OPTest 从 `project.optional-dependencies` 选择 `test` 和 `flagos-gpu-check` 报告的同名厂商 extra。在已准备好的加速卡镜像内进入仓库目录，按厂商安装。例如摩尔线程使用以下命令。

```sh
uv pip install --python "$(command -v python3)" -e '.[test,mthreads]'
```

六个对比平台的 extra 均要求 `vllm==0.32.0+empty`，可由镜像预装或通过 `UV_FIND_LINKS` 提供 wheel。CUDA empty 环境还需对应版本的 Marlin、FA 和 FlashMLA 原生扩展。昇腾 0.32.0rc1 需要匹配的 CANN 9.2.1 及自定义 OPP。摩尔平台使用 MATE 0.2.7，SDK 5.3 的 `vllm-musa==0.1.32` 二进制包需要预装或放入 wheelhouse。沐曦和 PPU 的 0.32 插件需使用镜像中的 Torch、编译器和构建依赖。C550 的 MACA 依赖包含标为 `manylinux_2_35_x86_64` 的 CPython 3.12 Mooncake wheel，需要 glibc 2.35 或以上。[昇腾兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/community/versioning_policy.md) · [沐曦 SDK 依赖](https://github.com/MetaX-MACA/vLLM-metax/blob/0962c8735ffe4795800030680311410848512b82/requirements/maca_private.txt) · [SAIL 构建依赖](https://github.com/vllm-project/vllm-sail/blob/f9b569d6750b0df063c94ae9e9f4dea03286d2bd/requirements/build.txt)

对比依赖对应 H800 CUDA、910B A2 / torch 2.10 + torch-npu post7、BW1000 / DTK 26.04、C550 / MACA 3.9.1.6 + torch 2.10、S5000 / MUSA SDK 5.3 + 厂商 torch 2.11.0.post2、ZW810E / PPU SDK 2.1 + torch 2.10。安装前选择匹配 SDK 和 Torch ABI 的镜像。PPU 的 SDK wheel 文件名与内部版本写法不同，OPTest 已设置 `UV_SKIP_WHEEL_FILENAME_CHECK=1`。CUDA 和海光的源码扩展需要镜像内的编译器和 Torch 头文件。

下表列出 OPTest 调度配置中的镜像标签。标签仍为 0.24.0 或 SDK 不匹配的平台，需切换到兼容镜像后再执行 0.32.0+empty 验收。

| 设备 | 厂商 | OPTest 镜像 |
|---|---|---|
| H800 | `nvidia` | `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-cuda-dev` |
| 910B | `ascend` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-ascend-cann9.0.0:2.2.0-0.3.0` |
| C550 | `metax` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-metax-maca3.8.1.3:2.2.0-0.3.0` |
| BW1000 | `hygon` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-hygon-dtk26.04:2.3.0-0.3.0` |
| MTT-S5000 | `mthreads` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-mthreads-musa5.2.0:2.2.0-0.3.0` |
| BI-V150 | `iluvatar` | `harbor.baai.ac.cn/flagos-app/vllm0.32.0-iluvatar-corex5.0.1:2.3.0-0.5.0.dev0_g814b6d3.d20261117` |
| PPU-ZW810E | `thead` | `harbor.baai.ac.cn/flagos-app/vllm0.32.0-thead-ppu2.1.0:2.3.0-0.5.0.dev0_g814b6d3.d20261117` |
| P800 | `kunlunxin` | `harbor.baai.ac.cn/flaggems/flaggems-test-kunlunxin-p800:20261127` |
| S60 | `enflame` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-enflame-tops1.10.6:2.2.0-0.3.0` |

镜像名已按设备配置和仓库覆盖项核对。[OPTest 配置](https://github.com/flagos-ai/optest/tree/4f1407e1b39cca51c6f54356a335c85cb1a97619/.github/configs)

### 使用示例

由于 FlagGems-vllm 依赖 FlagGems 且部分算子在底层调用 FlagGems 算子，推荐在使用 FlagGems-vllm 算子前先调用 `flag_gems.enable()`：

```python
import torch
import flag_gems
import flaggems_vllm

# 启用 FlagGems 通用算子
flag_gems.enable()

# 调用 FlagGems-vllm 融合算子
scores = torch.randn((8, 16), device="cuda", dtype=torch.float32)
bias = torch.randn((16,), device="cuda", dtype=torch.float32)

topk_weights, topk_ids = flaggems_vllm.grouped_topk(
	scores,
	n_group=4,
	topk_group=2,
	topk=2,
	renormalize=True,
	routed_scaling_factor=1.0,
	bias=bias,
	scoring_func=0,
)
print(topk_weights.shape, topk_ids.shape)
```

更多算子示例（如 `moe_align_block_size`、`flash_attention_forward` 和 `fused_add_rms_norm` 等），请参阅[基础用法](docs/content/zh-cn/usage/basic.md)。

## 文档指引

更多详细内容与操作指引已整理至 [docs](docs/) 目录：

- 📖 **起步与安装**: [安装指南](docs/content/zh-cn/getting-started/install.md)
- 🚀 **使用方法**: [基础用法](docs/content/zh-cn/usage/basic.md) | [vLLM 插件集成](docs/content/zh-cn/usage/vllm-plugin.md)
- 🔧 **硬件后端**: [非 NVIDIA 硬件支持](docs/content/zh-cn/usage/non-nvidia.md)
- 🧪 **测试验证**: [单元测试指南](docs/content/zh-cn/testing/unittest.md) | [覆盖率统计](docs/content/zh-cn/testing/coverage.md)
- ⚡ **基准测试**: [运行性能基准测试](docs/content/zh-cn/performance/benchmark.md) | [评测结果](docs/content/zh-cn/performance/results.md)
- 📋 **参考信息**: [支持算子列表](docs/content/zh-cn/references/operators.md) | [MiniMax M3 算子支持](docs/content/zh-cn/references/minimax-m3-support.md)
- 🤝 **贡献指南**: [贡献概述](docs/content/zh-cn/contribution/overview.md) | [开发协议规范](docs/content/zh-cn/contribution/workflow.md) | [项目结构规范](docs/content/zh-cn/contribution/project-structure.md)

## 开源协议

本项目采用 [Apache (Version 2.0) License](./LICENSE) 开源协议。
