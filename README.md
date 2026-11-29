[English|[中文版](./README_cn.md)]

## Introduction

FlagGems-vllm is part of [FlagOS](https://flagos.io/). It is a high-performance operator library implemented using the [Triton programming language](https://github.com/openai/triton) launched by OpenAI, designed for multiple hardware backends. It provides optimized implementations of common vLLM operators and supports high-performance inference and deployment for a variety of widely used models.

## Features

- Operators have undergone deep performance tuning
- Triton kernel call optimization
- Flexible multi-backend support mechanism
- Support for common vLLM operators (`moe_align_block_size`, `grouped_topk`, etc.)

## Relationship with FlagGems and vllm-plugin-fl

The three repositories work together in the FlagOS ecosystem but have different responsibilities:

- **FlagGems**: The general-purpose FlagGems operator library. It provides common PyTorch/Triton operator replacements and exposes `flag_gems.enable()` / `flag_gems.use_gems()` to register operators into PyTorch dispatch. **FlagGems-vllm depends on FlagGems**, and currently some FlagGems-vllm operators invoke operators from FlagGems internally.
- **FlagGems-vllm**: This repository. It contains vLLM-scenario operator implementations and tests/benchmarks that are aligned with the corresponding FlagGems implementations where the same operator exists. It exposes operators through the `flaggems_vllm` Python package, for example `flaggems_vllm.grouped_topk`, `flaggems_vllm.fused_experts_impl`, and `flaggems_vllm.moe_align_block_size`.
- **vllm-plugin-fl**: The vLLM plugin layer. It uses FlagGems as the global operator backend by importing FlagGems and calling `flag_gems.enable()`. For vLLM-specific fused kernels that are not enabled through PyTorch dispatch, it explicitly imports and calls operators from FlagGems-vllm.

In a typical vLLM plugin environment, the call flow is:

```text
vLLM
	-> vllm-plugin-fl
			-> flag_gems.enable() for general FlagGems operator registration
			-> flaggems_vllm.<operator>() for vLLM-specific fused operators (some calling flag_gems operators internally)
```

This means `FlagGems-vllm` builds on top of `FlagGems`: `FlagGems` provides the common operator foundation and internal utility operators, while `FlagGems-vllm` provides vLLM-oriented kernels and compatibility tests/benchmarks used by `vllm-plugin-fl`.

## Quick Start

### Quick Installation

```shell
python -m pip install -U "setuptools>=64,<82" wheel packaging
python -m pip install --no-deps "flag-gems==5.4.0" \
  --extra-index-url https://resource.flagos.net/repository/flagos-pypi-daily/simple/
python -m pip install --no-build-isolation -e .
```

### Multi-Backend Setup

`tools/setup.sh` reads the backend registry in
`src/flaggems_vllm/backends.yaml`, creates a `uv` virtual environment and
installs the matching torch/vLLM/compiler stack:

```shell
bash tools/setup.sh --list          # show profiles and aliases
bash tools/setup.sh nvidia          # or ascend, metax, hygon, ...
source tools/setup.sh nvidia        # create and activate in one step
```

Inside a vendor image that already provides torch/triton/vLLM, use
`bash tools/setup.sh --no-venv <backend>` to add only this repository and its
test dependencies.

For complete installation steps (including manual installation without a
virtual environment, test dependencies, and multi-repository setup with
FlagGems and vllm-plugin-fl), please refer to the
[Installation Guide](docs/content/en/getting-started/install.md).

### OPTest images and benchmark dependencies

OPTest selects `test` and the extra named by `flagos-gpu-check` in `project.optional-dependencies`. In a prepared accelerator image, select one vendor from the checkout, for example:

```sh
uv pip install --python "$(command -v python3)" -e '.[test,mthreads]'
```

All six comparison extras require `vllm==0.32.0+empty`. Provide that wheel in the image or via `UV_FIND_LINKS`. The CUDA empty build also needs the matching Marlin, FA and FlashMLA native extensions. Ascend 0.32.0rc1 requires its matching CANN 9.2.1 and custom OPP. On MUSA, provide the SDK 5.3 `vllm-musa==0.1.32` binary in the environment or wheelhouse; the comparison uses MATE 0.2.7. MetaX and PPU compile the pinned 0.32 plugins with the image's torch, compiler and build requirements. For C550, the MACA lock includes a CPython 3.12 Mooncake wheel tagged `manylinux_2_35_x86_64` (glibc 2.35 or later). [Ascend compatibility](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/docs/source/community/versioning_policy.md) · [MetaX SDK requirements](https://github.com/MetaX-MACA/vLLM-metax/blob/0962c8735ffe4795800030680311410848512b82/requirements/maca_private.txt) · [SAIL build requirements](https://github.com/vllm-project/vllm-sail/blob/f9b569d6750b0df063c94ae9e9f4dea03286d2bd/requirements/build.txt)

The comparison profiles target H800 CUDA, 910B A2 / torch 2.10 + torch-npu post7, BW1000 / DTK 26.04, C550 / MACA 3.9.1.6 + torch 2.10, S5000 / MUSA SDK 5.3 + the vendor's torch 2.11.0.post2 build, and ZW810E / PPU SDK 2.1 + torch 2.10. Select an image with the matching SDK and torch ABI before installation. OPTest sets `UV_SKIP_WHEEL_FILENAME_CHECK=1` on PPU because the SDK wheel filenames encode the build differently from their metadata. CUDA and Hygon source extensions require the image compiler and torch build headers.

The table lists the configured OPTest image tags. For 0.32.0+empty acceptance, select a compatible image wherever the table still shows 0.24.0 or a different SDK.

| Device | Vendor | OPTest image |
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

Image references come from the per-backend configuration and repository overrides. [OPTest configuration](https://github.com/flagos-ai/optest/tree/4f1407e1b39cca51c6f54356a335c85cb1a97619/.github/configs)

### Quick Usage

Since FlagGems-vllm depends on FlagGems, remember to enable FlagGems before using FlagGems-vllm operators:

```python
import torch
import flag_gems
import flaggems_vllm

# Enable FlagGems general operators
flag_gems.enable()

# Call FlagGems-vllm fused operators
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

For more examples (such as `moe_align_block_size`, `flash_attention_forward`, and `fused_add_rms_norm`), see the [Basic Usage Guide](docs/content/en/usage/basic.md).

## Documentation

Comprehensive documentation is available in the [docs](docs/) directory:

- 📖 **Getting Started**: [Installation Guide](docs/content/en/getting-started/install.md)
- 🚀 **Usage**: [Basic Usage](docs/content/en/usage/basic.md) | [vLLM Plugin Integration](docs/content/en/usage/vllm-plugin.md)
- 🔧 **Hardware Backends**: [Non-NVIDIA Hardware Support](docs/content/en/usage/non-nvidia.md)
- 🧪 **Testing**: [Unit Testing Guide](docs/content/en/testing/unittest.md) | [Coverage](docs/content/en/testing/coverage.md)
- ⚡ **Benchmarking**: [Running Benchmarks](docs/content/en/performance/benchmark.md) | [Performance Results](docs/content/en/performance/results.md)
- 📋 **References**: [Supported Operators](docs/content/en/references/operators.md) | [MiniMax M3 Support](docs/content/en/references/minimax-m3-support.md)
- 🤝 **Contributing**: [Contribution Overview](docs/content/en/contribution/overview.md) | [Development Workflow](docs/content/en/contribution/workflow.md) | [Project Structure](docs/content/en/contribution/project-structure.md)

## License

This project is licensed under the [Apache (version 2.0) License](./LICENSE).
