# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch


def _torch_apply_rotary_pos_emb(
    q, k, cos, sin, position_ids=None, rotary_interleaved=False
):
    # Adapted from vLLM's ApplyRotaryEmb.forward_static (Apache-2.0).
    # Keep the accuracy reference usable without vLLM or a vendor extension.
    if position_ids is None:
        seq_len = q.size(-3)
        cos, sin = cos[:seq_len], sin[:seq_len]
    else:
        cos, sin = cos[position_ids], sin[position_ids]

    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()

    def rotate(x):
        dtype = x.dtype
        x = x.float()
        if rotary_interleaved:
            # MetaX can miscompute broadcast products on stride-2 single-head views.
            x1 = x[..., ::2].contiguous()
            x2 = x[..., 1::2].contiguous()
        else:
            x1, x2 = x.chunk(2, dim=-1)

        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        if rotary_interleaved:
            out = torch.stack((out1, out2), dim=-1).flatten(-2)
        else:
            out = torch.cat((out1, out2), dim=-1)
        return out.to(dtype)

    return rotate(q), rotate(k)
