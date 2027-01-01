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


def normalize_decode_seq_lens(seq_lens, next_n, num_rows):
    """Normalize vLLM decode lengths for kernels using request-end lengths.

    One entry per query row is already an exclusive end, including repeated
    ends from compressed KV pools. With one entry per request, kernels derive
    consecutive query ends from the request's last end and ``next_n``.
    """
    if next_n < 1 or num_rows % next_n:
        raise ValueError("num_rows must be divisible by a positive next_n")
    if seq_lens.ndim not in (1, 2):
        raise ValueError("seq_lens must be a vector or a two-dimensional tensor")
    count = seq_lens.numel()
    if count == num_rows:
        # Treat each row as an independent one-query request. This preserves
        # the existing kernels, including split/merge and vendor pipelines.
        next_n = 1
    elif count != num_rows // next_n:
        raise ValueError("seq_lens must contain one length per row or request")
    # The kernels address lengths linearly; only strided metadata needs a copy.
    return seq_lens.contiguous().view(-1), next_n
