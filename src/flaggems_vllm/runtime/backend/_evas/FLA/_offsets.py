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

"""Host bounds for EVAS kernels using signed int32 element offsets."""


def check_offsets(*tensors, sizes=()):
    """Check dense outputs before allocation and input spans relative to data_ptr."""
    limit = 1 << 31
    if any(size >= limit for size in sizes):
        raise NotImplementedError("EVAS FLA output exceeds the int32 indexing limit")
    for tensor in tensors:
        if tensor is None:
            continue
        size = tensor.numel()
        if not size:
            continue
        span = size
        if not tensor.is_contiguous():
            span = 1 + sum(
                (dim - 1) * abs(stride)
                for dim, stride in zip(tensor.shape, tensor.stride())
            )
        if max(span, size) >= limit:
            raise NotImplementedError("EVAS FLA input exceeds the int32 indexing limit")
