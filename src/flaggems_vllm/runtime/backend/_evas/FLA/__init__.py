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

"""EVAS-local copies of the FLA kernels used by the EVAS GDN operators.

The copies exist so EVAS-specific adaptations (int32 index helpers now, dual
die later) live in the backend instead of the shared upstream FLA package.
Kernel bodies and the public wrapper structure match ``flag_gems.fused.FLA``.
"""
