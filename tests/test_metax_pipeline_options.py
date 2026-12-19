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

from flaggems_vllm.utils.triton_version_utils import metax_flagtree_pipeline


def test_metax_flagtree_pipeline_is_gated():
    kwargs = metax_flagtree_pipeline()
    # Only the pipeline selector may reach a launch. A backend without the
    # FlagTree fields, or a MetaX build without FlagTree #1811, rejects an
    # unknown launch keyword, so the helper must return nothing there.
    assert set(kwargs) <= {"pipeline"}
    if kwargs:
        assert kwargs["pipeline"] == "flagtree"
