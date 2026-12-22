// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

const fs = require("node:fs");
const test = require("node:test");
const assert = require("node:assert/strict");
const yaml = fs.readFileSync(".github/workflows/unittest.yaml", "utf8");
const {parseConfig, globToRegExp, computeLabels} = require("../scripts/compute_labels.cjs");
const labelerYaml = fs.readFileSync(".github/labeler.yml", "utf8");

test("preprocess no longer waits for the triage workflow", () => {
  assert.doesNotMatch(yaml, /wait-for-triage/);
  assert.doesNotMatch(yaml, /action-wait-for-workflow/);
});

test("superseded triage runs are cancelled", () => {
  const triage = fs.readFileSync(".github/workflows/triage.yaml", "utf8");
  assert.match(triage, /concurrency:\n  group: triage-.*head_branch/);
  assert.match(triage, /cancel-in-progress: true/);
});

test("gate labels come from the base branch labeler config", () => {
  assert.match(yaml, /baseSha = context\.payload\.pull_request\.base\.sha/);
  assert.match(yaml, /ref: baseSha/);
});

test("repository labeler.yml is fully supported by the parser", () => {
  const config = parseConfig(labelerYaml);
  assert.ok(Object.keys(config).length >= 8);
  for (const globs of Object.values(config)) assert.ok(globs.length > 0);
});

test("computes labels for representative changes", () => {
  const labels = files => computeLabels(labelerYaml, files).sort();
  assert.deepEqual(
    labels(["src/flaggems_vllm/ops/fused_kda_gate.py", "tests/test_fused_kda_gate.py"]),
    ["ops", "tests"],
  );
  assert.deepEqual(labels(["README.md"]), ["documentation"]);
  assert.deepEqual(labels(["docs/a/b.md"]), ["documentation"]);
  assert.deepEqual(labels(["sub/dir/x.md"]), []);
  assert.deepEqual(labels([".github/workflows/unittest.yaml"]), ["ci/cd"]);
  assert.deepEqual(labels(["src/flaggems_vllm/runtime/backend/_nvidia/a.py"]), ["backend"]);
  assert.deepEqual(labels(["src/flaggems_vllm/__init__.py"]), ["core"]);
  assert.deepEqual(labels(["benchmark/test_a.py"]), ["benchmark"]);
  assert.deepEqual(labels(["tools/select_tests.py"]), ["tools"]);
  assert.deepEqual(labels([]), []);
});

test("matches minimatch semantics for ** and *", () => {
  assert.ok(globToRegExp("a/**").test("a/b/c"));
  assert.ok(!globToRegExp("a/**").test("b/a/c"));
  assert.ok(globToRegExp("a/*").test("a/b"));
  assert.ok(!globToRegExp("a/*").test("a/b/c"));
  assert.ok(globToRegExp("**/x.py").test("x.py"));
  assert.ok(globToRegExp("**/x.py").test("a/b/x.py"));
  assert.ok(globToRegExp("a.b").test("a.b") && !globToRegExp("a.b").test("axb"));
});

test("unsupported labeler syntax fails loudly", () => {
  assert.throws(() => parseConfig("x:\n  - head-branch: ['^feat']\n"), /Unsupported/);
});
