"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {ppoClipExample, samplerDescription, stochasticLabel} = require("../assets/site.js");

const candidates = [1, 2, 3, 4];
const labels = Array.from({length: 10}, (_, index) => stochasticLabel(index));
assert.deepEqual(labels, ["ODE", "ODE", "SDE", "ODE", "ODE", "ODE", "ODE", "ODE", "ODE", "ODE"]);
for (const selected of candidates) {
  const labelsForSelection = Array.from({length: 10}, (_, index) => stochasticLabel(index, selected));
  assert.equal(labelsForSelection.filter(label => label === "SDE").length, 1);
  assert.equal(labelsForSelection[selected], "SDE");
  assert.ok(samplerDescription(selected).includes("索引 " + selected));
}
assert.throws(() => samplerDescription(0), RangeError);
assert.throws(() => stochasticLabel(3, 5), RangeError);
assert.throws(() => stochasticLabel(10), RangeError);

assert.deepEqual(ppoClipExample(1, 1), {clippedRatio: 1, rawTerm: 1, clippedTerm: 1, objective: 1});
assert.deepEqual(ppoClipExample(1, 1.3), {clippedRatio: 1.2, rawTerm: 1.3, clippedTerm: 1.2, objective: 1.2});
assert.deepEqual(ppoClipExample(-1, 0.7), {clippedRatio: 0.8, rawTerm: -0.7, clippedTerm: -0.8, objective: -0.8});
assert.equal(ppoClipExample(1, 0.7).objective, 0.7);
assert.equal(ppoClipExample(-1, 1.3).objective, -1.3);
assert.equal(ppoClipExample(0, 1.3).objective, 0);
assert.throws(() => ppoClipExample(1, NaN), RangeError);
assert.throws(() => ppoClipExample(1, -1), RangeError);

const sampler = readFileSync(join(__dirname, "../_includes/explorer.html"), "utf8");
const stageButtons = [...sampler.matchAll(/<button type="button" data-step="(\d+)"([^>]+)><span>\d+<\/span><small>(ODE|SDE)<\/small>/g)];
assert.equal(stageButtons.length, labels.length);
for (const [, index, attributes, label] of stageButtons) {
  const step = Number(index);
  const canSelect = candidates.includes(step);
  assert.equal(stochasticLabel(step), label);
  assert.equal(attributes.includes("disabled"), !canSelect);
  if (canSelect) {
    assert.match(attributes, /aria-controls="sampler-output"/);
    assert.ok(attributes.includes('aria-pressed="' + (step === 2) + '"'));
  }
}
assert.equal(stageButtons.filter(([, , attributes]) => attributes.includes('aria-pressed="true"')).length, 1);
assert.ok(sampler.includes(samplerDescription(2)));

const reward = readFileSync(join(__dirname, "../_includes/reward.html"), "utf8");
assert.match(reward, /aria-labelledby="clip-title"/);
assert.match(reward, /id="ppo-ratio" type="range"[^>]+value="1\.30"/);
assert.match(reward, /name="advantage" value="1" checked/);
assert.match(reward, /aria-live="polite" aria-atomic="true"/);
assert.ok(reward.includes("PPO 目标 " + ppoClipExample(1, 1.3).objective.toFixed(2)));

const diagram = readFileSync(join(__dirname, "../_includes/architecture.html"), "utf8");
assert.match(diagram, /role="img" aria-labelledby="diagram-title diagram-desc"/);
assert.match(diagram, /前两波仅更新 Critic/);
assert.match(diagram, /第三波起与 Actor 联合更新/);
console.log("Validated single-SDE selections, signed PPO clip cases, and accessible diagrams and controls");
