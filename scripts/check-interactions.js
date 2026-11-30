"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {flowDppoExample, samplerDescription, stochasticLabel} = require("../assets/site.js");

const labels = Array.from({length: 10}, (_, index) => stochasticLabel(index));
assert.deepEqual(labels, ["ODE", "ODE", "SDE", "ODE", "SDE", "ODE", "ODE", "ODE", "ODE", "ODE"]);
assert.match(samplerDescription(2), /0\.99/);
assert.match(samplerDescription(4), /完整 GAE/);
assert.throws(() => samplerDescription(3), RangeError);
assert.throws(() => stochasticLabel(10), RangeError);

const atOldPolicy = flowDppoExample(1, 0, 1);
assert.deepEqual(atOldPolicy, {meanKl: 0, ratio: 1, masked: false, contributes: true});
assert.equal(flowDppoExample(1, 0.005, 1).masked, false);
const positiveShift = flowDppoExample(1, 0.015, 1);
assert.equal(positiveShift.meanKl * 448, 0.0504);
assert.equal(positiveShift.ratio.toFixed(4), "1.0150");
assert.equal(positiveShift.masked, true);
assert.equal(positiveShift.contributes, false);
assert.equal(flowDppoExample(-1, 0.015, 1).contributes, true);
assert.equal(flowDppoExample(-1, 0.015, -1).masked, true);
assert.equal(flowDppoExample(1, 0.015, -1).contributes, true);
assert.equal(flowDppoExample(0, 0.015, 1).contributes, false);
assert.throws(() => flowDppoExample(1, NaN, 0), RangeError);

const sampler = readFileSync(join(__dirname, "../_includes/explorer.html"), "utf8");
const stageButtons = [...sampler.matchAll(/<button type="button" data-step="(\d+)"([^>]+)><span>\d+<\/span><small>(ODE|SDE)<\/small>/g)];
assert.equal(stageButtons.length, labels.length);
for (const [, index, attributes, label] of stageButtons) {
  assert.equal(stochasticLabel(Number(index)), label);
  assert.equal(attributes.includes("disabled"), label === "ODE");
  if (label === "SDE") assert.match(attributes, /aria-controls="sampler-output"/);
}
assert.equal(stageButtons.filter(([, , attributes]) => attributes.includes('aria-pressed="true"')).length, 1);
assert.ok(sampler.includes(samplerDescription(2)));
console.log("Validated the two fixed SDE steps, accessible controls and Flow-DPPO KL mask cases");
