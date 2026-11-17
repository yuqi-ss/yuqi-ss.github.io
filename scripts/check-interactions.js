"use strict";
const assert = require("node:assert/strict");
const {episodeReward, stochasticLabel} = require("../assets/site.js");

for (const success of [0, 1]) {
  for (const budget of [0, 0.05]) {
    for (const chunks of [1, 8, 100]) {
      for (const observed of [0, chunks]) {
        for (const mse of [0, 0.3, 1, 2]) {
          const result = episodeReward(success, budget, mse, chunks, observed);
          assert.ok(result.penalty >= 0 && result.penalty <= budget);
          assert.ok(result.total >= success - budget && result.total <= success);
          if (budget === 0 || observed === 0) assert.equal(result.total, success);
        }
      }
    }
  }
}
assert.equal(episodeReward(1, 0.05, 0.3).total, 0.98875);
assert.equal(episodeReward(0, 0.05, 2).total, -0.037500000000000006);
for (const selected of [1, 2, 3, 4]) {
  const labels = Array.from({length:10}, (_, index) => stochasticLabel(index, selected));
  assert.equal(labels.filter(value => value === "SDE").length, 1);
  assert.equal(labels[0], "ODE");
  assert.equal(labels[9], "ODE");
}
assert.throws(() => stochasticLabel(0, 0), RangeError);
assert.throws(() => episodeReward(1, 0.05, -1), RangeError);
console.log("Validated reward bounds, A/B cases, tails and one-SDE-step interactions");
