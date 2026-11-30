"use strict";

// These pure functions are also exercised by Node before publication.
const ACTION_COORDINATES = 32 * 14;
const KL_THRESHOLD = 0.02 / ACTION_COORDINATES;

function flowDppoExample(advantage, meanShift, sampleNoise) {
  if (![advantage, meanShift, sampleNoise].every(Number.isFinite)) throw new RangeError("Invalid Flow-DPPO example inputs");
  const meanKl = meanShift ** 2 / 2;
  const logRatio = sampleNoise * meanShift - meanKl;
  const ratio = Math.exp(logRatio);
  const pushFurther = (logRatio > 0 && advantage > 0) || (logRatio < 0 && advantage < 0);
  const masked = meanKl >= KL_THRESHOLD && pushFurther;
  return {meanKl, ratio, masked, contributes: advantage !== 0 && !masked};
}

function stochasticLabel(index) {
  if (!Number.isInteger(index) || index < 0 || index > 9) throw new RangeError("Denoising index must be in 0–9");
  return index === 2 || index === 4 ? "SDE" : "ODE";
}

function samplerDescription(index) {
  if (stochasticLabel(index) !== "SDE") throw new RangeError("Select one of the two SDE stages");
  if (index === 2) return "索引 2 是较早的随机步，使用 0.99 × 该动作块的 GAE 优势。它有独立的高斯均值、ratio 和 KL。";
  return "索引 4 是较晚的随机步，使用该动作块的完整 GAE 优势。它同样单独计算高斯均值、ratio 和 KL。";
}

if (typeof module !== "undefined") module.exports = {flowDppoExample, stochasticLabel, samplerDescription};

if (typeof document !== "undefined") {
  const on = (selector, event, fn) => document.querySelectorAll(selector).forEach(el => el.addEventListener(event, fn));
  on("[data-focus]", "click", event => {
    const focus = event.currentTarget.dataset.focus;
    document.querySelectorAll("[data-focus]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.focus === focus)));
    document.querySelectorAll("[data-path]").forEach(layer => layer.classList.toggle("dimmed", focus !== "all" && layer.dataset.path !== focus));
  });
  on("[data-step]:not(:disabled)", "click", event => {
    const selected = Number(event.currentTarget.dataset.step);
    document.querySelectorAll("[data-step]:not(:disabled)").forEach(button => {
      const active = Number(button.dataset.step) === selected;
      button.classList.toggle("selected", active);
      button.setAttribute("aria-pressed", String(active));
    });
    document.querySelector("#sampler-output").textContent = samplerDescription(selected);
  });

  function updateMaskExample() {
    const advantage = Number(document.querySelector('input[name="advantage"]:checked').value);
    const meanShift = Number(document.querySelector("#mean-shift").value);
    const sampleNoise = Number(document.querySelector("#sample-noise").value);
    const {meanKl, ratio, masked, contributes} = flowDppoExample(advantage, meanShift, sampleNoise);
    const signed = (value, digits) => `${value > 0 ? "+" : ""}${value.toFixed(digits)}`.replace("-", "−");
    const scientific = value => value === 0 ? "0" : value.toExponential(3).replace("-", "−");
    document.querySelector("#mean-shift-label").textContent = signed(meanShift, 3);
    document.querySelector("#sample-noise-label").textContent = signed(sampleNoise, 1);
    document.querySelector("#mask-result").textContent = masked ? "屏蔽梯度" : contributes ? "保留梯度" : "零优势";
    document.querySelector("#mask-ratio").textContent = `ratio ${ratio.toFixed(4)}`;
    document.querySelector("#mask-kl").textContent = `坐标平均 KL ${scientific(meanKl)} · 阈值 ${scientific(KL_THRESHOLD)}`;
    document.querySelector("#mask-joint").textContent = `同一转移的联合 KL ${(meanKl * ACTION_COORDINATES).toFixed(5)}`;
    let reason = "优势为 0，当前转移的 Actor 损失为 0。";
    if (masked) {
      reason = advantage > 0 ? "KL 达到阈值，正优势样本的概率已升高。" : "KL 达到阈值，负优势样本的概率已降低。";
    } else if (contributes) {
      reason = meanKl < KL_THRESHOLD ? "KL 低于阈值，保留该转移的贡献。" : "KL 达到阈值，优势方向仍允许这条更新。";
    }
    document.querySelector("#mask-reason").textContent = reason;
  }
  if (document.querySelector("#mask-result")) {
    on('input[name="advantage"], #mean-shift, #sample-noise', "input", updateMaskExample);
    updateMaskExample();
  }
  on("#print-page", "click", () => window.print());

  const menu = document.querySelector(".sidebar details");
  if (window.matchMedia("(max-width:760px)").matches) menu.open = false;
  on(".sidebar nav a", "click", () => {
    if (window.matchMedia("(max-width:760px)").matches) menu.open = false;
  });
  const anchors = [...document.querySelectorAll(".sidebar nav a")];
  const headings = [...document.querySelectorAll(".document h2")];
  let scheduled = false;
  function updateReading() {
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    document.querySelector(".reading-progress").style.width = `${Math.max(0, Math.min(100, window.scrollY / Math.max(maxScroll, 1) * 100))}%`;
    let active = headings[0]?.id;
    headings.forEach(heading => {if (heading.getBoundingClientRect().top <= 160) active = heading.id;});
    anchors.forEach(anchor => {
      const current = anchor.getAttribute("href") === `#${active}`;
      anchor.classList.toggle("active", current);
      if (current) anchor.setAttribute("aria-current", "location"); else anchor.removeAttribute("aria-current");
    });
    scheduled = false;
  }
  window.addEventListener("scroll", () => {if (!scheduled) {scheduled = true; window.requestAnimationFrame(updateReading);}}, {passive:true});
  window.addEventListener("resize", updateReading);
  updateReading();
}
