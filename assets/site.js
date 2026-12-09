"use strict";

// These pure functions are also exercised by Node before publication.
const SDE_CANDIDATES = [1, 2, 3, 4];

function ppoClipExample(advantage, ratio) {
  if (![advantage, ratio].every(Number.isFinite) || ratio < 0) throw new RangeError("Invalid PPO example inputs");
  const clippedRatio = Math.min(1.2, Math.max(0.8, ratio));
  const rawTerm = ratio * advantage;
  const clippedTerm = clippedRatio * advantage;
  const objective = Math.min(rawTerm, clippedTerm);
  return {clippedRatio, rawTerm, clippedTerm, objective};
}

function stochasticLabel(index, selected = 2) {
  if (!Number.isInteger(index) || index < 0 || index > 9) throw new RangeError("Denoising index must be in 0-9");
  if (!SDE_CANDIDATES.includes(selected)) throw new RangeError("SDE stage must be in 1-4");
  return index === selected ? "SDE" : "ODE";
}

function samplerDescription(selected) {
  if (!SDE_CANDIDATES.includes(selected)) throw new RangeError("SDE stage must be in 1-4");
  return `本示例选中索引 ${selected}。只在这一步对前 32 个动作的 14 个关节坐标加噪并记录条件概率。`;
}

if (typeof module !== "undefined") module.exports = {ppoClipExample, stochasticLabel, samplerDescription};

if (typeof document !== "undefined") {
  const on = (selector, event, fn) => document.querySelectorAll(selector).forEach(el => el.addEventListener(event, fn));
  on("[data-focus]", "click", event => {
    const focus = event.currentTarget.dataset.focus;
    document.querySelectorAll("[data-focus]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.focus === focus)));
    document.querySelectorAll("[data-path]").forEach(layer => layer.classList.toggle("dimmed", focus !== "all" && layer.dataset.path !== focus));
  });
  on("[data-step]:not(:disabled)", "click", event => {
    const selected = Number(event.currentTarget.dataset.step);
    document.querySelectorAll("[data-step]").forEach(button => {
      const index = Number(button.dataset.step);
      const active = index === selected;
      button.classList.toggle("selected", active);
      if (!button.disabled) button.setAttribute("aria-pressed", String(active));
      button.querySelector("small").textContent = stochasticLabel(index, selected);
    });
    document.querySelector("#sampler-output").textContent = samplerDescription(selected);
  });

  function updateClipExample() {
    const advantage = Number(document.querySelector('input[name="advantage"]:checked').value);
    const ratio = Number(document.querySelector("#ppo-ratio").value);
    const {clippedRatio, rawTerm, clippedTerm, objective} = ppoClipExample(advantage, ratio);
    const format = value => value.toFixed(2).replace("-", "−");
    let label = "两项相同";
    let reason = "PPO 取两项中较小的值。";
    if (advantage === 0) {
      label = "零优势";
      reason = "优势为零，此动作的策略损失为零。";
    } else if (clippedTerm < rawTerm) {
      label = "采用裁剪项";
      reason = advantage > 0 ? "正优势下，目标在 r 超过 1.2 时封顶。" : "负优势下，目标在 r 低于 0.8 时保持为 -0.8 × |A|。";
    } else if (rawTerm < clippedTerm) {
      label = "采用原始项";
    }
    document.querySelector("#ppo-ratio-label").textContent = format(ratio);
    document.querySelector("#clip-result").textContent = label;
    document.querySelector("#clip-ratio").textContent = `原始 r ${format(ratio)} · 裁剪后 ${format(clippedRatio)}`;
    document.querySelector("#clip-terms").textContent = `原始项 ${format(rawTerm)} · 裁剪项 ${format(clippedTerm)}`;
    document.querySelector("#clip-objective").textContent = `PPO 目标 ${format(objective)} · 损失 ${format(-objective)}`;
    document.querySelector("#clip-reason").textContent = reason;
  }
  if (document.querySelector("#clip-result")) {
    on('input[name="advantage"], #ppo-ratio', "input", updateClipExample);
    updateClipExample();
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
