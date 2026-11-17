"use strict";

// These pure functions are also exercised by Node before publication.
function episodeReward(success, budget, mse, chunks = 8, observed = 6) {
  if (![success, budget, mse, chunks, observed].every(Number.isFinite) ||
      ![0, 1].includes(success) || budget < 0 || budget >= 1 || mse < 0 ||
      !Number.isInteger(chunks) || !Number.isInteger(observed) || chunks < 1 || observed < 0 || observed > chunks) {
    throw new RangeError("Invalid reward demonstration inputs");
  }
  const penalty = budget * observed / chunks * Math.min(mse, 1);
  return {penalty, total: success - penalty};
}

function stochasticLabel(index, selected) {
  if (![1, 2, 3, 4].includes(selected)) throw new RangeError("SDE step must be in 1–4");
  return index === selected ? "SDE" : "ODE";
}

if (typeof module !== "undefined") module.exports = {episodeReward, stochasticLabel};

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
      const active = Number(button.dataset.step) === selected;
      button.classList.toggle("selected", active);
      if (!button.disabled) button.setAttribute("aria-pressed", String(active));
      button.querySelector("small").textContent = stochasticLabel(Number(button.dataset.step), selected);
    });
    document.querySelector("#sampler-output").textContent = `示例：动作索引${selected}使用 Gaussian SDE；其余9步与全部视频步使用 ODE。真实 rollout 均匀随机抽取，不由此按钮控制。`;
  });

  function updateReward() {
    const success = Number(document.querySelector('input[name="success"]:checked').value);
    const budget = Number(document.querySelector('input[name="variant"]:checked').value);
    const mse = Number(document.querySelector("#mse").value);
    const {penalty, total} = episodeReward(success, budget, mse);
    document.querySelector("#mse-label").textContent = mse.toFixed(2);
    document.querySelector("#reward-value").textContent = total.toFixed(5);
    document.querySelector("#reward-equation").textContent = `${success} − ${budget.toFixed(2)} × 6/8 × ${Math.min(mse, 1).toFixed(2)} = ${total.toFixed(5)}`;
    document.querySelector("#reward-bound").textContent = budget === 0 ? "A · 无 latent 扣分；保留成功视频 FM 与 KL" : `B · 本例扣分 ${penalty.toFixed(5)}；回合预算上限0.05`;
  }
  on('input[name="success"], input[name="variant"], #mse', "input", updateReward);
  updateReward();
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
