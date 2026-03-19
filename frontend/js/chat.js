import { apiGetStatus, apiSendQuestion, handleApiError } from "./api.js";
import { ensureAuthOrRedirect } from "./auth.js";
import { clamp, escapeHtml, formatCompact, formatDuration, secondsUntilMidnight, startInterval, toast } from "./utils.js";

let stopCountdown = null;
let state = {
  status: null,
  sending: false,
  warned80Daily: false,
  warned90Tokens: false,
};

function el(id) {
  return document.getElementById(id);
}

function planToClass(plan) {
  const p = String(plan || "free").toLowerCase();
  if (p === "pro") return "pro";
  if (p === "enterprise") return "enterprise";
  return "free";
}

function setBtnLoading(btn, loading, textWhenLoading = "Loading...") {
  if (!btn) return;
  btn.disabled = Boolean(loading);
  const label = btn.querySelector("[data-label]");
  const spin = btn.querySelector(".spinner");
  if (loading) {
    if (label) label.textContent = textWhenLoading;
    if (spin) spin.classList.remove("sr-only");
  } else {
    if (label && btn.dataset.label) label.textContent = btn.dataset.label;
    if (spin) spin.classList.add("sr-only");
  }
}

function appendMessage({ role, html, meta = "" }) {
  const list = el("messages");
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = html;

  const m = document.createElement("div");
  m.className = "meta";
  m.textContent = meta;

  wrap.appendChild(bubble);
  if (meta) wrap.appendChild(m);
  list.appendChild(wrap);
  list.scrollTop = list.scrollHeight;
  return wrap;
}

function appendSystemBubble({ kind = "warning", title, body, actions = [] }) {
  const html = `
    <div class="system-title">${escapeHtml(title)}</div>
    <div class="muted" style="margin-top:6px">${body}</div>
    ${actions.length ? `<div class="system-actions">${actions.join("")}</div>` : ""}
  `;
  const wrap = appendMessage({ role: "assistant", html, meta: "" });
  const bubble = wrap.querySelector(".bubble");
  bubble.classList.add("system-bubble", kind);
  return wrap;
}

function setComposerLocked(locked, reason = "") {
  const input = el("questionInput");
  const send = el("sendBtn");
  const counter = el("composerCounter");
  if (!input || !send) return;

  if (locked) {
    input.disabled = true;
    input.placeholder = reason || "Daily limit reached. Resets at midnight.";
    send.disabled = true;
    send.dataset.label = "Limit Reached";
    const label = send.querySelector("[data-label]");
    if (label) label.textContent = "Limit Reached";
    if (counter) counter.textContent = "Daily limit reached  |  Resets at midnight";
  } else {
    input.disabled = false;
    input.placeholder = "Ask anything about GST, Income Tax, TDS, ROC...";
    send.disabled = false;
    send.dataset.label = "Send";
    const label = send.querySelector("[data-label]");
    if (label) label.textContent = "Send";
  }
}

function startMidnightCountdown() {
  if (stopCountdown) stopCountdown();
  const countdownEl = el("resetCountdown");
  stopCountdown = startInterval(() => {
    const s = secondsUntilMidnight();
    if (countdownEl) countdownEl.textContent = `Resets in ${formatDuration(s)}`;
    if (s <= 0) {
      setComposerLocked(false);
      if (stopCountdown) stopCountdown();
      stopCountdown = null;
      refreshStatus();
    }
  }, 1000);
}

function updateStatusBar(status) {
  state.status = status;

  const plan = String(status?.plan || "free").toLowerCase();
  const planPill = el("planPill");
  const reqText = el("reqText");
  const tokText = el("tokText");
  const tokBar = el("tokBarFill");
  const tokBarWrap = el("tokBar");
  const upgradeBtn = el("upgradeBtn");
  const statusHint = el("statusHint");

  const reqUsed = Number(status?.req_used_today ?? 0);
  const reqLimit = Number(status?.req_limit_day ?? 0);
  const reqRemaining = Number(status?.req_remaining ?? 0);

  const tokUsed = Number(status?.tokens_used_month ?? 0);
  const tokLimit = Number(status?.tokens_limit_month ?? 0);
  const tokRemaining = Number(status?.tokens_remaining ?? 0);

  if (planPill) {
    planPill.className = `pill ${planToClass(plan)}`;
    planPill.textContent = plan.toUpperCase();
  }

  if (reqText) {
    const left = reqLimit === -1 ? "∞" : String(reqLimit);
    reqText.textContent = `Today: ${reqUsed} / ${left} requests`;
  }

  if (tokText) {
    const used = formatCompact(tokUsed);
    const lim = tokLimit === -1 ? "∞" : formatCompact(tokLimit);
    tokText.textContent = `Tokens: ${used} / ${lim} used`;
  }

  if (tokBar && tokBarWrap) {
    let pct = 0;
    if (tokLimit > 0 && tokLimit !== -1) pct = clamp((tokUsed / tokLimit) * 100, 0, 100);
    tokBar.style.width = `${pct.toFixed(2)}%`;
    tokBarWrap.classList.remove("warn", "danger");
    if (pct >= 90) tokBarWrap.classList.add("danger");
    else if (pct >= 80) tokBarWrap.classList.add("warn");
  }

  if (upgradeBtn) {
    const showUpgrade = plan !== "enterprise";
    upgradeBtn.classList.toggle("sr-only", !showUpgrade);
  }

  if (statusHint) {
    const reqPart = reqLimit === -1 ? "Unlimited daily questions" : `${reqRemaining} questions left today`;
    const tokPart = tokLimit === -1 ? "Unlimited monthly tokens" : `${formatCompact(tokRemaining)} tokens remaining`;
    statusHint.textContent = `${reqPart}  •  ${tokPart}`;
  }

  // Soft warnings
  if (reqLimit > 0 && reqLimit !== -1) {
    const pctDaily = (reqUsed / reqLimit) * 100;
    if (pctDaily >= 80 && !state.warned80Daily && reqUsed < reqLimit) {
      state.warned80Daily = true;
      showSoftDaily80(reqUsed, reqLimit);
    }
    if (reqUsed >= reqLimit) {
      showDailyLimitHard(reqLimit);
      setComposerLocked(true, "Daily limit reached. Resets at midnight.");
      startMidnightCountdown();
    }
  }

  if (tokLimit > 0 && tokLimit !== -1) {
    const pctTok = (tokUsed / tokLimit) * 100;
    if (pctTok >= 90 && !state.warned90Tokens && tokRemaining > 0) {
      state.warned90Tokens = true;
      showSoftToken90(tokUsed, tokRemaining);
    }
  }
}

function showSoftDaily80(used, limit) {
  appendSystemBubble({
    kind: "warning",
    title: `💡 You’ve used ${used} of your ${limit} daily questions.`,
    body: `
      Claude Pro gives you 100+ messages/day. ChatGPT Plus gives 80 per 3 hours.
      <br><br>
      <strong>Fintax Pro gives you 200/day.</strong>
    `,
    actions: [
      `<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade to Pro">Upgrade to Pro →</a>`,
      `<button class="btn btn-ghost" type="button" aria-label="Maybe later" data-action="dismiss">Maybe later</button>`,
    ],
  });
  wireDismissButtons();
}

function showDailyLimitHard(limit) {
  const s = secondsUntilMidnight();
  appendSystemBubble({
    kind: "danger",
    title: `🚫 You’ve reached your daily limit of ${limit} questions.`,
    body: `
      Just like Claude Free and ChatGPT Free, daily limits reset at midnight.
      <br>
      <strong>Your limit resets in: <span id="inlineReset">${escapeHtml(formatDuration(s))}</span></strong>
      <br><br>
      Want more? <strong>Fintax Pro → 200 questions/day</strong>
    `,
    actions: [`<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade to Pro">Upgrade to Pro — Rs.499/mo →</a>`],
  });
  startMidnightCountdown();
}

function showSoftToken90(used, remaining) {
  appendSystemBubble({
    kind: "warning",
    title: "⚠️ Your monthly token budget is almost full (90% used).",
    body: `
      Used: <strong>${formatCompact(used)} tokens</strong><br>
      Remaining: <strong>${formatCompact(remaining)} tokens</strong><br>
      Resets: <strong>1st of next month</strong>
    `,
    actions: [`<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade to Pro">Upgrade to Pro — 5× more tokens →</a>`],
  });
}

function showTokenBudgetHard() {
  appendSystemBubble({
    kind: "danger",
    title: "📊 Monthly token budget finished.",
    body: `
      This is similar to how Claude and ChatGPT manage usage limits.
      <br>
      Your budget resets on the 1st of next month.
      <br><br>
      Upgrade to Pro for <strong>5× more tokens</strong> (15,000,000/month).
    `,
    actions: [
      `<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade to Pro">Upgrade to Pro →</a>`,
      `<button class="btn btn-ghost" type="button" aria-label="Wait for reset" data-action="dismiss">Wait for reset</button>`,
    ],
  });
  wireDismissButtons();
}

function showCategoryBlocked(category) {
  const cat = String(category || "TDS");
  appendSystemBubble({
    kind: "warning",
    title: `🔒 ${cat} questions require Pro plan.`,
    body: `
      Your Free plan includes:
      <br>✅ GST questions
      <br>✅ Income Tax questions
      <br>❌ TDS questions ← requires Pro
      <br>❌ ROC questions ← requires Pro
      <br><br>
      Upgrade to Pro to unlock all tax categories.
    `,
    actions: [
      `<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade to Pro">Upgrade to Pro →</a>`,
      `<a class="btn" href="./pricing.html" aria-label="See all features">See all features</a>`,
    ],
  });
}

function showCutoffNote() {
  appendSystemBubble({
    kind: "warning",
    title: "✂️ Answer was cut short due to your plan’s output limit.",
    body: `
      Free plan caps answers at <strong>2,048 output tokens</strong>.
      <br>
      Pro gives <strong>8,192-token</strong> answers (4× longer).
    `,
    actions: [`<a class="btn btn-pro" href="./pricing.html" aria-label="Upgrade for longer answers">Upgrade for longer answers →</a>`],
  });
}

function wireDismissButtons() {
  const list = el("messages");
  if (!list) return;
  list.querySelectorAll('button[data-action="dismiss"]').forEach((b) => {
    if (b.dataset.wired) return;
    b.dataset.wired = "1";
    b.addEventListener("click", () => {
      const msg = b.closest(".msg");
      if (msg) msg.remove();
    });
  });
}

async function refreshStatus() {
  try {
    const status = await apiGetStatus();
    updateStatusBar(status);
    return status;
  } catch (err) {
    handleApiError(err);
    return null;
  }
}

function setSending(sending) {
  state.sending = sending;
  const btn = el("sendBtn");
  setBtnLoading(btn, sending, "Thinking...");
  const input = el("questionInput");
  if (input) input.placeholder = sending ? "Thinking..." : input.placeholder;
}

export async function sendQuestion(question) {
  if (!question || !String(question).trim()) return;
  if (state.sending) return;

  appendMessage({ role: "user", html: escapeHtml(question), meta: "" });
  const typing = appendMessage({
    role: "assistant",
    html: `<div class="typing"><span class="muted">Fintax is thinking</span><span class="dots" aria-hidden="true"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></div>`,
    meta: "",
  });

  setSending(true);
  try {
    const resp = await apiSendQuestion(question);
    if (typing) typing.remove();

    const answer = resp?.answer ?? resp?.reply ?? "";
    const category = resp?.category ?? "GENERAL";
    appendMessage({ role: "assistant", html: escapeHtml(answer), meta: category ? `Category: ${category}` : "" });

    // If backend returns finish_reason, show cutoff note when length
    if (String(resp?.finish_reason || "").toLowerCase() === "length") {
      showCutoffNote();
    }

    await refreshStatus();
  } catch (err) {
    if (typing) typing.remove();

    const e = handleApiError(err, {
      on403: (info) => {
        // Prefer structured code, fallback to message parsing.
        const cat = info?.detail?.category || (info?.message || "").includes("TDS") ? "TDS" : "ROC";
        showCategoryBlocked(cat);
      },
      on429: (info) => {
        if (info.code === "daily_limit_exceeded") {
          showDailyLimitHard(state.status?.req_limit_day ?? 20);
          setComposerLocked(true, "Daily limit reached. Resets at midnight.");
          startMidnightCountdown();
          return;
        }
        if (info.code === "token_budget_exhausted") {
          showTokenBudgetHard();
          setComposerLocked(true, "Monthly token budget exhausted. Resets on the 1st.");
          return;
        }
        // Generic 429
        showTokenBudgetHard();
        setComposerLocked(true, "Usage limit reached. Please wait for reset.");
      },
    });

    // Legacy endpoints might not use our error codes. Try to interpret:
    if (e.status === 429 && e.code === "http_error") {
      if ((e.message || "").toLowerCase().includes("daily")) {
        showDailyLimitHard(state.status?.req_limit_day ?? 20);
        setComposerLocked(true, "Daily limit reached. Resets at midnight.");
        startMidnightCountdown();
      } else {
        showTokenBudgetHard();
        setComposerLocked(true, "Usage limit reached. Please wait for reset.");
      }
    }
  } finally {
    setSending(false);
    updateComposerCounter();
  }
}

function updateComposerCounter() {
  const c = el("composerCounter");
  const status = state.status;
  if (!c || !status) return;
  const reqUsed = Number(status.req_used_today ?? 0);
  const reqLim = Number(status.req_limit_day ?? 0);
  const tokUsed = Number(status.tokens_used_month ?? 0);
  const tokLim = Number(status.tokens_limit_month ?? 0);
  const reqPart = reqLim === -1 ? `${reqUsed} / ∞ questions used today` : `${reqUsed} / ${reqLim} questions used today`;
  const tokPart = tokLim === -1 ? `${formatCompact(tokUsed)} / ∞ tokens` : `${formatCompact(tokUsed)} / ${formatCompact(tokLim)} tokens`;
  c.textContent = `${reqPart}  |  ${tokPart}`;
}

function autoGrowTextarea(ta) {
  if (!ta) return;
  ta.style.height = "auto";
  ta.style.height = `${Math.min(140, ta.scrollHeight)}px`;
}

export async function initChatPage() {
  if (!ensureAuthOrRedirect()) return;

  const input = el("questionInput");
  const sendBtn = el("sendBtn");
  const upgradeBtn = el("upgradeBtn");

  if (upgradeBtn) {
    upgradeBtn.addEventListener("click", () => (window.location.href = "./pricing.html"));
  }

  if (input) {
    input.addEventListener("input", () => autoGrowTextarea(input));
    input.addEventListener("keydown", async (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const q = input.value.trim();
        input.value = "";
        autoGrowTextarea(input);
        await sendQuestion(q);
      }
    });
  }

  if (sendBtn) {
    sendBtn.dataset.label = "Send";
    sendBtn.addEventListener("click", async () => {
      if (!input) return;
      const q = input.value.trim();
      input.value = "";
      autoGrowTextarea(input);
      await sendQuestion(q);
    });
  }

  // Initial status load
  const st = await refreshStatus();
  if (st && Number(st.req_limit_day) !== -1 && Number(st.req_used_today) >= Number(st.req_limit_day)) {
    setComposerLocked(true, "Daily limit reached. Resets at midnight.");
    startMidnightCountdown();
  }

  updateComposerCounter();
  toast({ type: "success", title: "Welcome back", message: "Your plan and limits are loaded.", timeoutMs: 2500 });
}

