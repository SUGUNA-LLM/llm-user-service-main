import { apiCancelPlan, apiGetHistory, apiGetStatus, handleApiError } from "./api.js";
import { ensureAuthOrRedirect } from "./auth.js";
import { clamp, formatCompact, formatRupeesFromPaise, qs, toast } from "./utils.js";

function planToClass(plan) {
  const p = String(plan || "free").toLowerCase();
  if (p === "pro") return "pro";
  if (p === "enterprise") return "enterprise";
  return "free";
}

function setProgress(elWrap, elFill, pct) {
  if (!elFill || !elWrap) return;
  const p = clamp(pct, 0, 100);
  elFill.style.width = `${p.toFixed(2)}%`;
  elWrap.classList.remove("warn", "danger");
  if (p >= 90) elWrap.classList.add("danger");
  else if (p >= 80) elWrap.classList.add("warn");
}

function renderFeatures(plan, features) {
  const root = qs("#featuresList");
  if (!root) return;
  const cfg = features || {};
  const cats = cfg.categories_allowed;
  const langs = cfg.languages;

  const checks = [
    { ok: cfg.requests_per_day === -1 ? true : true, text: `${cfg.requests_per_day === -1 ? "Unlimited" : cfg.requests_per_day} questions per day`, sub: "" },
    { ok: allows(cats, "TDS"), text: "TDS questions", sub: "Requires Pro on Free" },
    { ok: allows(cats, "ROC"), text: "ROC questions", sub: "Requires Pro on Free" },
    { ok: allowsLang(langs, "ta") || allowsLang(langs, "hi"), text: "Tamil + Hindi answers", sub: "Requires Pro on Free" },
    { ok: cfg.history_days === -1 || (cfg.history_days ?? 0) >= 365, text: `${cfg.history_days === -1 ? "Permanent" : cfg.history_days} history`, sub: "" },
    { ok: cfg.requests_per_day === -1, text: "Unlimited questions (Enterprise only)", sub: "" },
    { ok: cfg.history_days === -1, text: "Permanent history (Enterprise only)", sub: "" },
  ];

  root.innerHTML = checks
    .map(
      (c) => `
      <div class="check-row">
        <div class="check ${c.ok ? "yes" : "no"}" aria-hidden="true">${c.ok ? "✓" : "×"}</div>
        <div class="check-text">
          <div><strong>${c.ok ? "✅" : "❌"} ${c.text}</strong></div>
          ${c.sub ? `<small>${c.sub}</small>` : ""}
        </div>
      </div>
    `
    )
    .join("");
}

function allows(listOrAll, item) {
  if (listOrAll === "all") return true;
  if (!Array.isArray(listOrAll)) return false;
  return listOrAll.includes(item) || item === "GENERAL";
}

function allowsLang(listOrAll, lang) {
  if (listOrAll === "all") return true;
  if (!Array.isArray(listOrAll)) return false;
  return listOrAll.includes(lang);
}

function renderHistory(rows) {
  const body = qs("#historyBody");
  if (!body) return;
  if (!rows || !rows.length) {
    body.innerHTML = `<tr><td colspan="5" class="muted">No subscription history yet.</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((r) => {
      const started = r.started_at ? new Date(r.started_at).toLocaleDateString("en-IN", { month: "short", day: "numeric", year: "numeric" }) : "-";
      const plan = String(r.plan || "free").toUpperCase();
      const amt = plan === "FREE" ? "Rs.0" : formatRupeesFromPaise(r.amount || 0);
      const status = String(r.status || "").toUpperCase();
      const payId = r.payment_id || "-";
      return `
        <tr>
          <td><strong>${plan}</strong></td>
          <td>${started}</td>
          <td>${amt}</td>
          <td>${status}</td>
          <td class="mono">${payId}</td>
        </tr>
      `;
    })
    .join("");
}

function renderStatus(status, tierConfig) {
  const plan = String(status?.plan || "free").toLowerCase();
  const pill = qs("#subPlanPill");
  const planTitle = qs("#planTitle");
  const activeSince = qs("#activeSince");
  const renewsOn = qs("#renewsOn");
  const upgrade = qs("#upgradeBtn");
  const cancel = qs("#cancelBtn");

  if (pill) {
    pill.className = `pill ${planToClass(plan)}`;
    pill.textContent = plan.toUpperCase();
  }
  if (planTitle) planTitle.textContent = `Your Plan: ${plan.toUpperCase()}`;

  // Backend exposes plan_expires_at; started_at isn't in status. We show best-effort.
  const now = new Date();
  if (activeSince) activeSince.textContent = `Active since: ${now.toLocaleDateString("en-IN", { year: "numeric", month: "long", day: "numeric" })}`;
  if (renewsOn) {
    const exp = status?.plan_expires_at ? new Date(status.plan_expires_at) : null;
    renewsOn.textContent = `Renews on: ${exp ? exp.toLocaleDateString("en-IN", { year: "numeric", month: "long", day: "numeric" }) : "—"}`;
  }

  if (upgrade) {
    upgrade.classList.toggle("sr-only", plan === "enterprise");
    upgrade.href = plan === "pro" ? "./payment.html?plan=enterprise" : "./payment.html?plan=pro";
    upgrade.textContent = plan === "pro" ? "Upgrade to Enterprise" : "Upgrade to Pro";
  }
  if (cancel) cancel.classList.toggle("sr-only", plan === "free");

  // Metrics
  const todayVal = qs("#mToday");
  const monthReqVal = qs("#mMonthReq");
  const tokUsedVal = qs("#mTokUsed");
  const tokLeftVal = qs("#mTokLeft");

  const reqUsed = Number(status?.req_used_today ?? 0);
  const reqLim = Number(status?.req_limit_day ?? 0);
  const tokUsed = Number(status?.tokens_used_month ?? 0);
  const tokLim = Number(status?.tokens_limit_month ?? 0);
  const tokLeft = Number(status?.tokens_remaining ?? 0);
  const pctTok = Number(status?.pct_tokens_used ?? 0);

  if (todayVal) todayVal.textContent = `${reqUsed} / ${reqLim === -1 ? "∞" : reqLim}`;
  if (monthReqVal) monthReqVal.textContent = `${formatCompact(reqUsed)} req used today`;
  if (tokUsedVal) tokUsedVal.textContent = `${formatCompact(tokUsed)} / ${tokLim === -1 ? "∞" : formatCompact(tokLim)} (${pctTok.toFixed(0)}%)`;
  if (tokLeftVal) tokLeftVal.textContent = `${formatCompact(tokLeft)} remaining`;

  // Bars
  const dailyPct = reqLim > 0 && reqLim !== -1 ? (reqUsed / reqLim) * 100 : 0;
  setProgress(qs("#dailyBar"), qs("#dailyFill"), dailyPct);
  setProgress(qs("#tokenBar"), qs("#tokenFill"), pctTok);

  const dailySub = qs("#dailySub");
  const tokenSub = qs("#tokenSub");
  if (dailySub) dailySub.textContent = `${reqUsed} / ${reqLim === -1 ? "∞" : reqLim} (${dailyPct.toFixed(0)}%)`;
  if (tokenSub) tokenSub.textContent = `${formatCompact(tokUsed)} / ${tokLim === -1 ? "∞" : formatCompact(tokLim)} (${pctTok.toFixed(0)}%)`;

  // Warning banner
  const warn = qs("#tokenWarn");
  if (warn) warn.classList.toggle("sr-only", !(pctTok >= 80 && tokLim !== -1));

  renderFeatures(plan, tierConfig?.[plan]);
}

export async function initSubscriptionPage() {
  if (!ensureAuthOrRedirect()) return;

  const cancelBtn = qs("#cancelBtn");
  if (cancelBtn) {
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      try {
        await apiCancelPlan();
        toast({ type: "success", title: "Cancelled", message: "Your plan is now Free.", timeoutMs: 3000 });
        await loadAll();
      } catch (err) {
        handleApiError(err);
      } finally {
        cancelBtn.disabled = false;
      }
    });
  }

  await loadAll();
}

async function loadAll() {
  try {
    const status = await apiGetStatus();
    const history = await apiGetHistory();

    // We don't have tier config on this page from backend; keep a minimal mapping consistent with UI.
    const tierConfig = {
      free: { requests_per_day: 20, tokens_per_month: 3_000_000, history_days: 30, categories_allowed: ["GST", "INCOME_TAX", "GENERAL"], languages: ["en"], edit_costs_request: true },
      pro: { requests_per_day: 200, tokens_per_month: 15_000_000, history_days: 365, categories_allowed: ["GST", "INCOME_TAX", "TDS", "ROC", "GENERAL"], languages: ["en", "ta", "hi"], edit_costs_request: true },
      enterprise: { requests_per_day: -1, tokens_per_month: 50_000_000, history_days: -1, categories_allowed: "all", languages: "all", edit_costs_request: false },
    };

    renderStatus(status, tierConfig);
    renderHistory(history || []);
  } catch (err) {
    handleApiError(err);
  }
}

