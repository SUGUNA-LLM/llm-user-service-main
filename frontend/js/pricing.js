import { apiCreateOrder, apiGetPlans, handleApiError } from "./api.js";
import { ensureAuthOrRedirect, isLoggedIn } from "./auth.js";
import { formatCompact, formatRupeesFromPaise, qs, toast } from "./utils.js";

function planToButton(plan) {
  if (plan === "pro") return { cls: "btn btn-pro", label: "Upgrade to Pro →", href: "#", plan: "pro" };
  if (plan === "enterprise")
    return { cls: "btn btn-enterprise", label: "Contact Sales →", href: "mailto:sales@fintax.ai?subject=Fintax%20Enterprise" };
  return { cls: "btn btn-primary", label: "Get Started Free", href: "./index.html" };
}

function buildComparison(plans) {
  const free = plans.find((p) => p.plan === "free")?.features || {};
  const pro = plans.find((p) => p.plan === "pro")?.features || {};
  const ent = plans.find((p) => p.plan === "enterprise")?.features || {};

  const rows = [
    ["Tokens / month", v(free.tokens_per_month), v(pro.tokens_per_month), v(ent.tokens_per_month)],
    ["Requests / minute", v(free.requests_per_minute), v(pro.requests_per_minute), v(ent.requests_per_minute)],
    ["Tokens / minute (burst cap)", v(free.tokens_per_minute), v(pro.tokens_per_minute), v(ent.tokens_per_minute)],
    ["Max input tokens (per request)", v(free.max_input_tokens), v(pro.max_input_tokens), v(ent.max_input_tokens)],
    ["Max total per request (in+out)", v(free.max_total_tokens_per_request), v(pro.max_total_tokens_per_request), v(ent.max_total_tokens_per_request)],
    ["Max chunks", v(free.max_chunks), v(pro.max_chunks), v(ent.max_chunks)],
    ["Max output tokens", v(free.max_output_tokens), v(pro.max_output_tokens), v(ent.max_output_tokens)],
    ["History days", v(free.history_days), v(pro.history_days), v(ent.history_days)],
    ["Continue old chat", b(free.can_continue_chat), b(pro.can_continue_chat), b(ent.can_continue_chat)],
    ["TDS questions", b(listAllows(pro.categories_allowed, "TDS") || pro.categories_allowed === "all"), b(listAllows(pro.categories_allowed, "TDS") || pro.categories_allowed === "all"), b(true)],
    ["ROC questions", b(listAllows(pro.categories_allowed, "ROC") || pro.categories_allowed === "all"), b(true), b(true)],
    ["Languages", lang(free.languages), lang(pro.languages), lang(ent.languages)],
    ["Free edits", b(!free.edit_costs_request), b(!pro.edit_costs_request), b(!ent.edit_costs_request)],
  ];

  return rows
    .map(
      ([feat, a, b1, c]) => `
    <tr>
      <td><strong>${feat}</strong></td>
      <td>${a}</td>
      <td>${b1}</td>
      <td>${c}</td>
    </tr>
  `
    )
    .join("");
}

function v(x) {
  if (x === -1) return "∞";
  if (typeof x === "number") return formatCompact(x);
  return String(x ?? "-");
}

function b(ok) {
  return ok ? "✅" : "❌";
}

function lang(l) {
  if (l === "all") return "All";
  if (Array.isArray(l)) return l.join(", ");
  return "-";
}

function listAllows(listOrAll, item) {
  if (listOrAll === "all") return true;
  if (!Array.isArray(listOrAll)) return false;
  return listOrAll.includes(item);
}

function renderPlans(plans) {
  const root = qs("#plansGrid");
  if (!root) return;
  const byPlan = Object.fromEntries(plans.map((p) => [p.plan, p]));

  const free = byPlan.free;
  const pro = byPlan.pro;
  const ent = byPlan.enterprise;

  root.innerHTML = [
    card("free", "🆓 Free", "Perfect for learning", 0, free?.features, planToButton("free")),
    card("pro", "🚀 Pro", "For tax professionals", pro?.amount ?? 49900, pro?.features, planToButton("pro"), true),
    card("enterprise", "🏢 Enterprise", "For CA firms", ent?.amount ?? 199900, ent?.features, planToButton("enterprise")),
  ].join("");

  const compBody = qs("#comparisonBody");
  if (compBody) compBody.innerHTML = buildComparison(plans);
}

function card(theme, title, subtitle, amountPaise, features = {}, btn, popular = false) {
  const price = theme === "enterprise" ? "Custom pricing" : `${formatRupeesFromPaise(amountPaise)} / month`;
  const feat = buildFeatureList(theme, features);
  const badge = popular ? `<div class="most-popular">⭐ MOST POPULAR</div>` : "";

  const href = btn.href;
  const btnHtml = href.startsWith("mailto:")
    ? `<a class="${btn.cls}" href="${href}" aria-label="${btn.label}">${btn.label}</a>`
    : `<button class="${btn.cls}" type="button" data-upgrade-plan="${btn.plan || ""}" aria-label="${btn.label}">${btn.label}</button>`;

  return `
    <div class="card plan-card plan-theme ${theme}">
      ${badge}
      <div class="plan-head">
        <div class="plan-name">
          <div class="h2">${title}</div>
          <span class="pill ${theme}">${theme.toUpperCase()}</span>
        </div>
        <div class="plan-price">${price}</div>
        <div class="plan-tagline">${subtitle}</div>
      </div>
      <div class="plan-body">
        <ul class="features">
          ${feat}
        </ul>
        ${btnHtml}
      </div>
    </div>
  `;
}

function buildFeatureList(theme, f) {
  const tok = f?.tokens_per_month ?? (theme === "free" ? 3_000_000 : theme === "pro" ? 15_000_000 : 50_000_000);
  const maxIn = f?.max_input_tokens ?? (theme === "free" ? 8000 : theme === "pro" ? 16000 : 32000);
  const maxOut = f?.max_output_tokens ?? (theme === "free" ? 2048 : theme === "pro" ? 8192 : 16000);
  const rpm = f?.requests_per_minute ?? (theme === "free" ? 10 : theme === "pro" ? 30 : 50);
  const tpm = f?.tokens_per_minute ?? (theme === "free" ? 50_000 : theme === "pro" ? 150_000 : 500_000);

  // Ensure exact requested messaging for Free
  if (theme === "free") {
    return [
      `✅ ${rpm} requests/minute · ${formatCompact(tpm)} tokens/minute`,
      `✅ ${formatCompact(tok)} tokens/month`,
      `✅ Up to ${formatCompact(maxIn)} input / ${formatCompact(maxOut)} output tokens per request`,
      `✅ GST questions`,
      `✅ Income Tax questions`,
      `✅ Auto-save history`,
      `✅ 30 days history`,
      `❌ TDS questions`,
      `❌ ROC questions`,
      `❌ Tamil / Hindi`,
      `❌ Continue old chat (upgrade to Pro)`,
    ]
      .map((x) => `<li>${x}</li>`)
      .join("");
  }

  if (theme === "pro") {
    return [
      `✅ ${rpm} requests/minute · ${formatCompact(tpm)} tokens/minute`,
      `✅ ${formatCompact(tok)} tokens/month`,
      `✅ Up to ${formatCompact(maxIn)} input / ${formatCompact(maxOut)} output tokens per request`,
      `✅ All tax categories`,
      `✅ TDS questions`,
      `✅ ROC questions`,
      `✅ Tamil + Hindi`,
      `✅ 1 year history`,
      `✅ Continue old chat`,
      `✅ Detailed answers (8,192 tokens)`,
    ]
      .map((x) => `<li>${x}</li>`)
      .join("");
  }

  return [
    `✅ ${rpm} requests/minute · ${formatCompact(tpm)} tokens/minute`,
    `✅ ${formatCompact(tok)} tokens/month`,
    `✅ Up to ${formatCompact(maxIn)} input / ${formatCompact(maxOut)} output tokens per request`,
    `✅ All categories`,
    `✅ All languages`,
    `✅ Permanent history`,
    `✅ Expert answers (16,000 tokens)`,
    `✅ Free edits`,
    `✅ Priority support`,
  ]
    .map((x) => `<li>${x}</li>`)
    .join("");
}

async function clickUpgrade(plan, btnEl) {
  const p = String(plan || "pro").toLowerCase();
  const btn = btnEl;
  const prev = btn ? (btn.textContent || "") : "";
  try {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Creating order…";
    }
    const order = await apiCreateOrder(p);
    const orderId = order?.order_id;
    if (!orderId) throw new Error("missing_order_id");
    window.location.href = `./payment.html?order_id=${encodeURIComponent(orderId)}&plan=${encodeURIComponent(p)}`;
  } catch (err) {
    if (err?.status === 401) {
      ensureAuthOrRedirect();
      return;
    }
    handleApiError(err);
    if (btn) {
      btn.disabled = false;
      btn.textContent = prev || "Upgrade to Pro →";
    }
  }
}

export async function initPricingPage() {
  const loginCta = qs("#loginCta");
  if (loginCta) loginCta.classList.toggle("sr-only", isLoggedIn());

  try {
    const resp = await apiGetPlans();
    renderPlans(resp?.plans || []);

    // Wire upgrade buttons (create order -> redirect with order_id)
    document.querySelectorAll("[data-upgrade-plan]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const plan = el.getAttribute("data-upgrade-plan");
        clickUpgrade(plan, el);
      });
    });
  } catch (err) {
    toast({ type: "error", title: "Failed to load plans", message: "Please refresh the page.", timeoutMs: 5000 });
  }
}

