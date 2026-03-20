import { apiConfirmPayment, apiCreateOrder, handleApiError } from "./api.js";
import { ensureAuthOrRedirect } from "./auth.js";
import { formatRupeesFromPaise, getUrlParam, qs, sleep, toast } from "./utils.js";

let currentPlan = "pro";
let currentOrder = null;
let overlayClickBound = false;

function setBtnLoading(btn, loading, labelLoading = "Processing...") {
  if (!btn) return;
  btn.disabled = Boolean(loading);
  const spin = btn.querySelector(".spinner");
  const label = btn.querySelector("[data-label]");
  if (loading) {
    if (spin) spin.classList.remove("sr-only");
    if (label) label.textContent = labelLoading;
  } else {
    if (spin) spin.classList.add("sr-only");
    if (label && btn.dataset.label) label.textContent = btn.dataset.label;
  }
}

function normalizePlan(p) {
  const v = String(p || "pro").toLowerCase();
  return v === "enterprise" ? "enterprise" : "pro";
}

function parseExpiry(str) {
  const s = String(str || "").trim();
  if (!/^\d{2}\/\d{2}$/.test(s)) return null;
  const [mm, yy] = s.split("/").map((x) => Number(x));
  if (mm < 1 || mm > 12) return null;
  const year = 2000 + yy;
  const d = new Date(year, mm, 1, 0, 0, 0, 0);
  return d;
}

export function validateCard(number, expiry, cvv) {
  // Use replace() for widest browser compatibility (replaceAll + regex can be inconsistent across environments)
  const num = String(number || "").replace(/\s+/g, "");
  const cv = String(cvv || "").trim();
  const exp = parseExpiry(expiry);

  const errors = {};
  if (!/^\d{16}$/.test(num)) errors.number = "Card number must be 16 digits.";
  if (!exp) errors.expiry = "Expiry must be in MM/YY format.";
  else {
    const now = new Date();
    // Card valid until end of the expiry month
    const end = new Date(exp.getFullYear(), exp.getMonth() + 1, 0, 23, 59, 59, 999);
    if (end.getTime() <= now.getTime()) errors.expiry = "Expiry must be a future date.";
  }
  if (!/^\d{3}$/.test(cv)) errors.cvv = "CVV must be 3 digits.";
  return { ok: Object.keys(errors).length === 0, errors, num };
}

function setFieldError(id, msg) {
  const el = qs(`#${id}Error`);
  if (el) el.textContent = msg || "";
}

function showPaymentError(msg) {
  const el = qs("#paymentError");
  if (!el) return;
  el.textContent = msg || "";
  el.style.display = msg ? "block" : "none";
}

function setAllErrors(errors) {
  setFieldError("cardNumber", errors.number);
  setFieldError("cardExpiry", errors.expiry);
  setFieldError("cardCvv", errors.cvv);
  setFieldError("cardName", errors.name);
}

function clearErrors() {
  setAllErrors({});
}

function cardRule(num) {
  if (num === "4242424242424242") return "success";
  if (num === "4000000000000002") return "fail";
  return "success";
}

function showState(state) {
  const form = qs("#paymentFormCard");
  const ok = qs("#successCard");
  const fail = qs("#failedCard");
  const processing = qs("#processingCard");
  if (form) form.classList.toggle("sr-only", state !== "form");
  if (processing) processing.classList.toggle("sr-only", state !== "processing");
  if (ok) ok.classList.toggle("sr-only", state !== "success");
  if (fail) fail.classList.toggle("sr-only", state !== "failed");
}

function showLoadingOverlay() {
  const el = qs("#loading-overlay");
  if (el) el.style.display = "flex";
}

function hideLoadingOverlay() {
  const el = qs("#loading-overlay");
  if (el) el.style.display = "none";
}

function setSummary({ plan, orderId, amountPaise }) {
  const planEl = qs("#sumPlan");
  const durEl = qs("#sumDuration");
  const amtEl = qs("#sumAmount");
  const gstEl = qs("#sumGst");
  const totalEl = qs("#sumTotal");
  const orderEl = qs("#sumOrderId");

  const amount = Number(amountPaise ?? 0);
  const gst = amount * 0.18;
  const total = amount + gst;

  if (planEl) planEl.textContent = plan === "enterprise" ? "Enterprise" : "Pro";
  if (durEl) durEl.textContent = "1 month";
  if (amtEl) amtEl.textContent = formatRupeesFromPaise(amount);
  if (gstEl) gstEl.textContent = formatRupeesFromPaise(gst);
  if (totalEl) totalEl.textContent = formatRupeesFromPaise(total);
  if (orderEl) orderEl.textContent = orderId || "-";

  const payBtn = qs("#payBtn");
  if (payBtn) payBtn.dataset.label = `Pay ${formatRupeesFromPaise(total)} →`;
  const label = payBtn?.querySelector("[data-label]");
  if (label && payBtn?.dataset.label) label.textContent = payBtn.dataset.label;
}

export async function processPayment({ number, expiry, cvv, name }) {
  const payBtn = qs("#payBtn");
  clearErrors();
  showPaymentError("");

  const v = validateCard(number, expiry, cvv);
  const nm = String(name || "").trim();
  const errors = { ...v.errors };
  if (!nm) errors.name = "Name is required.";
  setAllErrors(errors);
  if (!v.ok || !nm) return;

  showState("processing");
  setBtnLoading(payBtn, true, "Processing...");
  showLoadingOverlay();

  try {
    const rule = cardRule(v.num);
    if (rule === "fail") {
      await sleep(1200);
      hideLoadingOverlay();
      showState("form");
      showPaymentError("❌ Card declined. Try: 4242 4242 4242 4242");
      return;
    }

    // Prefer order_id passed from pricing page, otherwise create a fresh order.
    let orderId = getUrlParam("order_id");
    let orderAmount = currentPlan === "enterprise" ? 199900 : 49900;
    if (!orderId) {
      const order = await apiCreateOrder(currentPlan);
      currentOrder = order;
      orderId = order.order_id;
      orderAmount = order.amount;
    }
    setSummary({ plan: currentPlan, orderId: orderId, amountPaise: orderAmount });

    await sleep(2000);
    const conf = await apiConfirmPayment(orderId);
    hideLoadingOverlay();
    showPaymentSuccess(conf, { amountPaise: orderAmount });
  } catch (err) {
    hideLoadingOverlay();
    const status = err?.status ?? 0;
    const payload = err?.payload ?? {};
    const code = payload?.error || payload?.detail?.error || "api_error";
    const msg = payload?.message || payload?.detail?.message || "Payment failed. Please try again.";

    // Map known errors to production-friendly messages
    if (status === 404 || code === "order_not_found") {
      showState("form");
      showPaymentError("❌ Order expired. Go back and try again.");
    } else if (status === 400 && code === "already_paid") {
      showPaymentError("✅ This order was already processed. Redirecting...");
      window.setTimeout(() => {
        window.location.href = "/?upgraded=true";
      }, 2000);
    } else if (status === 0 && code === "network_error") {
      showState("form");
      showPaymentError("❌ Connection failed. Check internet and try again.");
    } else if (status >= 500) {
      showState("form");
      showPaymentError("❌ Server error. Please try again in a moment.");
    } else {
      showState("form");
      showPaymentError(`❌ ${msg}`);
    }
  } finally {
    setBtnLoading(payBtn, false);
  }
}

function createConfetti() {
  const colors = ["#7C3AED", "#22C55E", "#3B82F6", "#F59E0B", "#EC4899", "#ffffff", "#C4B5FD"];
  const container = qs("#confetti-container");
  if (!container) return;
  container.innerHTML = "";
  for (let i = 0; i < 60; i += 1) {
    const piece = document.createElement("div");
    piece.className = "confetti-piece";
    piece.style.cssText = `
      left: ${Math.random() * 100}%;
      animation-delay: ${Math.random() * 3}s;
      animation-duration: ${2 + Math.random() * 3}s;
      background: ${colors[Math.floor(Math.random() * colors.length)]};
      width: ${6 + Math.random() * 8}px;
      height: ${6 + Math.random() * 8}px;
      border-radius: ${Math.random() > 0.5 ? "50%" : "2px"};
    `;
    container.appendChild(piece);
  }
  window.setTimeout(() => {
    if (container) container.innerHTML = "";
  }, 6000);
}

function showPaymentSuccess(conf, { amountPaise } = {}) {
  const overlay = qs("#payment-success-overlay");
  if (!overlay) {
    showState("success");
    return;
  }

  const plan = String(conf?.plan || currentPlan || "pro").toUpperCase();
  const paymentId = String(conf?.payment_id || (currentOrder?.order_id ? `pay_${currentOrder.order_id}` : `pay_demo_${Date.now()}`));
  const amountText = formatRupeesFromPaise(Number(amountPaise ?? currentOrder?.amount ?? (currentPlan === "enterprise" ? 199900 : 49900)));

  const expDate = conf?.expires_at ? new Date(conf.expires_at) : (() => {
    const d = new Date();
    d.setDate(d.getDate() + 30);
    return d;
  })();

  const planEl = qs("#success-plan");
  const amountEl = qs("#success-amount");
  const validUntilEl = qs("#success-valid-until");
  const paymentEl = qs("#success-payment-id");

  if (planEl) planEl.textContent = `${plan} ⭐`;
  if (amountEl) amountEl.textContent = amountText;
  if (validUntilEl) validUntilEl.textContent = expDate.toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" });
  if (paymentEl) paymentEl.textContent = paymentId;

  overlay.classList.add("show");
  document.body.style.overflow = "hidden";

  // Disable ESC close while overlay is open
  const preventEscape = (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
    }
  };
  document.addEventListener("keydown", preventEscape, true);

  if (!overlayClickBound) {
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) {
        const card = overlay.querySelector(".success-card");
        if (!card) return;
        card.classList.remove("shake");
        // reflow to restart animation
        void card.offsetWidth;
        card.classList.add("shake");
      }
    });
    overlayClickBound = true;
  }

  createConfetti();

  // Store cleanup handler on overlay instance
  overlay._preventEscape = preventEscape;
}

function handleStartPro() {
  const overlay = qs("#payment-success-overlay");
  const confetti = qs("#confetti-container");
  if (overlay) overlay.classList.remove("show");
  if (confetti) confetti.innerHTML = "";
  document.body.style.overflow = "";
  // Re-enable ESC
  if (overlay && overlay._preventEscape) {
    document.removeEventListener("keydown", overlay._preventEscape, true);
    overlay._preventEscape = null;
  }
  window.location.href = "/?upgraded=true";
}

function showFailedState(msg) {
  showState("failed");
  const m = qs("#failMsg");
  if (m) m.textContent = msg || "Payment failed.";
  toast({ type: "error", title: "Payment failed", message: msg || "Please try again.", timeoutMs: 5000 });
}

export async function initPaymentPage() {
  if (!ensureAuthOrRedirect()) return;
  currentPlan = normalizePlan(getUrlParam("plan"));
  const orderId = getUrlParam("order_id");

  // Initial summary (amount will be updated after create-order response)
  setSummary({ plan: currentPlan, orderId: orderId || "-", amountPaise: currentPlan === "enterprise" ? 199900 : 49900 });

  const demoBtn = qs("#demoFill");
  const tryAgainBtn = qs("#tryAgain");
  const payBtn = qs("#payBtn");
  const startProBtn = qs("#startProBtn");

  const number = qs("#cardNumber");
  const expiry = qs("#cardExpiry");
  const cvv = qs("#cardCvv");
  const name = qs("#cardName");

  // Auto-format card fields (spaces every 4 digits, MM/YY, 3-digit CVV)
  if (number) {
    number.addEventListener("input", (e) => {
      let value = String(e.target.value || "").replace(/\D/g, "");
      value = value.replace(/(\d{4})(?=\d)/g, "$1 ");
      e.target.value = value.substring(0, 19);
    });
  }
  if (expiry) {
    expiry.addEventListener("input", (e) => {
      let value = String(e.target.value || "").replace(/\D/g, "").substring(0, 4);
      if (value.length >= 3) value = `${value.substring(0, 2)}/${value.substring(2, 4)}`;
      e.target.value = value;
    });
  }
  if (cvv) {
    cvv.addEventListener("input", (e) => {
      e.target.value = String(e.target.value || "").replace(/\D/g, "").substring(0, 3);
    });
  }

  function bindValidate() {
    if (number) number.addEventListener("blur", () => setFieldError("cardNumber", validateCard(number.value, expiry?.value, cvv?.value).errors.number));
    if (expiry) expiry.addEventListener("blur", () => setFieldError("cardExpiry", validateCard(number?.value, expiry.value, cvv?.value).errors.expiry));
    if (cvv) cvv.addEventListener("blur", () => setFieldError("cardCvv", validateCard(number?.value, expiry?.value, cvv.value).errors.cvv));
    if (name) name.addEventListener("blur", () => setFieldError("cardName", name.value.trim() ? "" : "Name is required."));
  }
  bindValidate();

  if (demoBtn) {
    demoBtn.addEventListener("click", () => {
      if (number) number.value = "4242 4242 4242 4242";
      if (expiry) expiry.value = "12/28";
      if (cvv) cvv.value = "123";
      if (name) name.value = "Test User";
      clearErrors();
      toast({ type: "success", title: "Demo card filled", message: "Ready to pay in test mode.", timeoutMs: 2500 });
    });
  }

  if (tryAgainBtn) {
    tryAgainBtn.addEventListener("click", () => {
      showState("form");
      clearErrors();
    });
  }

  if (payBtn) {
    payBtn.dataset.label = payBtn.dataset.label || "Pay →";
    payBtn.addEventListener("click", async (e) => {
      e.preventDefault();
      await processPayment({
        number: number?.value,
        expiry: expiry?.value,
        cvv: cvv?.value,
        name: name?.value,
      });
    });
  }

  if (startProBtn) {
    startProBtn.addEventListener("click", (e) => {
      e.preventDefault();
      handleStartPro();
    });
  }

  showState("form");
}

