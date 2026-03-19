import { apiConfirmPayment, apiCreateOrder, handleApiError } from "./api.js";
import { ensureAuthOrRedirect } from "./auth.js";
import { formatRupeesFromPaise, getUrlParam, qs, sleep, toast } from "./utils.js";

let currentPlan = "pro";
let currentOrder = null;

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
  const num = String(number || "").replaceAll(/\s+/g, "");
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

  const v = validateCard(number, expiry, cvv);
  const nm = String(name || "").trim();
  const errors = { ...v.errors };
  if (!nm) errors.name = "Name is required.";
  setAllErrors(errors);
  if (!v.ok || !nm) return;

  showState("processing");
  setBtnLoading(payBtn, true, "Processing...");

  try {
    const rule = cardRule(v.num);
    if (rule === "fail") {
      await sleep(1200);
      showFailedState("Card was declined (demo). Please try again.");
      return;
    }

    const order = await apiCreateOrder(currentPlan);
    currentOrder = order;
    setSummary({ plan: currentPlan, orderId: order.order_id, amountPaise: order.amount });

    await sleep(900);
    const conf = await apiConfirmPayment(order.order_id);
    showSuccessState(conf);
  } catch (err) {
    handleApiError(err);
    showFailedState("Something went wrong. Please try again.");
  } finally {
    setBtnLoading(payBtn, false);
  }
}

function showSuccessState(conf) {
  showState("success");
  const planEl = qs("#okPlan");
  const expEl = qs("#okExpiry");
  const payEl = qs("#okPaymentId");
  if (planEl) planEl.textContent = String(conf?.plan || currentPlan).toUpperCase();

  // Dummy expiry: 30 days from today for demo UI
  const d = new Date();
  d.setDate(d.getDate() + 30);
  if (expEl) expEl.textContent = d.toLocaleDateString("en-IN", { year: "numeric", month: "long", day: "numeric" });
  if (payEl) payEl.textContent = "pay_demo_success";

  toast({ type: "success", title: "Payment successful", message: "Welcome to Fintax Pro!", timeoutMs: 3000 });
  window.setTimeout(() => {
    window.location.href = "./index.html";
  }, 3000);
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

  // Initial summary (amount will be updated after create-order response)
  setSummary({ plan: currentPlan, orderId: "-", amountPaise: currentPlan === "enterprise" ? 199900 : 49900 });

  const demoBtn = qs("#demoFill");
  const tryAgainBtn = qs("#tryAgain");
  const payBtn = qs("#payBtn");

  const number = qs("#cardNumber");
  const expiry = qs("#cardExpiry");
  const cvv = qs("#cardCvv");
  const name = qs("#cardName");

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

  showState("form");
}

