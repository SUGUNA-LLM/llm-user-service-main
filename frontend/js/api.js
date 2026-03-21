import { toast } from "./utils.js";
import { getToken, removeToken } from "./auth.js";

// Backend runs on 8001 in this setup.
export const API_BASE = "http://localhost:8001";
export const API_BASE_AUTO =
  window?.location?.origin?.startsWith("http") ? window.location.origin : API_BASE;

function headersJson() {
  const h = { "Content-Type": "application/json" };
  const token = getToken();
  if (token) h.Authorization = `Bearer ${token}`;
  return h;
}

async function fetchJson(path, { method = "GET", body = null, auth = true } = {}) {
  const url = `${API_BASE_AUTO}${path}`;
  const headers = auth ? headersJson() : { "Content-Type": "application/json" };

  let res;
  try {
    res = await fetch(url, {
      method,
      headers,
      body: body ? JSON.stringify(body) : null,
      credentials: auth ? "include" : "same-origin",
    });
  } catch (e) {
    const err = new Error("network_error");
    err.status = 0;
    err.payload = { error: "network_error", message: "Connection failed. Check internet.", detail: {} };
    throw err;
  }

  let payload = null;
  const text = await res.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { detail: text };
    }
  }

  if (!res.ok) {
    const err = new Error("api_error");
    err.status = res.status;
    err.payload = payload;
    throw err;
  }

  return payload;
}

function normalizeError(err) {
  const status = err?.status ?? 0;
  const p = err?.payload ?? {};

  // New subscription format: { error, message, detail }
  if (p && typeof p === "object" && typeof p.error === "string") {
    return { status, code: p.error, message: p.message || "Request failed", detail: p.detail || {} };
  }

  // FastAPI default: { detail: "..."} or {detail: {...}}
  if (p && typeof p === "object" && "detail" in p) {
    const msg = typeof p.detail === "string" ? p.detail : "Request failed";
    return { status, code: "http_error", message: msg, detail: typeof p.detail === "object" ? p.detail : {} };
  }

  return { status, code: "unknown_error", message: "Something went wrong.", detail: {} };
}

export function handleApiError(err, { on403, on429 } = {}) {
  const e = normalizeError(err);

  if (e.status === 401) {
    removeToken();
    toast({ type: "error", title: "Logged out", message: "Please login again.", timeoutMs: 5000 });
    window.location.href = "./pricing.html";
    return e;
  }

  if (e.status === 403) {
    if (typeof on403 === "function") on403(e);
    return e;
  }

  if (e.status === 429) {
    if (typeof on429 === "function") on429(e);
    return e;
  }

  if (e.status === 0 && e.code === "network_error") {
    toast({ type: "error", title: "Connection failed", message: e.message, timeoutMs: 5000 });
    return e;
  }

  toast({ type: "error", title: "Request failed", message: e.message, timeoutMs: 5000 });
  return e;
}

// -----------------------------------------------------------------------------
// Auth
// -----------------------------------------------------------------------------

export async function apiRegister(email, password, fullName) {
  return await fetchJson("/api/auth/register", {
    method: "POST",
    body: { email, password, full_name: fullName },
    auth: false,
  });
}

export async function apiLogin(email, password) {
  return await fetchJson("/api/auth/login", {
    method: "POST",
    body: { email, password },
    auth: false,
  });
}

export async function apiLogout() {
  removeToken();
  return true;
}

// -----------------------------------------------------------------------------
// Chat
// -----------------------------------------------------------------------------

export async function apiSendQuestion(question) {
  // The backend currently exposes chat at /api/user/chat (payload dict) in this repo.
  // We keep a simple request shape: { question }.
  return await fetchJson("/api/user/chat", {
    method: "POST",
    body: { question },
    auth: true,
  });
}

// -----------------------------------------------------------------------------
// Subscription
// -----------------------------------------------------------------------------

export async function apiGetStatus() {
  return await fetchJson("/api/user/subscription/status", { method: "GET", auth: true });
}

export async function apiGetPlans() {
  // No auth required
  return await fetchJson("/api/user/subscription/plans", { method: "GET", auth: false });
}

export async function apiCreateOrder(plan) {
  return await fetchJson("/api/user/subscription/create-order", {
    method: "POST",
    body: { plan },
    auth: true,
  });
}

export async function apiConfirmPayment(orderId) {
  return await fetchJson("/api/user/subscription/confirm", {
    method: "POST",
    body: { order_id: orderId },
    auth: true,
  });
}

export async function apiGetHistory() {
  return await fetchJson("/api/user/subscription/history", { method: "GET", auth: true });
}

export async function apiCancelPlan() {
  return await fetchJson("/api/user/subscription/cancel", { method: "POST", auth: true });
}

