export function qs(sel, root = document) {
  return root.querySelector(sel);
}

export function qsa(sel, root = document) {
  return Array.from(root.querySelectorAll(sel));
}

export function escapeHtml(str) {
  const s = String(str ?? "");
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

export function formatNumber(n) {
  const num = Number(n ?? 0);
  if (!Number.isFinite(num)) return "0";
  return new Intl.NumberFormat("en-IN").format(num);
}

export function formatCompact(n) {
  const num = Number(n ?? 0);
  if (!Number.isFinite(num)) return "0";
  if (Math.abs(num) >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(1)}B`;
  if (Math.abs(num) >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (Math.abs(num) >= 1_000) return `${(num / 1_000).toFixed(1)}K`;
  return String(Math.trunc(num));
}

export function formatRupeesFromPaise(paise) {
  const p = Number(paise ?? 0);
  if (!Number.isFinite(p)) return "Rs.0";
  const rupees = p / 100;
  return `Rs.${rupees.toFixed(2).replace(/\.00$/, "")}`;
}

export function clamp(n, min, max) {
  return Math.max(min, Math.min(max, n));
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function getUrlParam(name) {
  const u = new URL(window.location.href);
  return u.searchParams.get(name);
}

export function setUrlParam(name, value) {
  const u = new URL(window.location.href);
  if (value === null || value === undefined) u.searchParams.delete(name);
  else u.searchParams.set(name, String(value));
  window.history.replaceState({}, "", u.toString());
}

export function ensureToastRoot() {
  let root = document.querySelector(".toast-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "toast-root";
    root.setAttribute("aria-live", "polite");
    root.setAttribute("aria-relevant", "additions");
    document.body.appendChild(root);
  }
  return root;
}

export function toast({ type = "success", title = "", message = "", timeoutMs = 3000 } = {}) {
  const root = ensureToastRoot();
  const el = document.createElement("div");
  el.className = `toast ${type}`;

  const t = document.createElement("div");
  t.className = "toast-title";
  t.textContent = title || (type === "success" ? "Success" : type === "warning" ? "Warning" : "Error");

  const close = document.createElement("button");
  close.className = "toast-close";
  close.setAttribute("aria-label", "Dismiss notification");
  close.type = "button";
  close.textContent = "×";

  const msg = document.createElement("div");
  msg.className = "toast-msg";
  msg.textContent = message || "";

  close.addEventListener("click", () => el.remove());

  el.appendChild(t);
  el.appendChild(close);
  el.appendChild(msg);
  root.appendChild(el);

  if (timeoutMs > 0) {
    window.setTimeout(() => {
      if (el.isConnected) el.remove();
    }, timeoutMs);
  }
}

export function secondsUntilMidnight() {
  const now = new Date();
  const midnight = new Date(now);
  midnight.setHours(24, 0, 0, 0);
  return Math.max(0, Math.floor((midnight.getTime() - now.getTime()) / 1000));
}

export function formatDuration(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

export function startInterval(fn, ms) {
  fn();
  const id = window.setInterval(fn, ms);
  return () => window.clearInterval(id);
}

