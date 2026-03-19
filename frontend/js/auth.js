import { toast } from "./utils.js";

const TOKEN_KEY = "fintax_token";

export function getToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token) {
  if (!token) return;
  localStorage.setItem(TOKEN_KEY, token);
}

export function removeToken() {
  localStorage.removeItem(TOKEN_KEY);
}

export function isLoggedIn() {
  return Boolean(getToken());
}

export function decodeJwtPayload(token) {
  try {
    const parts = String(token || "").split(".");
    if (parts.length < 2) return null;
    const base64 = parts[1].replaceAll("-", "+").replaceAll("_", "/");
    const json = decodeURIComponent(
      atob(base64)
        .split("")
        .map((c) => `%${("00" + c.charCodeAt(0).toString(16)).slice(-2)}`)
        .join("")
    );
    return JSON.parse(json);
  } catch {
    return null;
  }
}

export function isJwtExpired(token) {
  const p = decodeJwtPayload(token);
  if (!p || typeof p.exp !== "number") return false;
  const nowSec = Math.floor(Date.now() / 1000);
  return nowSec >= p.exp;
}

export function ensureAuthOrRedirect() {
  const t = getToken();
  if (!t) {
    toast({ type: "warning", title: "Login required", message: "Please login to continue.", timeoutMs: 4000 });
    window.location.href = "./pricing.html";
    return false;
  }
  if (isJwtExpired(t)) {
    removeToken();
    toast({ type: "warning", title: "Session expired", message: "Please login again.", timeoutMs: 4000 });
    window.location.href = "./pricing.html";
    return false;
  }
  return true;
}

