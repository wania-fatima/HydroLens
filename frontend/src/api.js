// HydroLens REST client (/api/v1) + session store (Module 1).
//
// The session ({access_token, refresh_token, role, user}) is kept in localStorage so a
// page reload keeps the user signed in. Every request sends the access token; if the
// server answers 401 and we hold a refresh token, we renew once (FR1.6) and retry.
const BASE = "/api/v1";
const KEY = "hydrolens.session";

let session = load();
const listeners = new Set();

function load() {
  try {
    return JSON.parse(localStorage.getItem(KEY)) || null;
  } catch {
    return null;
  }
}

export function getSession() {
  return session;
}

export function setSession(s) {
  session = s;
  try {
    s ? localStorage.setItem(KEY, JSON.stringify(s)) : localStorage.removeItem(KEY);
  } catch {
    /* private mode: session lasts for this tab only */
  }
  listeners.forEach((fn) => fn(session));
}

export function onSessionChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function raw(path, { body, method = body ? "POST" : "GET", token } = {}) {
  const headers = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = res.status === 204 ? null : await res.json().catch(() => null);
  if (!res.ok) {
    throw new ApiError(data?.detail || `Something went wrong (error ${res.status}). Please try again.`, res.status);
  }
  return data;
}

// One refresh at a time, even if several requests hit 401 together.
let refreshing = null;
function refreshSession() {
  if (!refreshing) {
    const token = session?.refresh_token;
    refreshing = raw("/auth/refresh", { body: { refresh_token: token } })
      .then((s) => (setSession(s), s))
      .catch((e) => {
        setSession(null); // refresh failed: the user must sign in again
        throw e;
      })
      .finally(() => (refreshing = null));
  }
  return refreshing;
}

/** Authenticated request. Pass {auth: false} for public endpoints. */
export async function api(path, { auth = true, ...opts } = {}) {
  if (!auth) return raw(path, opts);
  try {
    return await raw(path, { ...opts, token: session?.access_token });
  } catch (e) {
    if (e.status !== 401 || !session?.refresh_token) {
      if (e.status === 401) setSession(null);
      throw e;
    }
    const s = await refreshSession();
    return raw(path, { ...opts, token: s.access_token });
  }
}

// ---------------------------------------------------------------- Module 1 actions
export const auth = {
  register: (email, username, password) =>
    raw("/auth/register", { body: { email, username, password } }).then(setSession),
  login: (identifier, password) => raw("/auth/login", { body: { identifier, password } }).then(setSession),
  guest: () => raw("/auth/guest", { body: {} }).then(setSession),
  async logout() {
    const token = session?.refresh_token;
    setSession(null); // clear client tokens immediately (FR1.4)
    if (token) await raw("/auth/logout", { body: { refresh_token: token } }).catch(() => {});
  },
};
