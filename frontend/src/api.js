// HydroLens REST client (/api/v1) + session store (Module 1).
//
// Where the tokens live:
//   Researcher  access token in memory only; refresh token in an httpOnly cookie set by the
//               server, which page scripts cannot read (XSS-safe). After a page reload we call
//               /auth/refresh once to get a new access token (FR1.6).
//   Guest       access token in sessionStorage (this tab only); Guests have no refresh token.
// Requests that get 401 renew once and retry; if renewal fails the user is signed out.
const BASE = "/api/v1";
const GUEST_KEY = "hydrolens.guest";
const HINT_KEY = "hydrolens.signedIn"; // "1" when a refresh cookie probably exists (no secret)

let state = { ready: false, session: null };
const listeners = new Set();

function store(fn) {
  try {
    fn();
  } catch {
    /* storage blocked (private mode): the session lasts until the tab closes */
  }
}

function emit(next) {
  state = next;
  listeners.forEach((fn) => fn());
}

export function getState() {
  return state;
}

export function getSession() {
  return state.session;
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function setSession(s) {
  store(() => {
    sessionStorage.removeItem(GUEST_KEY);
    localStorage.removeItem(HINT_KEY);
    if (s?.role === "guest") sessionStorage.setItem(GUEST_KEY, JSON.stringify(s));
    else if (s) localStorage.setItem(HINT_KEY, "1");
  });
  emit({ ready: true, session: s });
  return s;
}

export class ApiError extends Error {
  constructor(message, status, retryAfter) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function raw(path, { body, method = body !== undefined ? "POST" : "GET", token } = {}) {
  const headers = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers,
    credentials: "same-origin", // send the refresh cookie to /api/v1/auth
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = res.status === 204 ? null : await res.json().catch(() => null);
  if (!res.ok) {
    const msg = data?.detail || `Something went wrong (error ${res.status}). Please try again.`;
    throw new ApiError(msg, res.status, Number(res.headers.get("Retry-After")) || undefined);
  }
  return data;
}

// One refresh at a time, even if several requests hit 401 together.
let refreshing = null;
function refreshSession() {
  if (!refreshing) {
    refreshing = raw("/auth/refresh", { method: "POST" })
      .then(setSession)
      .catch((e) => {
        setSession(null); // refresh failed: the user must sign in again
        throw e;
      })
      .finally(() => (refreshing = null));
  }
  return refreshing;
}

/** Restore the session after a page load. Call once at startup. */
export async function bootstrap() {
  let guest = null;
  let hint = false;
  store(() => {
    guest = JSON.parse(sessionStorage.getItem(GUEST_KEY) || "null");
    hint = localStorage.getItem(HINT_KEY) === "1";
  });
  if (guest) return setSession(guest);
  if (hint) return refreshSession().catch(() => null);
  return setSession(null);
}

/** Authenticated request. Pass {auth: false} for public endpoints. */
export async function api(path, { auth = true, ...opts } = {}) {
  if (!auth) return raw(path, opts);
  try {
    return await raw(path, { ...opts, token: state.session?.access_token });
  } catch (e) {
    if (e.status !== 401) throw e;
    if (state.session?.role !== "researcher") {
      setSession(null); // guest token expired: back to the sign-in screen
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
    const wasResearcher = state.session?.role === "researcher";
    setSession(null); // clear client tokens immediately (FR1.4)
    if (wasResearcher) await raw("/auth/logout", { method: "POST" }).catch(() => {});
  },
};
