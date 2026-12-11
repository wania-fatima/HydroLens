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

// ---------------------------------------------------------------- Module 2: upload with progress
/**
 * Upload one image. fetch() cannot report upload progress, so this uses XMLHttpRequest (FR3.7).
 * Returns {promise, abort}. onProgress gets {loaded, total, percent, secondsLeft}.
 */
export function uploadImage(file, onProgress, { batchId } = {}) {
  let xhr;
  let aborted = false;
  const send = (token) =>
    new Promise((resolve, reject) => {
      xhr = new XMLHttpRequest();
      xhr.open("POST", `${BASE}/images`);
      if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
      const t0 = performance.now();
      xhr.upload.onprogress = (e) => {
        if (!e.lengthComputable) return;
        const elapsed = (performance.now() - t0) / 1000;
        const rate = e.loaded / Math.max(elapsed, 0.05);
        onProgress?.({
          loaded: e.loaded,
          total: e.total,
          percent: Math.round((e.loaded / e.total) * 100),
          secondsLeft: rate > 0 ? Math.max(0, Math.ceil((e.total - e.loaded) / rate)) : null,
        });
      };
      xhr.onload = () => {
        let data = null;
        try {
          data = JSON.parse(xhr.responseText);
        } catch {
          /* empty body */
        }
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else reject(new ApiError(data?.detail || `Upload failed (error ${xhr.status}). Please try again.`, xhr.status));
      };
      xhr.onerror = () => reject(new ApiError("Network error. Check your connection and try again.", 0));
      xhr.onabort = () => reject(new ApiError("Upload cancelled.", -1));
      const form = new FormData();
      form.append("file", file);
      if (batchId != null) form.append("batch_id", String(batchId));
      xhr.send(form);
    });

  const promise = send(state.session?.access_token).catch(async (e) => {
    if (e.status !== 401 || aborted || state.session?.role !== "researcher") throw e;
    const s = await refreshSession(); // access token expired mid-session: renew once and retry
    return send(s.access_token);
  });
  return {
    promise,
    abort: () => {
      aborted = true;
      xhr?.abort();
    },
  };
}

/** Image endpoints need the Bearer token, which <img src> cannot send: fetch as a blob URL. */
export async function fetchImageUrl(path) {
  const get = (token) =>
    fetch(path, { headers: token ? { Authorization: `Bearer ${token}` } : {}, credentials: "same-origin" });
  let res = await get(state.session?.access_token);
  if (res.status === 401 && state.session?.role === "researcher") {
    const s = await refreshSession();
    res = await get(s.access_token);
  }
  if (!res.ok) throw new ApiError("Could not load the file. Please try again.", res.status);
  return URL.createObjectURL(await res.blob());
}

/** One-click download of an authenticated file (FR7.2, FR7.3). */
export async function downloadFile(path, filename) {
  const url = await fetchImageUrl(path);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- Module 1 actions
// A Guest who registers or signs in sends the Guest token, so the server moves the Guest's results
// into the account (FR1.7). The answer's claimed_images says how many were kept.
const guestToken = () => (state.session?.role === "guest" ? state.session.access_token : undefined);

export const auth = {
  register: (email, username, password) =>
    raw("/auth/register", { body: { email, username, password }, token: guestToken() }).then(setSession),
  login: (identifier, password) =>
    raw("/auth/login", { body: { identifier, password }, token: guestToken() }).then(setSession),
  guest: () => raw("/auth/guest", { body: {} }).then(setSession),
  async logout() {
    const wasResearcher = state.session?.role === "researcher";
    setSession(null); // clear client tokens immediately (FR1.4)
    if (wasResearcher) await raw("/auth/logout", { method: "POST" }).catch(() => {});
  },
};
