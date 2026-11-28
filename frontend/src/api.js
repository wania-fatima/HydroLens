// Thin wrapper around fetch for the HydroLens REST API (/api/v1).
const BASE = "/api/v1";

export async function api(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new Error(body?.detail || `Request failed (${res.status})`);
  return body;
}
