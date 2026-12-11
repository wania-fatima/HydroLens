import { beforeEach, describe, expect, it, vi } from "vitest";

const json = (status, body) =>
  new Response(body === null ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const RESEARCHER = { access_token: "A1", role: "researcher", user: { username: "alice" }, expires_in: 900 };

let api;
beforeEach(async () => {
  vi.resetModules(); // fresh session store for every test
  api = await import("../api.js");
});

describe("session storage rules", () => {
  it("never writes a researcher's token to browser storage", async () => {
    global.fetch = vi.fn().mockResolvedValue(json(200, RESEARCHER));
    await api.auth.login("alice", "ocean1234");
    expect(api.getSession().access_token).toBe("A1"); // in memory
    const stored = JSON.stringify({ ...localStorage }) + JSON.stringify({ ...sessionStorage });
    expect(stored).not.toContain("A1");
    expect(localStorage.getItem("hydrolens.signedIn")).toBe("1"); // only a hint, no secret
  });

  it("keeps a guest session for this tab only", async () => {
    global.fetch = vi.fn().mockResolvedValue(json(200, { access_token: "G1", role: "guest", user: null }));
    await api.auth.guest();
    expect(JSON.parse(sessionStorage.getItem("hydrolens.guest")).access_token).toBe("G1");
  });

  it("restores a researcher after reload using the refresh cookie", async () => {
    localStorage.setItem("hydrolens.signedIn", "1");
    global.fetch = vi.fn().mockResolvedValue(json(200, RESEARCHER));
    await api.bootstrap();
    expect(global.fetch).toHaveBeenCalledWith("/api/v1/auth/refresh", expect.objectContaining({ method: "POST" }));
    expect(api.getState()).toMatchObject({ ready: true, session: { role: "researcher" } });
  });
});

describe("keeping guest results (FR1.7)", () => {
  it("sends the guest token when a guest registers, and none for a fresh sign-up", async () => {
    global.fetch = vi.fn().mockResolvedValue(json(200, { access_token: "G1", role: "guest", user: null }));
    await api.auth.guest();
    global.fetch = vi.fn().mockResolvedValue(json(201, { ...RESEARCHER, claimed_images: 2 }));
    const s = await api.auth.register("a@x.org", "alice", "ocean1234");
    expect(global.fetch.mock.calls[0][1].headers.Authorization).toBe("Bearer G1");
    expect(s.claimed_images).toBe(2);
    expect(sessionStorage.getItem("hydrolens.guest")).toBeNull(); // the guest session is over

    global.fetch = vi.fn().mockResolvedValue(json(200, RESEARCHER));
    await api.auth.login("alice", "ocean1234"); // signed in as a Researcher: nothing to claim
    expect(global.fetch.mock.calls[0][1].headers.Authorization).toBeUndefined();
  });
});

describe("silent renewal (FR1.6)", () => {
  it("renews once on 401 and retries with the new token", async () => {
    global.fetch = vi.fn()
      .mockResolvedValueOnce(json(200, RESEARCHER)) // login
      .mockResolvedValueOnce(json(401, { detail: "expired" })) // request with old token
      .mockResolvedValueOnce(json(200, { ...RESEARCHER, access_token: "A2" })) // refresh
      .mockResolvedValueOnce(json(200, { role: "researcher" })); // retry
    await api.auth.login("alice", "ocean1234");
    await expect(api.api("/auth/me")).resolves.toEqual({ role: "researcher" });
    expect(global.fetch.mock.calls[3][1].headers.Authorization).toBe("Bearer A2");
  });

  it("signs the user out when renewal fails", async () => {
    global.fetch = vi.fn()
      .mockResolvedValueOnce(json(200, RESEARCHER))
      .mockResolvedValueOnce(json(401, { detail: "expired" }))
      .mockResolvedValueOnce(json(401, { detail: "Your session has expired. Please sign in again." }));
    await api.auth.login("alice", "ocean1234");
    await expect(api.api("/auth/me")).rejects.toThrow("session has expired");
    expect(api.getSession()).toBeNull();
  });

  it("logout clears the session and tells the server", async () => {
    global.fetch = vi.fn().mockResolvedValueOnce(json(200, RESEARCHER)).mockResolvedValueOnce(json(204, null));
    await api.auth.login("alice", "ocean1234");
    await api.auth.logout();
    expect(api.getSession()).toBeNull();
    expect(global.fetch).toHaveBeenLastCalledWith("/api/v1/auth/logout", expect.objectContaining({ method: "POST" }));
  });
});
