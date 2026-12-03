// M6 Processing History (FR6.1-FR6.3) and retention UI.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { setSession } from "../api.js";
import HistoryPage, { HistoryCard, formatBytes, historyQuery, statusLabel } from "../pages/HistoryPage.jsx";

const item = (over = {}) => ({
  id: 7, file_name: "reef_sample_04.jpg", status: "completed", created_at: "2026-10-22T10:00:00Z",
  processed_at: "2026-10-22T10:00:05Z", num_detections: 4, avg_confidence: 0.9,
  species: { echinus: 3, starfish: 1 }, model_version: "stub", batch_name: null, error_message: null,
  thumbnail_url: "/api/v1/images/7/thumbnail", enhanced_cached: true, ...over,
});

function json(body, status = 200) {
  return Promise.resolve(new Response(status === 204 ? null : JSON.stringify(body), { status }));
}

afterEach(() => {
  vi.restoreAllMocks();
  setSession(null);
});

describe("history helpers", () => {
  it("formats sizes and statuses like the mockup", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(10 * 1024 ** 3)).toBe("10.0 GB");
    expect(statusLabel("completed")).toBe("Enhanced");
    expect(statusLabel("failed")).toBe("Failed");
  });
  it("builds the page query; 'all' and blank search are left out", () => {
    expect(historyQuery({ page: 2 })).toBe("/history?page=2&page_size=24");
    expect(historyQuery({ status: "failed", q: " reef " })).toBe("/history?page=1&page_size=24&status=failed&q=reef");
  });
});

describe("HistoryCard (FR6.2, FR6.3)", () => {
  it("shows name, status, date, detections and species, and links View to the full result", () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise(() => {})); // thumbnail never loads
    render(<MemoryRouter><HistoryCard item={item()} onDelete={() => {}} /></MemoryRouter>);
    expect(screen.getByText("reef_sample_04.jpg")).toBeInTheDocument();
    expect(screen.getByText("ENHANCED")).toBeInTheDocument();
    expect(screen.getByText(/22 Oct 2026 • 4 detections/)).toBeInTheDocument();
    expect(screen.getByText(/Echinus 3/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /View/ })).toHaveAttribute("href", "/results/7");
  });
  it("failed items show the reason and no View button", () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise(() => {}));
    render(<MemoryRouter><HistoryCard item={item({ status: "failed", num_detections: null, species: {},
      error_message: "Processing failed." })} onDelete={() => {}} /></MemoryRouter>);
    expect(screen.getByText("FAILED")).toBeInTheDocument();
    expect(screen.getByText("Processing failed.")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /View/ })).toBeNull();
  });
  it("asks before deleting", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise(() => {}));
    const onDelete = vi.fn().mockResolvedValue();
    render(<MemoryRouter><HistoryCard item={item()} onDelete={onDelete} /></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Delete reef_sample_04.jpg" }));
    expect(onDelete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /^Delete$/ }));
    await waitFor(() => expect(onDelete).toHaveBeenCalledWith(expect.objectContaining({ id: 7 })));
  });
});

describe("HistoryPage", () => {
  it("is locked for Guests (FR1.5) and never calls the API", () => {
    const f = vi.spyOn(globalThis, "fetch");
    setSession({ role: "guest", access_token: "g" });
    render(<MemoryRouter><HistoryPage /></MemoryRouter>);
    expect(screen.getByText(/History needs an account/)).toBeInTheDocument();
    expect(f).not.toHaveBeenCalled();
  });
  it("lists items, warns at 80% storage, and removes a deleted item", async () => {
    setSession({ role: "researcher", access_token: "t", user: { username: "alice" } });
    const usage = { images: 2, used_bytes: 8.5 * 1024 ** 3, quota_bytes: 10 * 1024 ** 3, percent: 85, warning: true,
      retention_years: 5, enhanced_cache_days: 90, original_retention_days: 30 };
    const page = { items: [item(), item({ id: 8, file_name: "deep.jpg" })], total: 2, page: 1, page_size: 24, pages: 1 };
    const f = vi.spyOn(globalThis, "fetch").mockImplementation((url, opts = {}) => {
      if (url.includes("/thumbnail")) return new Promise(() => {});
      if (url.endsWith("/history/usage")) return json(usage);
      if (opts.method === "DELETE") return json(null, 204);
      return json(page);
    });
    render(<MemoryRouter><HistoryPage /></MemoryRouter>);
    expect(await screen.findByText("deep.jpg")).toBeInTheDocument();
    expect(screen.getByText(/2 processed images, newest first/)).toBeInTheDocument();
    expect(await screen.findByText(/You have used 85%/)).toBeInTheDocument();
    expect(f.mock.calls.some(([u]) => u === "/api/v1/history?page=1&page_size=24")).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Delete deep.jpg" }));
    fireEvent.click(screen.getByRole("button", { name: /^Delete$/ }));
    expect(await screen.findByText("deep.jpg was deleted.")).toBeInTheDocument();
    expect(screen.queryByRole("article", { name: "deep.jpg" })).toBeNull();
    expect(f.mock.calls.some(([u, o]) => u === "/api/v1/history/8" && o?.method === "DELETE")).toBe(true);
  });
});

describe("App routing", () => {
  it("/history renders the History page inside the app shell", async () => {
    const { default: App } = await import("../App.jsx");
    setSession({ role: "guest", access_token: "g" });
    render(<MemoryRouter initialEntries={["/history"]}><App /></MemoryRouter>);
    expect(await screen.findByText(/History needs an account/)).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Main" })).toBeInTheDocument();
  });
});
