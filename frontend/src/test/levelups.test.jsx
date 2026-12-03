// M6 level-ups: Dashboard statistics, multi-select on History, account deletion.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getSession, setSession } from "../api.js";
import { ActivityChart, SpeciesBars, niceTicks } from "../components/HistoryStats.jsx";
import AccountPage from "../pages/AccountPage.jsx";
import HistoryPage from "../pages/HistoryPage.jsx";

const json = (body, status = 200) => Promise.resolve(new Response(status === 204 ? null : JSON.stringify(body), { status }));
const researcher = () => setSession({ role: "researcher", access_token: "t",
  user: { username: "alice", email: "alice@x.org", created_at: "2026-11-01T00:00:00Z" } });

afterEach(() => {
  vi.restoreAllMocks();
  setSession(null);
});

describe("Dashboard statistics", () => {
  it("axis ticks are clean whole numbers", () => {
    expect(niceTicks(0)).toEqual([0, 1]);
    expect(niceTicks(3)).toEqual([0, 1, 2, 3]);
    expect(niceTicks(7)).toEqual([0, 2, 4, 6, 8]);
    expect(niceTicks(180)).toEqual([0, 50, 100, 150, 200]);
  });
  it("species bars name and count every species (identity is never colour alone)", () => {
    render(<SpeciesBars species={{ holothurian: 0, echinus: 12, scallop: 3, starfish: 1 }} />);
    const rows = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(rows).toEqual(["Holothurian0", "Echinus12", "Scallop3", "Starfish1"]);
  });
  it("activity chart shows a day's value on hover or keyboard focus", () => {
    const daily = Array.from({ length: 30 }, (_, i) => ({ date: `2026-11-${String(i + 1).padStart(2, "0")}`, count: i === 4 ? 3 : 0 }));
    const { container } = render(<ActivityChart daily={daily} />);
    expect(container.querySelectorAll("path.col")).toHaveLength(1); // empty days draw no mark
    fireEvent.focus(screen.getByLabelText("5 Nov: 3 images"));
    expect(screen.getByRole("status")).toHaveTextContent("3 images5 Nov");
  });
});

describe("History multi-select", () => {
  it("deletes the selected items in one request and reports skipped ones", async () => {
    researcher();
    const item = (id, name) => ({ id, file_name: name, status: "completed", created_at: "2026-12-01T00:00:00Z",
      processed_at: "2026-12-01T00:00:00Z", num_detections: 1, avg_confidence: 0.9, species: {}, model_version: "s",
      batch_name: null, error_message: null, thumbnail_url: `/api/v1/images/${id}/thumbnail`, enhanced_cached: true });
    const calls = [];
    vi.spyOn(globalThis, "fetch").mockImplementation((url, opts = {}) => {
      calls.push([url, opts]);
      if (url.includes("/thumbnail")) return new Promise(() => {});
      if (url.endsWith("/history/usage")) return json({ images: 3, used_bytes: 10, quota_bytes: 100, percent: 10, warning: false,
        retention_years: 5, enhanced_cache_days: 90, original_retention_days: 30 });
      if (url.endsWith("/history/delete")) return json({ deleted: [1], skipped: [{ id: 2, reason: "Still in the processing queue." }] });
      return json({ items: [item(1, "a.jpg"), item(2, "b.jpg"), item(3, "c.jpg")], total: 3, page: 1, page_size: 24, pages: 1 });
    });
    render(<MemoryRouter><HistoryPage /></MemoryRouter>);
    fireEvent.click(await screen.findByLabelText("Select a.jpg"));
    fireEvent.click(screen.getByLabelText("Select b.jpg"));
    expect(screen.getByText("2 selected")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Delete selected/ }));
    fireEvent.click(screen.getByRole("button", { name: /^Delete$/ }));
    expect(await screen.findByText("1 item was deleted.")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("b.jpg: Still in the processing queue.");
    const del = calls.find(([u]) => u.endsWith("/history/delete"));
    expect(JSON.parse(del[1].body)).toEqual({ ids: [1, 2] });
    expect(screen.queryByRole("article", { name: "a.jpg" })).toBeNull();
    expect(screen.getByText("1 selected")).toBeInTheDocument(); // b.jpg stays selected
  });
});

describe("Account deletion", () => {
  function renderAccount() {
    return render(
      <MemoryRouter initialEntries={["/account"]}>
        <Routes>
          <Route path="/account" element={<AccountPage />} />
          <Route path="/login" element={<p>login screen</p>} />
        </Routes>
      </MemoryRouter>,
    );
  }
  it("needs the password and the tick-box, shows a wrong password, then signs out", async () => {
    researcher();
    let attempt = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation((url, opts = {}) => {
      if (url.endsWith("/history/usage")) return json({ images: 4, used_bytes: 2048, quota_bytes: 1, percent: 0, warning: false });
      if (opts.method === "DELETE") {
        attempt += 1;
        return attempt === 1 ? json({ detail: "Incorrect password. Your account was not deleted." }, 403) : json(null, 204);
      }
      return json({});
    });
    renderAccount();
    expect(screen.getByText("alice@x.org")).toBeInTheDocument();
    expect(await screen.findByText("4 images, 2.0 KB")).toBeInTheDocument();
    const button = screen.getByRole("button", { name: /Delete my account/ });
    expect(button).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Your password"), { target: { value: "wrong" } });
    expect(button).toBeDisabled(); // tick-box still needed
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(button);
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect password");
    expect(getSession()).not.toBeNull(); // a wrong password never signs out

    fireEvent.change(screen.getByLabelText("Your password"), { target: { value: "ocean1234" } });
    fireEvent.click(button);
    expect(await screen.findByText("login screen")).toBeInTheDocument();
    await waitFor(() => expect(getSession()).toBeNull());
  });
});
