import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import AuthPage, { validateRegister } from "../pages/AuthPage.jsx";

function renderPage() {
  return render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}><AuthPage /></MemoryRouter>);
}

function mockFetch(status, body, headers = {}) {
  global.fetch = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } }),
  );
}

async function signIn() {
  await userEvent.type(screen.getByLabelText("Email or username"), "alice");
  await userEvent.type(screen.getByPlaceholderText("Your password"), "wrongPass1");
  await userEvent.click(screen.getByRole("button", { name: "Sign In" }));
}

afterEach(() => vi.restoreAllMocks());

describe("validateRegister (same rules as the server)", () => {
  it("accepts a valid form", () => {
    expect(validateRegister({ email: "a@b.org", username: "diver_1", password: "ocean1234" })).toEqual({});
  });
  it("flags each bad field with a readable message", () => {
    const e = validateRegister({ email: "nope", username: "a b", password: "short" });
    expect(e.email).toMatch(/valid email/);
    expect(e.username).toMatch(/3-30 characters/);
    expect(e.password).toMatch(/at least 8 characters/);
  });
});

describe("M1 screen", () => {
  it("shows both cards and the guest button", () => {
    renderPage();
    expect(screen.getByRole("heading", { name: "Sign In" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Create Account" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue as Guest" })).toBeInTheDocument();
  });

  it("validates registration before calling the server", async () => {
    global.fetch = vi.fn();
    renderPage();
    await userEvent.click(screen.getByRole("button", { name: "Create Account" }));
    expect(screen.getByText("Please enter a valid email address.")).toBeInTheDocument();
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it("show/hide toggles the password field", async () => {
    renderPage();
    const input = screen.getByPlaceholderText("Your password");
    expect(input).toHaveAttribute("type", "password");
    const [toggle] = screen.getAllByRole("button", { name: "Show password" });
    await userEvent.click(toggle);
    expect(input).toHaveAttribute("type", "text");
    expect(toggle).toHaveAccessibleName("Hide password");
  });

  it("shows a live strength meter while typing a new password", async () => {
    renderPage();
    await userEvent.type(screen.getByPlaceholderText("Create password"), "Coral-Reef-2026!");
    expect(screen.getByText("Strong")).toBeInTheDocument();
  });

  it("shows the server message on a failed sign-in", async () => {
    mockFetch(401, { detail: "Incorrect email/username or password. Please check and try again." });
    renderPage();
    await signIn();
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect email/username or password");
  });

  it("shows the lockout message after too many attempts", async () => {
    mockFetch(429, { detail: "Too many failed sign-in attempts. Please wait 5 minutes and try again." },
      { "Retry-After": "300" });
    renderPage();
    await signIn();
    expect(await screen.findByRole("alert")).toHaveTextContent("wait 5 minutes");
  });
});
