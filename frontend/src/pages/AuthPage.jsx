// Mockup M1: Login & Registration (FR1.1 register, FR1.2 sign in, FR1.3 continue as Guest).
import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { auth } from "../api.js";

// Same rules as the server (backend/app/schemas/auth.py), checked here first for instant feedback.
function validateRegister({ email, username, password }) {
  const e = {};
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) e.email = "Please enter a valid email address.";
  if (!/^[A-Za-z0-9_]{3,30}$/.test(username.trim()))
    e.username = "Username must be 3-30 characters: letters, numbers or underscore.";
  if (password.length < 8 || !/[A-Za-z]/.test(password) || !/\d/.test(password))
    e.password = "Password must be at least 8 characters and contain a letter and a number.";
  return e;
}

function Field({ label, error, ...props }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input {...props} aria-invalid={!!error} />
      {error && <small className="field-error">{error}</small>}
    </label>
  );
}

function RegisterCard({ onDone }) {
  const [form, setForm] = useState({ email: "", username: "", password: "" });
  const [errors, setErrors] = useState({});
  const [serverError, setServerError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (ev) => setForm({ ...form, [k]: ev.target.value });

  async function submit(ev) {
    ev.preventDefault();
    const e = validateRegister(form);
    setErrors(e);
    setServerError("");
    if (Object.keys(e).length) return;
    setBusy(true);
    try {
      await auth.register(form.email.trim(), form.username.trim(), form.password);
      onDone();
    } catch (err) {
      setServerError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card auth-card" onSubmit={submit} noValidate>
      <h2>Create Account</h2>
      <p className="muted">Researchers get unlimited uploads and a saved processing history.</p>
      <Field label="Email" type="email" autoComplete="email" value={form.email} onChange={set("email")} error={errors.email} />
      <Field label="Username" autoComplete="username" value={form.username} onChange={set("username")} error={errors.username} />
      <Field label="Password" type="password" autoComplete="new-password" value={form.password} onChange={set("password")} error={errors.password} />
      {serverError && <p className="msg msg-error" role="alert">{serverError}</p>}
      <button className="btn btn-primary" disabled={busy}>{busy ? "Creating account…" : "Create Account"}</button>
    </form>
  );
}

function SignInCard({ onDone }) {
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(ev) {
    ev.preventDefault();
    if (!identifier.trim() || !password) {
      setError("Please enter your email or username and your password.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      await auth.login(identifier.trim(), password);
      onDone();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card auth-card" onSubmit={submit} noValidate>
      <h2>Sign In</h2>
      <p className="muted">Welcome back. Use your email or username.</p>
      <Field label="Email or username" autoComplete="username" value={identifier} onChange={(e) => setIdentifier(e.target.value)} />
      <Field label="Password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
      {error && <p className="msg msg-error" role="alert">{error}</p>}
      <button className="btn btn-primary" disabled={busy}>{busy ? "Signing in…" : "Sign In"}</button>
    </form>
  );
}

export default function AuthPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const [guestError, setGuestError] = useState("");
  const done = () => navigate(location.state?.from || "/", { replace: true });

  async function continueAsGuest() {
    setGuestError("");
    try {
      await auth.guest();
      done();
    } catch (err) {
      setGuestError(err.message);
    }
  }

  return (
    <main className="auth-page">
      <header className="auth-brand">
        <div className="logo" aria-hidden="true">HL</div>
        <h1>HydroLens</h1>
        <p>Underwater image enhancement and marine species detection in one step.</p>
      </header>
      <div className="auth-grid">
        <RegisterCard onDone={done} />
        <SignInCard onDone={done} />
      </div>
      <div className="guest-row">
        <button className="btn btn-ghost" onClick={continueAsGuest}>Continue as Guest</button>
        <p className="muted">Guests can process up to 10 images per hour. No history is saved.</p>
        {guestError && <p className="msg msg-error" role="alert">{guestError}</p>}
      </div>
    </main>
  );
}
