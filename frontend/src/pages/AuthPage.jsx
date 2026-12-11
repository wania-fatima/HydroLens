// Mockup M1: Login & Registration (FR1.1 register, FR1.2 sign in, FR1.3 continue as Guest).
import { AlertCircle, Eye, EyeOff } from "lucide-react";
import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { auth } from "../api.js";
import Logo from "../components/Logo.jsx";
import HeroScene from "../components/HeroScene.jsx";
import { passwordStrength } from "../passwordStrength.js";

// Same rules as the server (backend/app/schemas/auth.py), checked here first for instant feedback.
export function validateRegister({ email, username, password }) {
  const e = {};
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) e.email = "Please enter a valid email address.";
  if (!/^[A-Za-z0-9_]{3,30}$/.test(username.trim()))
    e.username = "Username must be 3-30 characters: letters, numbers or underscore.";
  if (password.length < 8 || !/[A-Za-z]/.test(password) || !/\d/.test(password))
    e.password = "Password must be at least 8 characters and contain a letter and a number.";
  return e;
}

function Field({ label, error, id, children, ...props }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children || <input id={id} {...props} aria-invalid={!!error} aria-describedby={error ? `${id}-err` : undefined} />}
      {error && <small id={`${id}-err`} className="field-error">{error}</small>}
    </div>
  );
}

function PasswordInput({ id, value, onChange, autoComplete, placeholder, invalid, describedBy }) {
  const [show, setShow] = useState(false);
  return (
    <div className="pw-wrap">
      <input id={id} type={show ? "text" : "password"} value={value} onChange={onChange} autoComplete={autoComplete}
        placeholder={placeholder} aria-invalid={invalid} aria-describedby={describedBy} />
      <button type="button" className="pw-toggle" onClick={() => setShow(!show)}
        aria-label={show ? "Hide password" : "Show password"} aria-pressed={show}>
        {show ? <EyeOff size={18} /> : <Eye size={18} />}
      </button>
    </div>
  );
}

function StrengthMeter({ password }) {
  const s = passwordStrength(password);
  if (!password) return null;
  return (
    <div className="strength" data-score={s.score} aria-live="polite">
      <div className="strength-bars" aria-hidden="true">
        {[0, 1, 2, 3, 4].map((i) => <span key={i} className={i <= s.score ? "on" : ""} />)}
      </div>
      <small><b>{s.label}</b> · {s.hint}</small>
    </div>
  );
}

function ErrorMsg({ children }) {
  if (!children) return null;
  return (
    <p className="msg msg-error" role="alert">
      <AlertCircle size={16} aria-hidden="true" /> {children}
    </p>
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
      onDone(await auth.login(identifier.trim(), password));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function guest() {
    setError("");
    try {
      await auth.guest();
      onDone();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <form className="card auth-card" onSubmit={submit} noValidate aria-labelledby="signin-title">
      <h2 id="signin-title">Sign In</h2>
      <Field id="si-id" label="Email or username" autoComplete="username" placeholder="researcher@ocean.org"
        value={identifier} onChange={(e) => setIdentifier(e.target.value)} />
      <Field id="si-pw" label="Password">
        <PasswordInput id="si-pw" value={password} onChange={(e) => setPassword(e.target.value)}
          autoComplete="current-password" placeholder="Your password" />
      </Field>
      <ErrorMsg>{error}</ErrorMsg>
      <button className="btn btn-primary" disabled={busy}>{busy ? "Signing in…" : "Sign In"}</button>
      <button type="button" className="btn btn-outline" onClick={guest}>Continue as Guest</button>
      <p className="fine">Guests can process single images, up to 10 per hour. Results are deleted after 24 hours.</p>
    </form>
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
      onDone(await auth.register(form.email.trim(), form.username.trim(), form.password));
    } catch (err) {
      setServerError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card auth-card" onSubmit={submit} noValidate aria-labelledby="reg-title">
      <h2 id="reg-title">Create Account</h2>
      <Field id="rg-email" label="Email" type="email" autoComplete="email" placeholder="name@oceanics.org"
        value={form.email} onChange={set("email")} error={errors.email} />
      <Field id="rg-user" label="Username" autoComplete="username" placeholder="Choose username"
        value={form.username} onChange={set("username")} error={errors.username} />
      <Field id="rg-pw" label="Password" error={errors.password}>
        <PasswordInput id="rg-pw" value={form.password} onChange={set("password")} autoComplete="new-password"
          placeholder="Create password" invalid={!!errors.password} describedBy={errors.password ? "rg-pw-err" : undefined} />
      </Field>
      <StrengthMeter password={form.password} />
      <ErrorMsg>{serverError}</ErrorMsg>
      <button className="btn btn-primary" disabled={busy}>{busy ? "Creating account…" : "Create Account"}</button>
      <p className="fine">Researchers get unlimited uploads, batch processing, species reports and a saved history.
        Results from a guest session are kept.</p>
    </form>
  );
}

export default function AuthPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const done = (s) => {
    const kept = s?.claimed_images || 0;
    if (kept) { // FR1.7: the guest results are now in the history
      const notice = `${kept} result${kept === 1 ? "" : "s"} from your guest session ${kept === 1 ? "was" : "were"} saved to your history.`;
      navigate("/history", { replace: true, state: { notice } });
    } else navigate(location.state?.from || "/", { replace: true });
  };

  return (
    <main className="auth-page">
      <section className="auth-hero">
        <Logo size={26} />
        <h1>Marine Vision<br /><span className="accent">Redefined.</span></h1>
        <ul className="hero-points">
          <li>AI-powered enhancement</li>
          <li>Species detection</li>
          <li>Unified model architecture</li>
        </ul>
        {location.state?.notice && <p className="msg msg-ok" role="status">{location.state.notice}</p>}
        <div className="hero-art"><HeroScene /></div>
      </section>
      <div className="auth-cards">
        <SignInCard onDone={done} />
        <RegisterCard onDone={done} />
      </div>
    </main>
  );
}
