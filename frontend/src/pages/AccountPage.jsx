// Account details and "delete my account" (level-up; docs/data_retention.md promises users can remove
// all of their data). Needs the password again and a tick-box, then signs out.
import { AlertTriangle, Loader2, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, setSession } from "../api.js";
import { useSession } from "../session.js";
import { formatBytes } from "./HistoryPage.jsx";

export default function AccountPage() {
  const session = useSession();
  const navigate = useNavigate();
  const [usage, setUsage] = useState(null);
  const [password, setPassword] = useState("");
  const [sure, setSure] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const isGuest = session?.role === "guest";

  useEffect(() => {
    if (!isGuest) api("/history/usage").then(setUsage).catch(() => {});
  }, [isGuest]);

  if (isGuest) {
    return (
      <>
        <h1>Account</h1>
        <section className="card locked">
          <h2>You are using HydroLens as a Guest</h2>
          <p>Guests have no account. Everything you upload is deleted automatically after 24 hours.</p>
          <Link className="btn btn-primary" to="/login">Create an account</Link>
        </section>
      </>
    );
  }

  const user = session?.user;

  async function remove(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api("/auth/me", { method: "DELETE", body: { password } });
      setSession(null);
      navigate("/login", { replace: true, state: { notice: "Your account and all of its data were deleted." } });
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }

  return (
    <>
      <h1>Account</h1>
      <section className="card account-card">
        <dl className="account-list">
          <dt>Username</dt><dd>{user?.username}</dd>
          <dt>Email</dt><dd>{user?.email}</dd>
          <dt>Member since</dt>
          <dd>{user?.created_at && new Date(user.created_at).toLocaleDateString("en-GB", { day: "2-digit", month: "long", year: "numeric" })}</dd>
          <dt>History</dt>
          <dd>{usage ? `${usage.images} image${usage.images === 1 ? "" : "s"}, ${formatBytes(usage.used_bytes)}` : "…"}</dd>
        </dl>
        <p className="muted small">
          Want a copy first? <Link to="/history">Export your whole history</Link> as a ZIP file.
        </p>
      </section>

      <section className="card danger-zone">
        <h2><AlertTriangle size={18} aria-hidden="true" /> Delete account</h2>
        <p className="muted">
          This permanently deletes your account, every image, result and batch, and signs you out. It cannot be undone.
        </p>
        {error && <p className="msg msg-error" role="alert">{error}</p>}
        <form onSubmit={remove}>
          <div className="field">
            <label htmlFor="del-pw">Your password</label>
            <input id="del-pw" type="password" autoComplete="current-password" value={password}
                   onChange={(e) => setPassword(e.target.value)} />
          </div>
          <label className="check">
            <input type="checkbox" checked={sure} onChange={(e) => setSure(e.target.checked)} />
            I understand that all of my data will be deleted permanently.
          </label>
          <button className="btn btn-danger" type="submit" disabled={busy || !sure || !password}>
            {busy ? <Loader2 size={16} className="spin" /> : <Trash2 size={16} />} Delete my account
          </button>
        </form>
      </section>
    </>
  );
}
