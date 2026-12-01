// Shared sidebar on every screen after sign-in (UI-2): Dashboard, Upload, Batch Processing,
// History, then Support and the user card with Logout (FR1.4). History is locked for Guests (FR1.5).
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { auth } from "../api.js";
import { useSession } from "../session.js";

const NAV = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/upload", label: "Upload" },
  { to: "/batch", label: "Batch Processing" },
  { to: "/history", label: "History", researcherOnly: true },
];

export default function Layout() {
  const session = useSession();
  const navigate = useNavigate();
  const isGuest = session?.role === "guest";

  async function logout() {
    await auth.logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo" aria-hidden="true">HL</div>
          <span>HydroLens</span>
        </div>
        <nav>
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end} className="nav-link">
              {item.label}
              {item.researcherOnly && isGuest && <span className="lock" title="Needs an account">🔒</span>}
            </NavLink>
          ))}
          <NavLink to="/support" className="nav-link nav-support">Support</NavLink>
        </nav>
        <div className="user-card">
          <div className="avatar" aria-hidden="true">{isGuest ? "G" : session?.user?.username?.[0]?.toUpperCase()}</div>
          <div className="user-meta">
            <strong>{isGuest ? "Guest" : session?.user?.username}</strong>
            <small>{isGuest ? "10 uploads / hour" : "Researcher"}</small>
          </div>
          <button className="btn btn-small" onClick={logout}>{isGuest ? "Exit" : "Logout"}</button>
        </div>
      </aside>
      <main className="content">
        <Outlet />
      </main>
    </div>
  );
}
