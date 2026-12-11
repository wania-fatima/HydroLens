// Shared sidebar on every screen after sign-in (UI-2): Dashboard, Upload, Batch Processing,
// History, then Support and the user card with Logout (FR1.4). Batch Processing and History are locked
// for Guests (FR1.5, FR4.1).
import { FileUp, History, LayoutDashboard, Layers, LifeBuoy, Lock, LogOut } from "lucide-react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { auth } from "../api.js";
import { useSession } from "../session.js";
import Logo from "./Logo.jsx";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/upload", label: "Upload", icon: FileUp },
  { to: "/batch", label: "Batch Processing", icon: Layers, researcherOnly: true },
  { to: "/history", label: "History", icon: History, researcherOnly: true },
];

function initials(name = "") {
  return name.slice(0, 2).toUpperCase();
}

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
        <div className="brand"><Logo size={24} /></div>
        <nav aria-label="Main">
          {NAV.map(({ to, label, icon: Icon, end, researcherOnly }) => {
            const locked = researcherOnly && isGuest;
            return (
              <NavLink key={to} to={to} end={end} className={`nav-link${locked ? " is-locked" : ""}`}>
                <Icon size={18} aria-hidden="true" />
                <span>{label}</span>
                {locked && (
                  <span className="lock-tag" title="Researchers only">
                    <Lock size={12} aria-hidden="true" /> Researchers only
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>
        <div className="sidebar-bottom">
          <NavLink to="/support" className="nav-link">
            <LifeBuoy size={18} aria-hidden="true" /> <span>Support</span>
          </NavLink>
          <div className="user-card">
            <div className="user-row">
              <div className="avatar" aria-hidden="true">{isGuest ? "G" : initials(session?.user?.username)}</div>
              <div className="user-meta">
                <NavLink to="/account" className="user-link" title="Account">
                  <strong>{isGuest ? "Guest" : session?.user?.username}</strong>
                </NavLink>
                <small>{isGuest ? "Active Session" : "Researcher"}</small>
              </div>
              {isGuest && <span className="badge">Guest</span>}
            </div>
            <button className="btn btn-dark btn-block" onClick={logout}>
              <LogOut size={16} aria-hidden="true" /> Logout
            </button>
          </div>
        </div>
      </aside>
      <main className="content">
        <Outlet />
      </main>
    </div>
  );
}
