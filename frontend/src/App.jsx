import { useEffect, useState } from "react";
import { Link, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api.js";
import Layout from "./components/Layout.jsx";
import { SPECIES_COLORS } from "./constants.js";
import AuthPage from "./pages/AuthPage.jsx";
import BatchPage from "./pages/BatchPage.jsx";
import ComparePage from "./pages/ComparePage.jsx";
import ExportPage from "./pages/ExportPage.jsx";
import ResultPage from "./pages/ResultPage.jsx";
import UploadPage from "./pages/UploadPage.jsx";
import { Lock } from "lucide-react";
import { Droplet } from "./components/Logo.jsx";
import { useAuthState, useSession } from "./session.js";

// Signed-in screens only; anyone else goes to /login and comes back afterwards.
function RequireSession({ children }) {
  const session = useSession();
  const location = useLocation();
  if (!session) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return children;
}

function Dashboard() {
  const session = useSession();
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api("/health", { auth: false }).then(setHealth).catch((e) => setError(e.message));
  }, []);

  const name = session?.role === "guest" ? "Guest" : session?.user?.username;
  return (
    <>
      <h1>Welcome, {name}</h1>
      <p className="muted">Upload an underwater image to enhance it and detect marine species.</p>
      <div className="grid-2">
        <section className="card">
          <h2>System status</h2>
          {error && <p className="msg msg-error">Backend unreachable: {error}</p>}
          {!health && !error && <p>Checking…</p>}
          {health && (
            <ul className="status-list">
              <li>API: <b>{health.status}</b></li>
              <li>Database: <b>{health.database}</b></li>
              <li>Model: <b>{health.model}</b></li>
            </ul>
          )}
        </section>
        <section className="card">
          <h2>Species detected</h2>
          <ul className="legend">
            {Object.entries(SPECIES_COLORS).map(([species, color]) => (
              <li key={species}>
                <span className="swatch" style={{ background: color }} /> {species}
              </li>
            ))}
          </ul>
        </section>
      </div>
    </>
  );
}

function ComingSoon({ title, module }) {
  return (
    <>
      <h1>{title}</h1>
      <section className="card">
        <p className="muted">This screen is built in {module}.</p>
      </section>
    </>
  );
}

function History() {
  const session = useSession();
  if (session?.role === "guest") {
    // FR1.5: Guests cannot use processing history
    return (
      <>
        <h1>Processing History</h1>
        <section className="card locked">
          <h2>🔒 History needs an account</h2>
          <p>Guests have no saved history. Create a free Researcher account to keep every result.</p>
          <Link className="btn btn-primary" to="/login">Create an account</Link>
        </section>
      </>
    );
  }
  return <ComingSoon title="Processing History" module="Module 7 (M6)" />;
}

export default function App() {
  const { ready, session } = useAuthState();
  if (!ready) {
    return (
      <div className="splash" role="status" aria-label="Loading">
        <Droplet size={44} />
      </div>
    );
  }
  return (
    <Routes>
      {/* Guests may still open /login to create an account; Researchers are sent home */}
      <Route path="/login" element={session && session.role !== "guest" ? <Navigate to="/" replace /> : <AuthPage />} />
      <Route element={<RequireSession><Layout /></RequireSession>}>
        <Route index element={<Dashboard />} />
        <Route path="upload" element={<UploadPage />} />
        <Route path="results/:id" element={<ResultPage />} />
        <Route path="results/:id/compare" element={<ComparePage />} />
        <Route path="results/:id/export" element={<ExportPage />} />
        <Route path="batch" element={<BatchPage />} />
        <Route path="batch/:id" element={<BatchPage />} />
        <Route path="history" element={<History />} />
        <Route path="support" element={<ComingSoon title="Support" module="a later phase" />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
