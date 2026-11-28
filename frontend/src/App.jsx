import { useEffect, useState } from "react";
import { api } from "./api.js";
import { SPECIES_COLORS } from "./constants.js";

// Phase 0 placeholder: proves frontend -> backend -> database wiring.
// Real screens (M1-M7) are built in the web track.
export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api("/health").then(setHealth).catch((e) => setError(e.message));
  }, []);

  return (
    <main className="container">
      <h1>HydroLens</h1>
      <p>Unified Underwater Image Enhancement and Marine Species Detection</p>
      <section className="card">
        <h2>System status</h2>
        {error && <p className="error">Backend unreachable: {error}</p>}
        {!health && !error && <p>Checking…</p>}
        {health && (
          <ul>
            <li>API: {health.status}</li>
            <li>Database: {health.database}</li>
            <li>Model: {health.model}</li>
          </ul>
        )}
      </section>
      <section className="card">
        <h2>Species</h2>
        <ul className="legend">
          {Object.entries(SPECIES_COLORS).map(([name, color]) => (
            <li key={name}>
              <span className="swatch" style={{ background: color }} /> {name}
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
