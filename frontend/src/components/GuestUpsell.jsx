// Shown to Guests where a Researcher feature would be. Signing up from this tab keeps the Guest's
// results (FR1.7), so the card says so.
import { Lock } from "lucide-react";
import { Link, useLocation } from "react-router-dom";

export default function GuestUpsell({ title, children }) {
  const location = useLocation();
  return (
    <section className="card upsell">
      <h2><Lock size={18} aria-hidden="true" /> {title}</h2>
      <p className="muted">{children}</p>
      <ul className="upsell-list">
        <li>Unlimited uploads and batch processing</li>
        <li>Species count report per batch (CSV for Excel)</li>
        <li>Processing history kept for 5 years, with ZIP export</li>
      </ul>
      <p className="small muted">Your results from this guest session move into the new account.</p>
      <Link className="btn btn-primary" to="/login" state={{ from: location.pathname }}>Create a free account</Link>
    </section>
  );
}
