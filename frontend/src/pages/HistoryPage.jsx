// Mockup M6: Processing History and Archive (FR6.1-FR6.3), Researchers only (FR1.5).
// Retention extras (docs/data_retention.md): storage use with an 80% warning, delete an item,
// export the whole history as a ZIP. Items whose enhanced image left the cache are rebuilt on View.
// Level-up: tick several cards to export or delete them together.
import { Archive, CheckCircle2, Eye, FileSpreadsheet, Loader2, Search, Trash2, UploadCloud, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { api, downloadFile } from "../api.js";
import { cap } from "../components/DetectionOverlay.jsx";
import { SPECIES_COLORS } from "../constants.js";
import { useAuthImage } from "../hooks.js";
import { useSession } from "../session.js";

const PAGE_SIZE = 24;
export const FILTERS = [
  ["all", "All"],
  ["completed", "Enhanced"],
  ["failed", "Failed"],
  ["in_progress", "In progress"],
];
const STATUS_LABEL = { completed: "Enhanced", failed: "Failed", queued: "Queued", processing: "Processing" };

export function statusLabel(status) {
  return STATUS_LABEL[status] || status;
}

export function formatBytes(n) {
  if (!n) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  const v = n / 1024 ** i;
  return `${v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)} ${units[i]}`;
}

export function formatDate(iso) {
  return new Date(iso).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
}

export function historyQuery({ page = 1, status = "all", q = "" }) {
  const p = new URLSearchParams({ page: String(page), page_size: String(PAGE_SIZE) });
  if (status !== "all") p.set("status", status);
  if (q.trim()) p.set("q", q.trim());
  return `/history?${p}`;
}

function useDebounced(value, ms = 300) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export function HistoryCard({ item, onDelete, selected = false, onToggle }) {
  const thumb = useAuthImage(item.thumbnail_url);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const done = item.status === "completed";
  const when = formatDate(item.processed_at || item.created_at);
  const dets = done ? `${item.num_detections} detection${item.num_detections === 1 ? "" : "s"}` : statusLabel(item.status);

  async function remove() {
    setBusy(true);
    try {
      await onDelete(item);
    } finally {
      setBusy(false);
      setConfirming(false);
    }
  }

  return (
    <article className={`h-card${selected ? " is-selected" : ""}`} aria-label={item.file_name}>
      <div className="h-thumb">
        {onToggle && (
          <label className="h-check" title="Select">
            <input type="checkbox" checked={selected} onChange={() => onToggle(item)}
                   aria-label={`Select ${item.file_name}`} />
          </label>
        )}
        {thumb.url ? <img src={thumb.url} alt="" /> : <span className="h-thumb-ph" aria-hidden="true" />}
      </div>
      <div className="h-body">
        <div className="h-title">
          <span className="file-name" title={item.file_name}>{item.file_name}</span>
          <span className={`status status-${item.status}`}>{statusLabel(item.status).toUpperCase()}</span>
        </div>
        <p className="h-meta">
          {when} • {dets}
          {item.batch_name && <> • <span title="Batch">{item.batch_name}</span></>}
        </p>
        {done && Object.keys(item.species).length > 0 && (
          <ul className="h-species" aria-label="Species found">
            {Object.entries(item.species).map(([name, n]) => (
              <li key={name}>
                <span className="dot" style={{ background: SPECIES_COLORS[name] }} /> {cap(name)} {n}
              </li>
            ))}
          </ul>
        )}
        {item.status === "failed" && item.error_message && <p className="h-error">{item.error_message}</p>}
        {confirming ? (
          <div className="h-actions" role="group" aria-label="Confirm delete">
            <span className="small grow">Delete this image and its results?</span>
            <button className="btn btn-sm btn-danger" onClick={remove} disabled={busy}>
              {busy ? <Loader2 size={14} className="spin" /> : <Trash2 size={14} />} Delete
            </button>
            <button className="btn btn-sm btn-dark" onClick={() => setConfirming(false)} disabled={busy}>Cancel</button>
          </div>
        ) : (
          <div className="h-actions">
            {done ? (
              <Link className="btn btn-outline btn-sm grow" to={`/results/${item.id}`}
                    title={item.enhanced_cached ? undefined : "The enhanced image is rebuilt when you open it"}>
                <Eye size={15} aria-hidden="true" /> View
              </Link>
            ) : (
              <span className="grow" />
            )}
            {!["queued", "processing"].includes(item.status) && (
              <button className="icon-btn boxed" onClick={() => setConfirming(true)} aria-label={`Delete ${item.file_name}`}
                      title="Delete">
                <Trash2 size={16} />
              </button>
            )}
          </div>
        )}
      </div>
    </article>
  );
}

function UsageBar({ usage }) {
  if (!usage) return null;
  const pct = Math.min(100, usage.percent);
  return (
    <div className={`usage${usage.warning ? " is-warn" : ""}`}>
      <div className="usage-row">
        <span>{formatBytes(usage.used_bytes)} of {formatBytes(usage.quota_bytes)} used</span>
        <span className="muted small">kept {usage.retention_years} years</span>
      </div>
      <div className="progress" role="progressbar" aria-label="Storage used" aria-valuenow={Math.round(pct)}
           aria-valuemin={0} aria-valuemax={100}>
        <span style={{ width: `${Math.max(pct, usage.used_bytes ? 1 : 0)}%` }} />
      </div>
    </div>
  );
}

function Locked() {
  return (
    <>
      <h1>History</h1>
      <section className="card locked">
        <h2>🔒 History needs an account</h2>
        <p>Guests have no saved history. Create a free Researcher account to keep every result.</p>
        <Link className="btn btn-primary" to="/login">Create an account</Link>
      </section>
    </>
  );
}

export default function HistoryPage() {
  const session = useSession();
  const location = useLocation();
  const [status, setStatus] = useState("all");
  const [search, setSearch] = useState("");
  const q = useDebounced(search);
  const [data, setData] = useState({ items: [], total: 0, page: 0, pages: 1 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState(location.state?.notice || "");
  const [reporting, setReporting] = useState(false);
  const [usage, setUsage] = useState(null);
  const [exporting, setExporting] = useState(false);
  const [selected, setSelected] = useState(() => new Map()); // id -> item
  const [confirmBulk, setConfirmBulk] = useState(false);
  const [bulkBusy, setBulkBusy] = useState("");
  const request = useRef(0);
  const isGuest = session?.role === "guest";

  const load = useCallback(async (page, replace) => {
    const ticket = ++request.current; // ignore answers to older searches
    setLoading(true);
    setError("");
    try {
      const body = await api(historyQuery({ page, status, q }));
      if (ticket !== request.current) return;
      setData((prev) => ({ ...body, items: replace ? body.items : [...prev.items, ...body.items] }));
    } catch (e) {
      if (ticket === request.current) setError(e.message);
    } finally {
      if (ticket === request.current) setLoading(false);
    }
  }, [status, q]);

  const refreshUsage = useCallback(() => api("/history/usage").then(setUsage).catch(() => {}), []);

  useEffect(() => {
    if (!isGuest) load(1, true);
    setSelected(new Map());
    setConfirmBulk(false);
  }, [load, isGuest]);
  useEffect(() => {
    if (!isGuest) refreshUsage();
  }, [refreshUsage, isGuest]);

  if (isGuest) return <Locked />;

  async function remove(item) {
    try {
      await api(`/history/${item.id}`, { method: "DELETE" });
      setData((d) => ({ ...d, items: d.items.filter((i) => i.id !== item.id), total: d.total - 1 }));
      setSelected((prev) => {
        const next = new Map(prev);
        next.delete(item.id);
        return next;
      });
      setNotice(`${item.file_name} was deleted.`);
      refreshUsage();
    } catch (e) {
      setError(e.message);
    }
  }

  function toggle(item) {
    setConfirmBulk(false);
    setSelected((prev) => {
      const next = new Map(prev);
      if (next.has(item.id)) next.delete(item.id);
      else next.set(item.id, item);
      return next;
    });
  }

  function selectAllShown() {
    setSelected(new Map(data.items.map((i) => [i.id, i])));
  }

  async function exportSelected() {
    setBulkBusy("export");
    setNotice("");
    setError("");
    try {
      const day = new Date().toISOString().slice(0, 10).replaceAll("-", "");
      await downloadFile(`/api/v1/history/export?ids=${[...selected.keys()].join(",")}`, `hydrolens_selection_${day}.zip`);
      setNotice(`${selected.size} item${selected.size === 1 ? "" : "s"} downloaded as a ZIP file.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBulkBusy("");
    }
  }

  async function deleteSelected() {
    setBulkBusy("delete");
    setNotice("");
    setError("");
    try {
      const res = await api("/history/delete", { body: { ids: [...selected.keys()] } });
      const gone = new Set(res.deleted);
      setData((d) => ({ ...d, items: d.items.filter((i) => !gone.has(i.id)), total: d.total - gone.size }));
      setSelected(new Map([...selected].filter(([id]) => !gone.has(id))));
      setNotice(`${gone.size} item${gone.size === 1 ? " was" : "s were"} deleted.`);
      if (res.skipped.length) {
        setError(res.skipped.map((s) => `${selected.get(s.id)?.file_name || s.id}: ${s.reason}`).join(" "));
      }
      refreshUsage();
    } catch (e) {
      setError(e.message);
    } finally {
      setBulkBusy("");
      setConfirmBulk(false);
    }
  }

  async function speciesReport() {
    setReporting(true);
    setError("");
    try {
      const day = new Date().toISOString().slice(0, 10).replaceAll("-", "");
      await downloadFile("/api/v1/history/report.csv", `hydrolens_species_report_${day}.csv`);
    } catch (e) {
      setError(e.message);
    } finally {
      setReporting(false);
    }
  }

  async function exportAll() {
    setExporting(true);
    setNotice("");
    setError("");
    try {
      const day = new Date().toISOString().slice(0, 10).replaceAll("-", "");
      await downloadFile("/api/v1/history/export", `hydrolens_history_${day}.zip`);
      setNotice("Your whole history was downloaded as a ZIP file.");
    } catch (e) {
      setError(e.message);
    } finally {
      setExporting(false);
    }
  }

  const filtered = status !== "all" || q.trim();
  const more = data.page < data.pages;

  return (
    <>
      <header className="page-head history-head">
        <div>
          <h1>History</h1>
          <p className="muted">
            {data.total} processed image{data.total === 1 ? "" : "s"}{filtered ? " match" : ""}, newest first.
          </p>
        </div>
        <div className="history-tools">
          <UsageBar usage={usage} />
          <button className="btn btn-outline" onClick={speciesReport} disabled={reporting || !usage?.images}
            title="One row per image with the count of each species (FR6.7)">
            {reporting ? <Loader2 size={16} className="spin" /> : <FileSpreadsheet size={16} />} Species CSV
          </button>
          <button className="btn btn-dark" onClick={exportAll} disabled={exporting || !usage?.images}>
            {exporting ? <Loader2 size={16} className="spin" /> : <Archive size={16} />} Export all (ZIP)
          </button>
        </div>
      </header>

      {usage?.warning && (
        <p className="msg msg-warn" role="status">
          You have used {Math.round(usage.percent)}% of your {formatBytes(usage.quota_bytes)} storage. Export and delete
          old items to free space.
        </p>
      )}
      {notice && <p className="msg msg-ok" role="status"><CheckCircle2 size={16} /> {notice}</p>}
      {error && <p className="msg msg-error" role="alert">{error}</p>}

      <div className="history-filters">
        <label className="search">
          <Search size={16} aria-hidden="true" />
          <input type="search" placeholder="Search by file name" value={search} aria-label="Search by file name"
                 onChange={(e) => setSearch(e.target.value)} maxLength={100} />
        </label>
        <div className="segmented" role="tablist" aria-label="Filter by status">
          {FILTERS.map(([key, label]) => (
            <button key={key} role="tab" aria-selected={status === key} onClick={() => setStatus(key)}>{label}</button>
          ))}
        </div>
      </div>

      {!loading && data.items.length === 0 && !error && (
        <section className="card empty-history">
          {filtered ? (
            <p className="muted">No images match. Try another name or filter.</p>
          ) : (
            <>
              <UploadCloud size={32} className="accent" aria-hidden="true" />
              <h2>No processed images yet</h2>
              <p className="muted">Every image you process is saved here, so you can reopen its results at any time.</p>
              <Link className="btn btn-primary" to="/upload">Upload an image</Link>
            </>
          )}
        </section>
      )}

      {selected.size > 0 && (
        <div className="bulk-bar" role="toolbar" aria-label="Selected items">
          <b>{selected.size} selected</b>
          {selected.size < data.items.length && (
            <button className="btn btn-sm btn-dark" onClick={selectAllShown}>Select all {data.items.length} shown</button>
          )}
          <span className="grow" />
          {confirmBulk ? (
            <>
              <span className="small">Delete {selected.size} item{selected.size === 1 ? "" : "s"} and their results?</span>
              <button className="btn btn-sm btn-danger" onClick={deleteSelected} disabled={!!bulkBusy}>
                {bulkBusy === "delete" ? <Loader2 size={14} className="spin" /> : <Trash2 size={14} />} Delete
              </button>
              <button className="btn btn-sm btn-dark" onClick={() => setConfirmBulk(false)} disabled={!!bulkBusy}>Cancel</button>
            </>
          ) : (
            <>
              <button className="btn btn-sm btn-dark" onClick={exportSelected} disabled={!!bulkBusy}>
                {bulkBusy === "export" ? <Loader2 size={14} className="spin" /> : <Archive size={14} />} Export selected
              </button>
              <button className="btn btn-sm btn-danger" onClick={() => setConfirmBulk(true)} disabled={!!bulkBusy}>
                <Trash2 size={14} /> Delete selected
              </button>
              <button className="icon-btn" onClick={() => setSelected(new Map())} aria-label="Clear selection" title="Clear selection">
                <X size={16} />
              </button>
            </>
          )}
        </div>
      )}

      <div className="history-grid">
        {data.items.map((item) => (
          <HistoryCard key={item.id} item={item} onDelete={remove} selected={selected.has(item.id)} onToggle={toggle} />
        ))}
      </div>

      {loading && <p className="muted center"><Loader2 size={16} className="spin" /> Loading history…</p>}
      {!loading && more && (
        <div className="center">
          <button className="btn btn-outline" onClick={() => load(data.page + 1, false)}>Load more</button>
        </div>
      )}
      {usage && (
        <p className="muted small retention-note">
          Results are kept for {usage.retention_years} years. To save space, the enhanced image of an item you have
          not opened for {usage.enhanced_cache_days} days is rebuilt when you view it, identical to the original
          result, and original uploads are removed after {usage.original_retention_days} days (the processed image is
          kept).
        </p>
      )}
    </>
  );
}
