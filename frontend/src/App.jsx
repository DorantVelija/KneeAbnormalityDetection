import { useCallback, useEffect, useRef, useState } from "react";

const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

function StatusPill({ health, error }) {
  if (error) return <span className="pill pill-rose">API offline</span>;
  if (!health) return <span className="pill">Connecting…</span>;
  const models = Object.keys(health.loaded_checkpoints || {});
  const ok = models.length > 0;
  return (
    <span className={`pill ${ok ? "pill-emerald" : "pill-rose"}`}>
      {ok ? `${models.join(" + ")} · ${health.device}` : "No checkpoints loaded"}
    </span>
  );
}

function DropZone({ onFile, busy }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  };

  return (
    <div
      className={`dropzone ${dragging ? "dragging" : ""} ${busy ? "busy" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
    >
      <input
        ref={inputRef}
        type="file"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
      <div className="dz-icon">⇪</div>
      <div className="dz-title">{busy ? "Analyzing study…" : "Drop an MRI slice or a .zip series"}</div>
      <div className="dz-sub">
        .jpg · .png · extensionless DICOM-export slices · .zip of a series (central 5 slices are used)
      </div>
    </div>
  );
}

function ImagePanel({ title, subtitle, src }) {
  return (
    <figure className="viewer">
      <figcaption>
        <span>{title}</span>
        {subtitle && <span className="muted">{subtitle}</span>}
      </figcaption>
      <div className="viewer-frame">{src ? <img src={src} alt={title} /> : <div className="placeholder">—</div>}</div>
    </figure>
  );
}

function ProbabilityBars({ predictions }) {
  return (
    <ul className="bars">
      {predictions.map((p, i) => {
        const pct = Math.round(p.probability * 1000) / 10;
        return (
          <li key={p.pathology} className={p.detected ? "is-detected" : ""}>
            <div className="bar-head">
              <span className="rank">{i + 1}</span>
              <span className="name">{p.pathology}</span>
              <span className={`badge ${p.detected ? "badge-rose" : "badge-emerald"}`}>
                {p.detected ? "DETECTED" : "NORMAL"}
              </span>
              <span className="value">{pct.toFixed(1)}%</span>
            </div>
            <div className="track">
              <div className="fill" style={{ width: `${pct}%` }} />
              <div className="threshold" style={{ left: `${p.threshold * 100}%` }} title={`Threshold ${p.threshold}`} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setHealth)
      .catch(() => setHealthError(true));
  }, []);

  const analyze = useCallback(async (file) => {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch(`${API_URL}/predict`, { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
      setResult(data);
    } catch (e) {
      setError(e.message || "Prediction failed");
    } finally {
      setBusy(false);
    }
  }, []);

  const gc = result?.gradcam;
  const detectedCount = result?.detected?.length ?? 0;

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>Knee MRI Abnormality Dashboard</h1>
          <p className="muted">ResNet50 + DenseNet121 soft-voting ensemble · 12 pathologies · Grad-CAM</p>
        </div>
        <StatusPill health={health} error={healthError} />
      </header>

      <main className="layout">
        <section className="panel">
          <DropZone onFile={analyze} busy={busy} />
          {error && <div className="alert">{error}</div>}

          {result && (
            <div className="summary">
              <div className="stat">
                <span className="stat-label">Input</span>
                <span className="stat-value">{result.input_type === "series_zip" ? "Series (.zip)" : "Single slice"}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Slices used</span>
                <span className="stat-value">
                  {result.num_slices_used}
                  <span className="muted"> / {result.num_files_received}</span>
                </span>
              </div>
              <div className="stat">
                <span className="stat-label">Findings</span>
                <span className={`stat-value ${detectedCount ? "rose" : "emerald"}`}>
                  {detectedCount ? `${detectedCount} detected` : "No abnormality"}
                </span>
              </div>
            </div>
          )}

          <div className="viewers">
            <ImagePanel
              title="Original Slice"
              subtitle={gc ? `middle slice of ${result.num_slices_used}` : ""}
              src={gc ? `data:image/png;base64,${gc.original_png_base64}` : null}
            />
            <ImagePanel
              title="Grad-CAM Overlay"
              subtitle={gc ? gc.pathology : ""}
              src={gc ? `data:image/png;base64,${gc.overlay_png_base64}` : null}
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>Pathology Probabilities</h2>
            <span className="muted small">marker = calibrated threshold</span>
          </div>
          {result ? (
            <ProbabilityBars predictions={result.predictions} />
          ) : (
            <p className="muted empty">Upload a study to see ranked probabilities for all 12 pathologies.</p>
          )}
          {result && <p className="disclaimer">{result.disclaimer}</p>}
        </section>
      </main>
    </div>
  );
}
