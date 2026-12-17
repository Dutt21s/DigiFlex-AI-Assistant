import { useEffect, useState } from "react";
import { Download, X, FileText, FileSpreadsheet, Presentation, Archive, File } from "lucide-react";

interface Props {
  url: string;       // e.g. /api/generated/resume.pdf
  filename: string;
  onClose: () => void;
}

type PreviewMode = "iframe" | "csv-table" | "server-preview" | "icon-only";

function ext(filename: string) {
  return filename.split(".").pop()?.toLowerCase() ?? "";
}

function previewMode(filename: string): PreviewMode {
  const e = ext(filename);
  if (e === "pdf" || e === "html" || e === "txt") return "iframe";
  if (e === "csv") return "csv-table";
  // Rendered to HTML by the backend (DFX-68).
  if (e === "docx" || e === "xlsx" || e === "pptx" || e === "zip") return "server-preview";
  return "icon-only";
}

function FileIcon({ filename }: { filename: string }) {
  const e = ext(filename);
  if (e === "xlsx" || e === "csv") return <FileSpreadsheet size={48} />;
  if (e === "pptx") return <Presentation size={48} />;
  if (e === "zip") return <Archive size={48} />;
  if (e === "docx" || e === "doc") return <FileText size={48} />;
  return <File size={48} />;
}

function CsvTable({ url }: { url: string }) {
  const [rows, setRows] = useState<string[][]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(url)
      .then((r) => r.text())
      .then((text) => {
        const lines = text.trim().split("\n").filter(Boolean);
        setRows(lines.map((l) => l.split(",")));
      })
      .catch(() => setError("Could not load CSV preview."));
  }, [url]);

  if (error) return <p className="fv-error">{error}</p>;
  if (!rows.length) return <p className="fv-loading">Loading…</p>;

  const [header, ...body] = rows;
  return (
    <div className="fv-table-wrap">
      <table className="fv-table">
        <thead>
          <tr>{header.map((h, i) => <th key={i}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {body.map((row, i) => (
            <tr key={i}>{row.map((cell, j) => <td key={j}>{cell}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function FileViewerDrawer({ url, filename, onClose }: Props) {
  const mode = previewMode(filename);

  return (
    <div className="fv-overlay" onClick={onClose}>
      <aside className="fv-drawer" onClick={(e) => e.stopPropagation()}>
        <div className="fv-header">
          <span className="fv-title" title={filename}>{filename}</span>
          <a
            className="btn btn-sm fv-download-btn"
            href={url}
            download={filename}
            onClick={(e) => e.stopPropagation()}
          >
            <Download size={14} /> Download
          </a>
          <button className="icon-button fv-close" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="fv-body">
          {mode === "iframe" && (
            <iframe
              className="fv-iframe"
              src={url}
              title={filename}
              sandbox="allow-same-origin allow-scripts"
            />
          )}
          {mode === "csv-table" && <CsvTable url={url} />}
          {mode === "server-preview" && (
            // Script-free HTML from /preview; an empty sandbox blocks scripts,
            // forms and same-origin access entirely.
            <iframe
              className="fv-iframe"
              src={`${url}/preview`}
              title={`Preview of ${filename}`}
              sandbox=""
            />
          )}
          {mode === "icon-only" && (
            <div className="fv-icon-preview">
              <FileIcon filename={filename} />
              <p className="fv-icon-name">{filename}</p>
              <p className="fv-icon-hint">Preview not available for this file type.</p>
              <a className="btn fv-download-btn-lg" href={url} download={filename}>
                <Download size={16} /> Download file
              </a>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
