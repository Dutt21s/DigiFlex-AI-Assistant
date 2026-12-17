import { useEffect, useRef, useState } from "react";
import { Download, X, FileText, FileSpreadsheet, Presentation, Archive, File } from "lucide-react";

interface Props {
  url: string;       // e.g. /api/generated/resume.pdf or /api/files/<file_id>
  filename: string;
  onClose: () => void;
  /** A Space file: `${url}/text` serves its extracted Markdown (DFX-107). */
  extractedText?: boolean;
}

type PreviewMode =
  | "pdf" | "html" | "text" | "csv-table" | "docx" | "server-preview" | "image" | "extracted-text" | "icon-only";

const IMAGE_EXTS = ["png", "jpg", "jpeg", "webp", "gif", "bmp"];

function ext(filename: string) {
  return filename.split(".").pop()?.toLowerCase() ?? "";
}

function previewMode(filename: string, extractedText = false): PreviewMode {
  const e = ext(filename);
  if (IMAGE_EXTS.includes(e)) return "image";
  if (["md", "json", "tsv"].includes(e)) return "text";
  // Loaded from the inline view (?inline=1), DFX-72.
  if (e === "pdf") return "pdf";
  if (e === "html") return "html";
  if (e === "txt") return "text";
  if (e === "csv") return "csv-table";
  // Rendered in the browser with docx-preview (DFX-70).
  if (e === "docx") return "docx";
  // Rendered to HTML by the backend (DFX-68).
  if (e === "xlsx" || e === "pptx" || e === "zip") return "server-preview";
  // Anything else in Space (e.g. TIFF scans): show the text read from it.
  return extractedText ? "extracted-text" : "icon-only";
}

function inlineUrl(url: string) {
  return `${url}${url.includes("?") ? "&" : "?"}inline=1`;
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

/** Server-rendered, script-free HTML preview (DFX-68). */
function ServerPreview({ url, filename }: { url: string; filename: string }) {
  return (
    // An empty sandbox blocks scripts, forms and same-origin access entirely.
    <iframe className="fv-iframe" src={`${url}/preview`} title={`Preview of ${filename}`} sandbox="" />
  );
}

/**
 * Word preview drawn with docx-preview (DFX-70): fonts, styles, images and
 * page layout close to Word. The library is loaded only when needed, and it
 * draws into an iframe sandboxed WITHOUT allow-scripts, so nothing inside the
 * document (links, event attributes) can run code in the app. Any failure
 * falls back to the server preview.
 */
function DocxPreview({ url, filename }: { url: string; filename: string }) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const [state, setState] = useState<"loading" | "ready" | "failed">("loading");

  useEffect(() => {
    let cancelled = false;
    let observer: ResizeObserver | null = null;
    setState("loading");
    (async () => {
      try {
        const [{ renderAsync }, res] = await Promise.all([import("docx-preview"), fetch(url)]);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        const frame = frameRef.current;
        const doc = frame?.contentDocument;
        if (cancelled || !frame || !doc) return;
        doc.open();
        doc.write('<!DOCTYPE html><html><head><meta charset="utf-8"></head><body></body></html>');
        doc.close();
        await renderAsync(blob, doc.body, doc.head, {
          inWrapper: true,
          ignoreLastRenderedPageBreak: true,
          useBase64URL: true,   // images as data: URLs, no blob: URL lifetimes to manage
          renderAltChunks: false, // altChunks embed raw HTML from the file — never render it
          renderComments: false,
          renderChanges: false,
        });
        if (cancelled) return;

        // docx-preview empties the style container while rendering, so our
        // overrides go in afterwards. Its wrapper is a grey flex column that
        // centres the pages, which clips their left edge when the drawer is
        // narrower than the page; make it a plain block instead.
        const style = doc.createElement("style");
        style.textContent =
          "html,body{margin:0;background:#f3f3f1}" +
          ".docx-wrapper{background:#f3f3f1!important;padding:16px 0 4px!important;display:block!important}" +
          ".docx-wrapper>section.docx{margin:0 auto 16px!important;box-shadow:0 1px 6px rgba(0,0,0,.12)!important}";
        doc.head.appendChild(style);

        // Scale pages down to the drawer width (Word-style "fit to width").
        // `zoom` (unlike transform) also shrinks the scroll height.
        const wrapper = doc.querySelector<HTMLElement>(".docx-wrapper");
        const pages = Array.from(doc.querySelectorAll<HTMLElement>(".docx-wrapper > section.docx"));
        const pageWidth = Math.max(0, ...pages.map((el) => el.offsetWidth));
        const fit = () => {
          if (!wrapper || !pageWidth) return;
          const available = frame.clientWidth - 24;
          wrapper.style.zoom = String(Math.min(1, available / pageWidth));
        };
        fit();
        observer = new ResizeObserver(fit);
        observer.observe(frame);
        setState("ready");
      } catch {
        if (!cancelled) setState("failed");
      }
    })();
    return () => {
      cancelled = true;
      observer?.disconnect();
    };
  }, [url]);

  if (state === "failed") return <ServerPreview url={url} filename={filename} />;
  return (
    <>
      {state === "loading" && <p className="fv-loading">Loading preview…</p>}
      <iframe
        ref={frameRef}
        className="fv-iframe"
        title={`Preview of ${filename}`}
        sandbox="allow-same-origin"
        style={state === "loading" ? { visibility: "hidden", position: "absolute" } : undefined}
      />
    </>
  );
}

export function FileViewerDrawer({ url, filename, onClose, extractedText = false }: Props) {
  const mode = previewMode(filename, extractedText);
  const closeRef = useRef<HTMLButtonElement>(null);
  // App re-renders on every streamed token; keep the latest onClose in a ref
  // so this effect runs once and focus isn't pulled back while answers stream.
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  // Esc closes the viewer; focus starts on Close so the keyboard can reach it.
  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="fv-overlay" onClick={onClose}>
      <aside className="fv-drawer" role="dialog" aria-modal="true" aria-label={`Viewing ${filename}`} onClick={(e) => e.stopPropagation()}>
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
          <button ref={closeRef} className="icon-button fv-close" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="fv-body">
          {mode === "pdf" && (
            // Not sandboxed: Chrome refuses to show PDFs in sandboxed frames.
            // Its PDF viewer runs isolated from the page anyway.
            // frame-guard: unsandboxed-pdf
            <iframe className="fv-iframe" src={inlineUrl(url)} title={filename} />
          )}
          {mode === "html" && (
            // Generated HTML may run its own scripts, but never with the app's
            // origin (no allow-same-origin); the server adds a CSP sandbox
            // with connect-src 'none' (DFX-12 plan).
            <iframe className="fv-iframe" src={inlineUrl(url)} title={filename}
                    sandbox="allow-scripts" referrerPolicy="no-referrer" />
          )}
          {mode === "text" && (
            <iframe className="fv-iframe" src={inlineUrl(url)} title={filename} sandbox="" />
          )}
          {mode === "image" && (
            <div className="fv-image-wrap">
              <img className="fv-image" src={inlineUrl(url)} alt={filename} />
            </div>
          )}
          {mode === "extracted-text" && (
            <iframe className="fv-iframe" src={`${url}/text`} title={`Text read from ${filename}`} sandbox="" />
          )}
          {mode === "csv-table" && <CsvTable url={url} />}
          {mode === "docx" && <DocxPreview key={url} url={url} filename={filename} />}
          {mode === "server-preview" && <ServerPreview url={url} filename={filename} />}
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
