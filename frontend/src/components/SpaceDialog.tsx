import { useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Eye,
  FileImage,
  FileSpreadsheet,
  FileText,
  File as FileIcon,
  MessageSquare,
  MessageSquarePlus,
  Presentation,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import { Modal } from "./Modal";
import { formatSize } from "./AttachmentChips";
import type { DocumentItem, ThreadSummary } from "../types";

interface KgStatus {
  configured: boolean;
  built: Set<string>;
  building: Record<string, { done: number; total: number } | undefined>;
  errors: Record<string, string>;
}

/** File kinds for the type filter (DFX-102). */
const KINDS: { id: string; label: string; one: string; exts: string[] }[] = [
  { id: "pdf", label: "PDF", one: "PDF", exts: ["pdf"] },
  { id: "word", label: "Word", one: "Word", exts: ["docx"] },
  { id: "sheet", label: "Spreadsheets", one: "Spreadsheet", exts: ["xlsx", "csv", "tsv"] },
  { id: "slides", label: "Slides", one: "Slides", exts: ["pptx"] },
  { id: "image", label: "Images", one: "Image", exts: ["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"] },
  { id: "text", label: "Text", one: "Text", exts: ["txt", "md", "json"] },
];

type SortKey = "newest" | "oldest" | "name" | "size";

const extOf = (d: DocumentItem) => (d.type || d.filename.split(".").pop() || "").toLowerCase();
const kindOf = (d: DocumentItem) => KINDS.find((k) => k.exts.includes(extOf(d)));

function KindIcon({ doc }: { doc: DocumentItem }) {
  const id = kindOf(doc)?.id;
  const props = { size: 16, "aria-hidden": true } as const;
  if (id === "sheet") return <FileSpreadsheet {...props} />;
  if (id === "slides") return <Presentation {...props} />;
  if (id === "image") return <FileImage {...props} />;
  if (id === "pdf" || id === "word" || id === "text") return <FileText {...props} />;
  return <FileIcon {...props} />;
}

function formatDate(iso: string) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso.slice(0, 10) : d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

export function SpaceDialog({
  onClose,
  documents,
  threads = [],
  notice = "",
  onUploadFiles,
  onDeleteDocument,
  onClearDocuments,
  onViewFile,
  onStartChat,
  onOpenChat,
  kgStatus,
  onBuildKg,
  onViewKg,
  onDeleteKg,
}: {
  onClose: () => void;
  documents: DocumentItem[];
  threads?: ThreadSummary[];
  notice?: string;
  onUploadFiles: (files: FileList) => void;
  onDeleteDocument: (filename: string) => void;
  onClearDocuments: () => void;
  onViewFile: (doc: DocumentItem) => void;
  onStartChat: (doc: DocumentItem) => void;
  onOpenChat: (threadId: string) => void;
  kgStatus: KgStatus;
  onBuildKg: (filename: string) => void;
  onViewKg: (filename: string) => void;
  onDeleteKg: (filename: string) => void;
}) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [expandedDoc, setExpandedDoc] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("all");
  const [sort, setSort] = useState<SortKey>("newest");

  const titles = useMemo(() => new Map(threads.map((t) => [t.thread_id, t.title])), [threads]);
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = documents.filter(
      (d) => (!q || d.filename.toLowerCase().includes(q)) && (kind === "all" || kindOf(d)?.id === kind),
    );
    const by: Record<SortKey, (a: DocumentItem, b: DocumentItem) => number> = {
      newest: (a, b) => b.uploaded_at.localeCompare(a.uploaded_at),
      oldest: (a, b) => a.uploaded_at.localeCompare(b.uploaded_at),
      name: (a, b) => a.filename.localeCompare(b.filename, undefined, { sensitivity: "base", numeric: true }),
      size: (a, b) => (b.size ?? 0) - (a.size ?? 0),
    };
    return [...list].sort(by[sort]);
  }, [documents, query, kind, sort]);

  return (
    <Modal title="🗂️ Space" onClose={onClose} wide>
      <div className="space-toolbar">
        <label className="space-search">
          <Search size={14} aria-hidden="true" />
          <input
            type="search"
            aria-label="Search Space"
            placeholder="Search files…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <select aria-label="File type" value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="all">All types</option>
          {KINDS.map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
        </select>
        <select aria-label="Sort" value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
          <option value="name">Name A–Z</option>
          <option value="size">Largest first</option>
        </select>
        <button className="btn btn-sm" onClick={() => fileInputRef.current?.click()} title="Upload files">
          <Upload size={14} /> Upload
        </button>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files?.length) onUploadFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {notice && <p className="space-notice" role="status">{notice}</p>}

      {documents.length === 0 ? (
        <p className="muted small">No files yet. Files you attach in a chat appear here.</p>
      ) : shown.length === 0 ? (
        <p className="muted small">No files match.</p>
      ) : (
        <p className="muted small space-count">{shown.length} of {documents.length} files</p>
      )}

      <ul className="space-list" aria-label="Files in Space">
        {shown.map((d) => {
          const isOpen = expandedDoc === d.filename;
          const isBuilt = kgStatus.built.has(d.filename);
          const building = kgStatus.building[d.filename];
          const buildError = kgStatus.errors[d.filename];
          const sourceTitle = d.source_thread_id ? titles.get(d.source_thread_id) : undefined;
          const meta = [
            kindOf(d)?.one ?? extOf(d).toUpperCase(),
            d.size != null ? formatSize(d.size) : "",
            formatDate(d.uploaded_at),
          ].filter(Boolean).join(" · ");
          return (
            <li key={d.file_id || d.filename} className="space-item">
              <div className="space-item-main">
                <span className="space-item-icon"><KindIcon doc={d} /></span>
                <div className="space-item-text">
                  <button className="space-item-name" title={d.filename} onClick={() => onViewFile(d)}>
                    {d.filename}
                  </button>
                  <span className="space-item-meta">
                    {meta}
                    {" · "}
                    {d.status === "indexing"
                      ? <span className="space-status">Reading file…</span>
                      : d.status === "no_text"
                      ? <span className="space-status space-status-warn">No text found</span>
                      : <span className="space-status">Ready · {d.rag_chunks} {d.rag_chunks === 1 ? "chunk" : "chunks"}</span>}
                  </span>
                  {sourceTitle && (
                    <span className="space-item-source">
                      From chat: <button onClick={() => onOpenChat(d.source_thread_id!)}>{sourceTitle}</button>
                    </span>
                  )}
                </div>
                <div className="space-item-actions">
                  <button className="btn btn-sm" aria-label={`View ${d.filename}`} title="View" onClick={() => onViewFile(d)}>
                    <Eye size={14} />
                  </button>
                  <button className="btn btn-sm" aria-label={`Start new chat with ${d.filename}`} onClick={() => onStartChat(d)}>
                    <MessageSquarePlus size={14} /> <span className="space-btn-label">New chat</span>
                  </button>
                  {sourceTitle && (
                    <button className="btn btn-sm" aria-label={`Open chat for ${d.filename}`} onClick={() => onOpenChat(d.source_thread_id!)}>
                      <MessageSquare size={14} /> <span className="space-btn-label">Open chat</span>
                    </button>
                  )}
                  <button
                    className="btn btn-sm btn-ghost"
                    aria-label={`More for ${d.filename}`}
                    aria-expanded={isOpen}
                    onClick={() => setExpandedDoc(isOpen ? null : d.filename)}
                  >
                    {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  </button>
                </div>
              </div>

              {isOpen && (
                <div className="doc-item-body">
                  {buildError && <div className="banner banner-error small">{buildError}</div>}
                  {!kgStatus.configured && (
                    <p className="muted small">Set NEO4J_URI/USERNAME/PASSWORD in .env to enable graphs.</p>
                  )}
                  {kgStatus.configured && isBuilt && (
                    <div className="doc-actions">
                      <button className="btn btn-sm" onClick={() => onViewKg(d.filename)}>
                        <Eye size={13} /> View graph
                      </button>
                      <button className="btn btn-sm btn-ghost" onClick={() => onDeleteKg(d.filename)}>
                        <Trash2 size={13} /> Graph
                      </button>
                    </div>
                  )}
                  {kgStatus.configured && !isBuilt && !building && (
                    <button className="btn btn-sm btn-block" onClick={() => onBuildKg(d.filename)}>
                      Build Knowledge Graph
                    </button>
                  )}
                  {building && (
                    <div className="progress-bar">
                      <div className="progress-fill" style={{ width: `${(100 * building.done) / Math.max(building.total, 1)}%` }} />
                      <span>Extracting entities… ({building.done}/{building.total})</span>
                    </div>
                  )}
                  <button className="btn btn-sm btn-ghost btn-block" onClick={() => onDeleteDocument(d.filename)}>
                    <Trash2 size={13} /> Remove from Space
                  </button>
                </div>
              )}
            </li>
          );
        })}
      </ul>

      {documents.length > 0 && (
        <button className="btn btn-sm btn-ghost btn-block" onClick={onClearDocuments} style={{ marginTop: 8 }}>
          🗑️ Clear all documents
        </button>
      )}
    </Modal>
  );
}
