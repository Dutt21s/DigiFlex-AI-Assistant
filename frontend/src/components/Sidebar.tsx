import { useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Eye,
  FilePlus,
  MoreVertical,
  Plus,
  Save,
  Trash2,
  Upload,
} from "lucide-react";
import type { DocumentItem, ThreadSummary } from "../types";

interface KgStatus {
  configured: boolean;
  built: Set<string>;
  building: Record<string, { done: number; total: number } | undefined>;
  errors: Record<string, string>;
}

export function Sidebar({
  threads,
  activeThreadId,
  onSelectThread,
  onNewChat,
  onDeleteThread,
  onSaveAsTask,
  onOpenTaskLibrary,
  documents,
  onUploadFiles,
  onDeleteDocument,
  onClearDocuments,
  kgStatus,
  onBuildKg,
  onViewKg,
  onDeleteKg,
  canSaveTask,
}: {
  threads: ThreadSummary[];
  activeThreadId: string | null;
  onSelectThread: (id: string) => void;
  onNewChat: () => void;
  onDeleteThread: (id: string) => void;
  onSaveAsTask: (threadId?: string) => void;
  onOpenTaskLibrary: () => void;
  documents: DocumentItem[];
  onUploadFiles: (files: FileList) => void;
  onDeleteDocument: (filename: string) => void;
  onClearDocuments: () => void;
  kgStatus: KgStatus;
  onBuildKg: (filename: string) => void;
  onViewKg: (filename: string) => void;
  onDeleteKg: (filename: string) => void;
  canSaveTask: boolean;
}) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [expandedDoc, setExpandedDoc] = useState<string | null>(null);
  const [menuFor, setMenuFor] = useState<string | null>(null);

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <h1>Optima</h1>
        <button className="icon-button" onClick={onOpenTaskLibrary} aria-label="Task Library" title="Task Library">
          <MoreVertical size={18} />
        </button>
      </div>

      <button className="btn btn-primary btn-block" onClick={onNewChat}>
        <Plus size={16} /> Start Chat
      </button>

      {canSaveTask && (
        <button className="btn btn-block" onClick={() => onSaveAsTask()}>
          <Save size={15} /> Save as Task
        </button>
      )}

      <div className="sidebar-section">
        <div className="sidebar-section-head">
          <span>🗂️ Space</span>
          <button className="icon-button" onClick={() => fileInputRef.current?.click()} title="Upload files">
            <Upload size={15} />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            hidden
            onChange={(e) => e.target.files && onUploadFiles(e.target.files)}
          />
        </div>

        {documents.length === 0 && <p className="muted small">No files uploaded yet.</p>}

        {documents.map((d) => {
          const isOpen = expandedDoc === d.filename;
          const isBuilt = kgStatus.built.has(d.filename);
          const building = kgStatus.building[d.filename];
          const buildError = kgStatus.errors[d.filename];
          return (
            <div key={d.filename} className="doc-item">
              <button
                className="doc-item-head"
                onClick={() => setExpandedDoc(isOpen ? null : d.filename)}
              >
                {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                <span className="doc-name">{d.filename}</span>
              </button>
              {isOpen && (
                <div className="doc-item-body">
                  <p className="muted small">
                    {d.rag_chunks} RAG chunks · uploaded {d.uploaded_at.slice(0, 10)}
                  </p>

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
                      <div
                        className="progress-fill"
                        style={{ width: `${(100 * building.done) / Math.max(building.total, 1)}%` }}
                      />
                      <span>
                        Extracting entities… ({building.done}/{building.total})
                      </span>
                    </div>
                  )}

                  <button
                    className="btn btn-sm btn-ghost btn-block"
                    onClick={() => onDeleteDocument(d.filename)}
                  >
                    <Trash2 size={13} /> Remove from Space
                  </button>
                </div>
              )}
            </div>
          );
        })}

        {documents.length > 0 && (
          <button className="btn btn-sm btn-ghost btn-block" onClick={onClearDocuments}>
            🗑️ Clear all documents
          </button>
        )}
      </div>

      <div className="sidebar-section sidebar-conversations">
        <div className="sidebar-section-head">
          <span>My Conversations</span>
        </div>
        {threads.map((t) => (
          <div key={t.thread_id} className="thread-row">
            <button
              className={`thread-item ${t.thread_id === activeThreadId ? "active" : ""}`}
              onClick={() => onSelectThread(t.thread_id)}
            >
              {t.thread_id === activeThreadId && <span className="thread-dot" />}
              <span className="thread-title">{t.title}</span>
            </button>
            <div className="thread-menu-wrap">
              <button
                className="icon-button"
                onClick={() => setMenuFor(menuFor === t.thread_id ? null : t.thread_id)}
              >
                <MoreVertical size={14} />
              </button>
              {menuFor === t.thread_id && (
                <div className="thread-menu">
                  <button
                    onClick={() => {
                      onSaveAsTask(t.thread_id);
                      setMenuFor(null);
                    }}
                  >
                    <FilePlus size={13} /> Save as Task
                  </button>
                  <button
                    onClick={() => {
                      onDeleteThread(t.thread_id);
                      setMenuFor(null);
                    }}
                  >
                    <Trash2 size={13} /> Delete
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </aside>
  );
}