import { useRef, useState, type ClipboardEvent, type DragEvent } from "react";
import {
  AlertTriangle,
  File as FileIcon,
  FileImage,
  FileJson,
  FileSpreadsheet,
  FileText,
  Loader2,
  Plus,
  Presentation,
  RotateCw,
  X,
} from "lucide-react";
import type { Attachment, ComposerFile } from "../types";

/** Upload types the backend converts (extract_backend.CONVERTERS). */
export const SUPPORTED_EXTENSIONS = [
  ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".tsv", ".txt", ".md", ".json",
  ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff",
];

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function TypeIcon({ name }: { name: string }) {
  const ext = name.slice(name.lastIndexOf(".")).toLowerCase();
  const props = { size: 14, "aria-hidden": true } as const;
  if ([".xlsx", ".csv", ".tsv"].includes(ext)) return <FileSpreadsheet {...props} />;
  if ([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"].includes(ext)) return <FileImage {...props} />;
  if (ext === ".pptx") return <Presentation {...props} />;
  if (ext === ".json") return <FileJson {...props} />;
  if ([".pdf", ".docx", ".txt", ".md"].includes(ext)) return <FileText {...props} />;
  return <FileIcon {...props} />;
}

/** Files on a sent message. Each opens in the viewer when onOpen is given (DFX-107). */
export function AttachmentChips({
  attachments,
  onOpen,
}: {
  attachments: Attachment[];
  onOpen?: (file: Attachment) => void;
}) {
  if (!attachments.length) return null;
  return (
    <ul className="attachment-chips" aria-label="Attached files">
      {attachments.map((a, i) => (
        <li key={a.file_id || `${a.filename}-${i}`} className="attachment-chip" title={a.filename}>
          {onOpen ? (
            <button type="button" className="attachment-chip-open" aria-label={`Open ${a.filename}`} onClick={() => onOpen(a)}>
              <TypeIcon name={a.filename} />
              <span className="attachment-chip-name">{a.filename}</span>
            </button>
          ) : (
            <>
              <TypeIcon name={a.filename} />
              <span className="attachment-chip-name">{a.filename}</span>
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

/** Files being attached in the composer, with upload status (DFX-101). */
export function AttachmentTray({
  files,
  onRemove,
  onRetry,
  onOpen,
}: {
  files: ComposerFile[];
  onRemove: (key: string) => void;
  onRetry: (key: string) => void;
  onOpen?: (file: Attachment) => void;
}) {
  if (!files.length) return null;
  return (
    <ul className="attachment-chips attachment-tray" aria-label="Attached files">
      {files.map((f) => {
        const name = f.filename || f.name;
        const pct = Math.round(f.progress * 100);
        let status: string;
        if (f.status === "uploading") status = pct < 100 ? `Uploading ${pct}%` : "Saving…";
        // Saved; the server is still reading it (OCR can take a while, DFX-117). Send waits.
        else if (f.status === "indexing") status = "Reading file…";
        else if (f.status === "failed") status = f.error || "Upload failed";
        else status = [formatSize(f.size), f.warning ? "No text found" : "", f.note ?? ""].filter(Boolean).join(" · ");
        return (
          <li
            key={f.key}
            className={`attachment-chip attachment-chip-${f.status}${f.warning ? " attachment-chip-warning" : ""}`}
            title={f.status === "failed" ? `${name}: ${status}`
              : f.status === "indexing" ? `${name}: reading the file. You can send once it's ready.`
              : f.warning ? `${name}: ${f.warning}` : name}
          >
            {f.status === "uploading" || f.status === "indexing" ? (
              <Loader2 size={14} className="attachment-chip-spin" aria-hidden="true" />
            ) : f.status === "failed" || f.warning ? (
              <AlertTriangle size={14} aria-hidden="true" />
            ) : (
              <TypeIcon name={name} />
            )}
            {f.status === "ready" && onOpen && f.file_id ? (
              // A ready file opens in the viewer (DFX-107).
              <button
                type="button"
                className="attachment-chip-text attachment-chip-open"
                aria-label={`Open ${name}`}
                onClick={() => onOpen({ file_id: f.file_id!, filename: name })}
              >
                <span className="attachment-chip-name">{name}</span>
                <span className="attachment-chip-status">{status}</span>
              </button>
            ) : (
              <span className="attachment-chip-text">
                <span className="attachment-chip-name">{name}</span>
                <span className="attachment-chip-status">{status}</span>
              </span>
            )}
            {f.status === "uploading" && (
              <span className="attachment-chip-progress" aria-hidden="true">
                <span style={{ width: `${Math.max(4, pct)}%` }} />
              </span>
            )}
            {f.status === "failed" && f.file && (
              <button type="button" className="attachment-chip-action" aria-label={`Retry ${name}`} onClick={() => onRetry(f.key)}>
                <RotateCw size={12} />
              </button>
            )}
            <button type="button" className="attachment-chip-action" aria-label={`Remove ${name}`} onClick={() => onRemove(f.key)}>
              <X size={12} />
            </button>
          </li>
        );
      })}
    </ul>
  );
}

/** "+" button that opens the device file picker straight away (DFX-100). */
export function AddFilesButton({
  onFiles,
  disabled = false,
  className = "",
}: {
  onFiles: (files: File[]) => void;
  disabled?: boolean;
  className?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <>
      <button
        type="button"
        className={`add-files-button ${className}`}
        aria-label="Add files"
        title="Add files"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
      >
        <Plus size={18} />
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        hidden
        accept={SUPPORTED_EXTENSIONS.join(",")}
        onChange={(e) => {
          if (e.target.files?.length) onFiles(Array.from(e.target.files));
          e.target.value = "";
        }}
      />
    </>
  );
}

/** Drag-and-drop and paste of files onto a composer. */
export function useFileDrop(onFiles: (files: File[]) => void, disabled = false) {
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0);
  const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes("Files");

  const dropProps = {
    onDragEnter: (e: DragEvent) => {
      if (disabled || !hasFiles(e)) return;
      e.preventDefault();
      depth.current += 1;
      setDragging(true);
    },
    onDragOver: (e: DragEvent) => {
      if (disabled || !hasFiles(e)) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
    },
    onDragLeave: (e: DragEvent) => {
      if (disabled || !hasFiles(e)) return;
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setDragging(false);
    },
    onDrop: (e: DragEvent) => {
      if (disabled || !hasFiles(e)) return;
      e.preventDefault();
      depth.current = 0;
      setDragging(false);
      const files = Array.from(e.dataTransfer.files);
      if (files.length) onFiles(files);
    },
  };

  /** For the textarea: pasted files attach; pasted text pastes as usual. */
  const onPaste = (e: ClipboardEvent) => {
    if (disabled) return;
    const files = Array.from(e.clipboardData?.files ?? []);
    if (!files.length) return;
    e.preventDefault();
    onFiles(files);
  };

  return { dragging, dropProps, onPaste };
}

/** Old messages carried files as "[File: name]" text; show those as chips. */
export function splitLegacyFileTags(content: string): { text: string; attachments: Attachment[] } {
  const attachments: Attachment[] = [];
  const text = content
    .replace(/\[File:\s*([^\]]+)\]/g, (_, name: string) => {
      attachments.push({ file_id: "", filename: name.trim() });
      return "";
    })
    .replace(/[ \t]{2,}/g, " ")
    .trim();
  return { text, attachments };
}
