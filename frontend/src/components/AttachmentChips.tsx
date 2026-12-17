import { FileText, Loader2, X } from "lucide-react";
import type { Attachment } from "../types";

/**
 * Files attached to a message, shown as chips: above the prompt box while
 * composing (removable), and on the sent message bubble (read-only).
 * Attachments are sent as structured data, not as text in the prompt (DFX-99).
 */
export function AttachmentChips({
  attachments,
  uploading = false,
  onRemove,
  className = "",
}: {
  attachments: Attachment[];
  uploading?: boolean;
  onRemove?: (fileId: string) => void;
  className?: string;
}) {
  if (!attachments.length && !uploading) return null;
  return (
    <ul className={`attachment-chips ${className}`} aria-label="Attached files">
      {attachments.map((a) => (
        <li key={a.file_id || a.filename} className="attachment-chip" title={a.filename}>
          <FileText size={13} aria-hidden="true" />
          <span className="attachment-chip-name">{a.filename}</span>
          {onRemove && (
            <button
              type="button"
              className="attachment-chip-remove"
              aria-label={`Remove ${a.filename}`}
              onClick={() => onRemove(a.file_id)}
            >
              <X size={12} />
            </button>
          )}
        </li>
      ))}
      {uploading && (
        <li className="attachment-chip attachment-chip-pending" role="status">
          <Loader2 size={13} className="attachment-chip-spin" aria-hidden="true" />
          <span className="attachment-chip-name">Uploading…</span>
        </li>
      )}
    </ul>
  );
}
