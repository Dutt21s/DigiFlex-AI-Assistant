import { FileText, Loader2, X } from "lucide-react";

/**
 * Builds the text sent to the backend for a message with attachments.
 * The backend currently learns about attached files from `[File: name]`
 * tags in the message; DFX-99 replaces this with structured attachments.
 */
export function composeMessage(text: string, attachments: string[]): string {
  const tags = attachments.map((name) => `[File: ${name}]`).join(" ");
  const body = text.trim();
  return [body, tags].filter(Boolean).join(" ");
}

/** Files attached to the composer, shown above the prompt box. */
export function AttachmentChips({
  attachments,
  uploading,
  onRemove,
  className = "",
}: {
  attachments: string[];
  uploading: boolean;
  onRemove: (filename: string) => void;
  className?: string;
}) {
  if (!attachments.length && !uploading) return null;
  return (
    <ul className={`attachment-chips ${className}`} aria-label="Attached files">
      {attachments.map((name) => (
        <li key={name} className="attachment-chip" title={name}>
          <FileText size={13} aria-hidden="true" />
          <span className="attachment-chip-name">{name}</span>
          <button
            type="button"
            className="attachment-chip-remove"
            aria-label={`Remove ${name}`}
            onClick={() => onRemove(name)}
          >
            <X size={12} />
          </button>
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
