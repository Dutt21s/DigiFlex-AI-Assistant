import { useMemo, useState } from "react";
import { Paperclip, Download } from "lucide-react";
import { parseMessageIntoSegments } from "../citations";
import { CitationBadge } from "./CitationBadge";
import { documentDownloadUrl } from "../api";
import type { DocumentItem } from "../types";

export function AssistantMessage({
  text,
  documents,
}: {
  text: string;
  documents: DocumentItem[];
}) {
  const segments = useMemo(() => parseMessageIntoSegments(text), [text]);
  const matchedDocs = useMemo(
    () => documents.filter((d) => text.includes(d.filename)),
    [text, documents],
  );
  const [refsOpen, setRefsOpen] = useState(false);

  let citeIndex = 0;

  return (
    <div className="assistant-message">
      {segments.map((seg, i) =>
        seg.type === "html" ? (
          // eslint-disable-next-line react/no-danger
          <span key={i} dangerouslySetInnerHTML={{ __html: seg.html }} />
        ) : (
          <CitationBadge key={i} sources={seg.sources} index={++citeIndex} />
        ),
      )}

      {matchedDocs.length > 0 && (
        <div className="refs-block">
          <button className="refs-toggle" onClick={() => setRefsOpen((o) => !o)}>
            <Paperclip size={13} />
            Referenced document{matchedDocs.length > 1 ? "s" : ""}
          </button>
          {refsOpen && (
            <div className="refs-list">
              {matchedDocs.map((d) => (
                <a
                  key={d.filename}
                  className="refs-item"
                  href={documentDownloadUrl(d.filename)}
                  download={d.filename}
                >
                  <Download size={13} />
                  {d.filename}
                </a>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}