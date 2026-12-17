import type { ReactNode } from "react";
import { FileDown, Paperclip, Sparkles, Wrench } from "lucide-react";
import type { DocumentItem, ThreadActivity } from "../types";

export const EMPTY_ACTIVITY: ThreadActivity = { skills: [], tools: [], input_files: [], output_files: [] };

const TOOL_LABELS: Record<string, string> = {
  web_search: "Web search",
  retrieve_documents: "Document search",
  generate_file: "File generation",
};

function Section({ icon, title, count, empty, children }: {
  icon: ReactNode; title: string; count: number; empty: string; children: ReactNode;
}) {
  return (
    <section className="activity-section" aria-label={title}>
      <h3>{icon}<span>{title}</span>{count > 0 && <span className="activity-count">{count}</span>}</h3>
      {count === 0 ? <p className="activity-empty">{empty}</p> : <ul>{children}</ul>}
    </section>
  );
}

export function AgentPanel({
  activity,
  documents,
  onOpenFile,
  onOpenUpload,
}: {
  activity: ThreadActivity;
  documents: DocumentItem[];
  onOpenFile: (url: string, filename: string) => void;
  /** Open a file the user attached, in the viewer (DFX-107). */
  onOpenUpload: (filename: string) => void;
}) {
  const stored = new Set(documents.map((d) => d.filename));
  return (
    <div className="activity-panel">
      <h2>Conversation activity</h2>
      <Section icon={<Sparkles size={15} />} title="Skills" count={activity.skills.length} empty="No skills used yet.">
        {activity.skills.map((skill) => (
          <li key={skill.name} className="activity-item">
            <span className="activity-item-title">{skill.name}</span>
          </li>
        ))}
      </Section>
      <Section icon={<Wrench size={15} />} title="Tools" count={activity.tools.length} empty="No tools used yet.">
        {activity.tools.map((tool) => (
          <li key={tool.id} className="activity-item">
            <span className="activity-item-title">{TOOL_LABELS[tool.name] ?? tool.name}</span>
          </li>
        ))}
      </Section>
      <Section icon={<Paperclip size={15} />} title="Your files" count={activity.input_files.length} empty="No files attached yet.">
        {activity.input_files.map((filename) => (
          <li key={filename} className="activity-item">
            {stored.has(filename)
              ? <button type="button" className="activity-item-title activity-file-btn" onClick={() => onOpenUpload(filename)}>{filename}</button>
              : <><span className="activity-item-title">{filename}</span><span className="activity-item-meta">No longer in Space</span></>}
          </li>
        ))}
      </Section>
      <Section icon={<FileDown size={15} />} title="Generated files" count={activity.output_files.length} empty="No files generated yet.">
        {activity.output_files.map((file) => (
          <li key={file.filename} className="activity-item">
            <button
              className="activity-item-title activity-file-btn"
              onClick={() => onOpenFile(file.url ?? `/api/generated/${file.filename}`, file.filename)}
            >
              {file.filename}
            </button>
          </li>
        ))}
      </Section>
    </div>
  );
}
