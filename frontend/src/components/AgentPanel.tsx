import type { ReactNode } from "react";
import { FileDown, ListChecks, Paperclip, Sparkles, Wrench } from "lucide-react";
import type { DocumentItem, ThreadActivity, TodoItem } from "../types";

export const EMPTY_ACTIVITY: ThreadActivity = { todos: [], skills: [], tools: [], input_files: [], output_files: [] };

// The checklist tools (DFX-77) show as the Plan, not as tools used.
const CHECKLIST_TOOLS = new Set(["todo_write", "todo_update", "todo_read"]);

const TODO_MARK: Record<TodoItem["status"], { mark: string; label: string }> = {
  pending: { mark: "○", label: "To do" },
  in_progress: { mark: "◐", label: "In progress" },
  done: { mark: "✓", label: "Done" },
  blocked: { mark: "⚠", label: "Blocked" },
};

/** "Step 2 of 4: Compare with Q2" while work is open, else null (DFX-77). */
export function todoProgress(todos: TodoItem[] | undefined): string | null {
  if (!todos?.length) return null;
  const open = todos.findIndex((t) => t.status === "in_progress");
  const next = open >= 0 ? open : todos.findIndex((t) => t.status === "pending");
  if (next < 0) return null;
  return `Step ${next + 1} of ${todos.length}: ${todos[next].title}`;
}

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
      {(activity.todos?.length ?? 0) > 0 && (
        <section className="activity-section" aria-label="Plan">
          <h3><ListChecks size={15} /><span>Plan</span>
            <span className="activity-count">
              {activity.todos!.filter((t) => t.status === "done").length}/{activity.todos!.length}
            </span>
          </h3>
          <ul className="todo-list">
            {activity.todos!.map((t) => (
              <li key={t.id} className={`todo-item todo-${t.status}`}>
                <span className="todo-mark" role="img" aria-label={TODO_MARK[t.status].label}>{TODO_MARK[t.status].mark}</span>
                <span className="todo-text">
                  <span className="todo-title">{t.title}</span>
                  {t.note && <span className="todo-note">{t.note}</span>}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
      <Section icon={<Sparkles size={15} />} title="Skills" count={activity.skills.length} empty="No skills used yet.">
        {activity.skills.map((skill) => (
          <li key={skill.name} className="activity-item">
            <span className="activity-item-title">{skill.name}</span>
          </li>
        ))}
      </Section>
      <Section icon={<Wrench size={15} />} title="Tools" count={activity.tools.filter((t) => !CHECKLIST_TOOLS.has(t.name)).length} empty="No tools used yet.">
        {activity.tools.filter((t) => !CHECKLIST_TOOLS.has(t.name)).map((tool) => (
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
