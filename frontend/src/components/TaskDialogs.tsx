import { useState } from "react";
import { Modal } from "./Modal";
import { SchemaEditor } from "./SchemaEditor";
import { createTask, deleteTask, updateTask } from "../api";
import type { SavedTask, TaskSchema } from "../types";

interface Draft {
  originalName?: string;
  name: string;
  summary: string;
  instructions: string;
  schema: TaskSchema;
}

export function SaveTaskDialog({
  draft: initial,
  onClose,
  onSaved,
}: {
  draft: Draft;
  onClose: () => void;
  onSaved: () => void;
}) {
  const [draft, setDraft] = useState(initial);
  const [error, setError] = useState("");
  const isEdit = Boolean(draft.originalName);

  const save = async () => {
    if (!draft.name.trim()) {
      setError("Please give the task a name.");
      return;
    }
    const payload = {
      name: draft.name.trim(),
      summary: draft.summary,
      instructions: draft.instructions,
      schema_def: draft.schema,
    };
    if (isEdit) {
      await updateTask(draft.originalName!, payload);
    } else {
      await createTask(payload);
    }
    onSaved();
  };

  return (
    <Modal title={isEdit ? "✏️ Edit Task" : "💾 Save as Task"} onClose={onClose} wide>
      <label className="field-label">
        Task name (e.g. plan-my-day — used as #plan-my-day)
        <input value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
      </label>
      <label className="field-label">
        One-line summary
        <input value={draft.summary} onChange={(e) => setDraft({ ...draft, summary: e.target.value })} />
      </label>
      <label className="field-label">
        Reusable instructions
        <textarea
          rows={6}
          value={draft.instructions}
          onChange={(e) => setDraft({ ...draft, instructions: e.target.value })}
        />
      </label>

      <p className="field-label" style={{ marginBottom: 4 }}>
        Output schema
      </p>
      <SchemaEditor schema={draft.schema} onChange={(s) => setDraft({ ...draft, schema: s })} />

      {error && <div className="banner banner-error">{error}</div>}

      <div className="modal-actions">
        <button className="btn btn-primary" onClick={save}>
          {isEdit ? "✅ Save Changes" : "✅ Save Task"}
        </button>
        <button className="btn btn-ghost" onClick={onClose}>
          Cancel
        </button>
      </div>
    </Modal>
  );
}

export function TaskLibraryDialog({
  tasks,
  onClose,
  onEdit,
  onChanged,
}: {
  tasks: SavedTask[];
  onClose: () => void;
  onEdit: (task: SavedTask) => void;
  onChanged: () => void;
}) {
  return (
    <Modal title="🗂 Task Library" onClose={onClose} wide>
      {tasks.length === 0 && (
        <p className="banner">No saved tasks yet. Save one from an active conversation using "Save as Task".</p>
      )}
      {tasks.map((t) => (
        <details key={t.name} className="task-entry">
          <summary>
            <strong>{t.name}</strong> — {t.summary}
          </summary>
          <div className="task-entry-body">
            <p>
              <strong>Instructions:</strong>
              <br />
              {t.instructions}
            </p>
            <p>
              <strong>Schema:</strong> {t.schema.is_list ? "List of records" : "Single record"}
            </p>
            <ul>
              {t.schema.fields.map((f) => (
                <li key={f._id}>
                  <code>{f.name}</code> ({f.type}) — {f.description}
                </li>
              ))}
            </ul>
            <p className="muted">Created: {t.created_at}</p>
            <div className="modal-actions">
              <button className="btn btn-sm" onClick={() => onEdit(t)}>
                ✏️ Edit
              </button>
              <button
                className="btn btn-sm btn-ghost"
                onClick={async () => {
                  await deleteTask(t.name);
                  onChanged();
                }}
              >
                🗑️ Delete task
              </button>
            </div>
          </div>
        </details>
      ))}
    </Modal>
  );
}