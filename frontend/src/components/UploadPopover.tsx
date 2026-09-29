import { useRef, useState } from "react";
import { Paperclip } from "lucide-react";
import type { DocumentItem, SavedTask } from "../types";

type Tab = "device" | "space" | "tasks";

export function UploadPopover({
  documents,
  tasks,
  onUploadFiles,
  onAttachSpaceFile,
  onPickTask,
}: {
  documents: DocumentItem[];
  tasks: SavedTask[];
  onUploadFiles: (files: FileList) => void;
  onAttachSpaceFile: (filename: string) => void;
  onPickTask: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<Tab>("device");
  const fileInputRef = useRef<HTMLInputElement>(null);

  return (
    <div className="upload-popover-wrap">
      <button className="btn btn-sm" onClick={() => setOpen((o) => !o)}>
        <Paperclip size={14} /> Upload Files
      </button>
      {open && (
        <div className="upload-popover" onMouseLeave={() => setOpen(false)}>
          <div className="tabs">
            <button className={tab === "device" ? "active" : ""} onClick={() => setTab("device")}>
              💻 From Device
            </button>
            <button className={tab === "space" ? "active" : ""} onClick={() => setTab("space")}>
              🗂️ From Space
            </button>
            <button className={tab === "tasks" ? "active" : ""} onClick={() => setTab("tasks")}>
              🏷️ Tasks
            </button>
          </div>

          {tab === "device" && (
            <div className="tab-body">
              <button className="btn btn-sm btn-block" onClick={() => fileInputRef.current?.click()}>
                Choose files…
              </button>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                hidden
                onChange={(e) => {
                  if (e.target.files) {
                    onUploadFiles(e.target.files);
                    setOpen(false);
                  }
                }}
              />
            </div>
          )}

          {tab === "space" && (
            <div className="tab-body">
              {documents.length === 0 && <p className="muted small">No files in Space yet — try "From Device".</p>}
              {documents.map((d) => (
                <button
                  key={d.filename}
                  className="btn btn-sm btn-block btn-left"
                  onClick={() => {
                    onAttachSpaceFile(d.filename);
                    setOpen(false);
                  }}
                >
                  📄 {d.filename}
                </button>
              ))}
            </div>
          )}

          {tab === "tasks" && (
            <div className="tab-body">
              {tasks.length === 0 && <p className="muted small">No saved tasks yet.</p>}
              {tasks.map((t) => (
                <button
                  key={t.name}
                  className="btn btn-sm btn-block btn-left"
                  onClick={() => {
                    onPickTask(t.name);
                    setOpen(false);
                  }}
                >
                  #{t.name} — {t.summary}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}