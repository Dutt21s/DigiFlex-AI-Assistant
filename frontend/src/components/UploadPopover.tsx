import { useRef, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import * as Tabs from "@radix-ui/react-tabs";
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
    <Popover.Root open={open} onOpenChange={setOpen}>
      <div className="upload-popover-wrap">
        <Popover.Trigger asChild>
          <button type="button" className="btn btn-sm">
            <Paperclip size={16} /> Attach
          </button>
        </Popover.Trigger>
        {open && (
          <Popover.Content
            className="upload-popover"
            side="top"
            align="start"
            sideOffset={8}
            aria-label="Attach files or tasks"
          >
            <Tabs.Root value={tab} onValueChange={(value) => setTab(value as Tab)}>
              <Tabs.List className="tabs" aria-label="Attachment source">
                <Tabs.Trigger type="button" value="device" className={tab === "device" ? "active" : ""}>
                  💻 From Device
                </Tabs.Trigger>
                <Tabs.Trigger type="button" value="space" className={tab === "space" ? "active" : ""}>
                  🗂️ From Space
                </Tabs.Trigger>
                <Tabs.Trigger type="button" value="tasks" className={tab === "tasks" ? "active" : ""}>
                  🏷️ Tasks
                </Tabs.Trigger>
              </Tabs.List>

              <Tabs.Content value="device" className="tab-body">
                <button
                  type="button"
                  className="btn btn-sm btn-block"
                  onClick={() => fileInputRef.current?.click()}
                >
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
              </Tabs.Content>

              <Tabs.Content value="space" className="tab-body">
                {documents.length === 0 && (
                  <p className="muted small">No files in Space yet — try "From Device".</p>
                )}
                {documents.map((d) => (
                  <button
                    type="button"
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
              </Tabs.Content>

              <Tabs.Content value="tasks" className="tab-body">
                {tasks.length === 0 && <p className="muted small">No saved tasks yet.</p>}
                {tasks.map((t) => (
                  <button
                    type="button"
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
              </Tabs.Content>
            </Tabs.Root>
          </Popover.Content>
        )}
      </div>
    </Popover.Root>
  );
}
