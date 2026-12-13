import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import {
  FilePlus,
  FolderOpen,
  ListChecks,
  MoreVertical,
  Plus,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { ThreadSummary } from "../types";

export function Sidebar({
  open,
  onCloseMobile,
  threads,
  activeThreadId,
  onSelectThread,
  onNewChat,
  onDeleteThread,
  onSaveAsTask,
  onOpenTaskLibrary,
  onOpenSpace,
  onOpenSearch,
  onOpenSkillLibrary,
  onOpenTools,
  canSaveTask,
}: {
  open: boolean;
  onCloseMobile: () => void;
  threads: ThreadSummary[];
  activeThreadId: string | null;
  onSelectThread: (id: string) => void;
  onNewChat: () => void;
  onDeleteThread: (id: string) => void;
  onSaveAsTask: (threadId?: string) => void;
  onOpenTaskLibrary: () => void;
  onOpenSpace: () => void;
  onOpenSearch: () => void;
  onOpenSkillLibrary: () => void;
  onOpenTools: () => void;
  canSaveTask: boolean;
}) {
  return (
    <aside className={`sidebar ${open ? "sidebar-open" : ""}`} aria-label="Chat sidebar">
      <div className="sidebar-header">
        <h1>
          DigiFlex-AI
          <span className="chat-brand-caption">Your everyday assistant</span>
        </h1>
        <button className="icon-button sidebar-close" onClick={onCloseMobile} aria-label="Close menu">
          <X size={18} />
        </button>
      </div>

      <button className="btn btn-primary btn-block" onClick={onNewChat}>
        <Plus size={16} /> New chat
      </button>

      <nav className="chat-sidebar-nav" aria-label="Workspace">
        <button className="btn btn-ghost btn-left" onClick={onOpenSearch}>
          <Search size={16} /> Search chats
        </button>
        <button className="btn btn-ghost btn-left" onClick={onOpenSpace}>
          <FolderOpen size={16} /> Space
        </button>
        <button className="btn btn-ghost btn-left" onClick={onOpenTaskLibrary}>
          <ListChecks size={16} /> Task Library
        </button>
        <button className="btn btn-ghost btn-left" onClick={onOpenSkillLibrary}>
          <Sparkles size={16} /> Skill Library
        </button>
        <button className="btn btn-ghost btn-left" onClick={onOpenTools}>
          <ShieldCheck size={16} /> Tools &amp; permissions
        </button>
      </nav>

      {canSaveTask && (
        <button className="btn btn-block" onClick={() => onSaveAsTask()}>
          <Save size={15} /> Save as Task
        </button>
      )}

      <div className="sidebar-section sidebar-conversations">
        <div className="sidebar-section-head">
          <span>Recent chats</span>
        </div>
        {threads.length === 0 && (
          <p className="chat-history-empty">Your conversations will appear here.</p>
        )}
        {threads.map((t) => (
          <div key={t.thread_id} className="thread-row">
            <button
              aria-current={t.thread_id === activeThreadId ? "page" : undefined}
              className={`thread-item ${t.thread_id === activeThreadId ? "active" : ""}`}
              onClick={() => onSelectThread(t.thread_id)}
            >
              {t.thread_id === activeThreadId && <span className="thread-dot" />}
              <span className="thread-title">{t.title}</span>
            </button>
            <DropdownMenu.Root>
              <div className="thread-menu-wrap">
                <DropdownMenu.Trigger asChild>
                  <button className="icon-button" aria-label={`Options for ${t.title}`}>
                    <MoreVertical size={14} />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Content className="thread-menu" align="end" sideOffset={5}>
                  <DropdownMenu.Item onSelect={() => onSaveAsTask(t.thread_id)}>
                    <FilePlus size={13} /> Save as Task
                  </DropdownMenu.Item>
                  <DropdownMenu.Item onSelect={() => onDeleteThread(t.thread_id)}>
                    <Trash2 size={13} /> Delete
                  </DropdownMenu.Item>
                </DropdownMenu.Content>
              </div>
            </DropdownMenu.Root>
          </div>
        ))}
      </div>
    </aside>
  );
}
