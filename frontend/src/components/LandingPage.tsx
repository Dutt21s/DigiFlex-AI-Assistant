import { useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUp,
  FileText,
  Globe,
  HelpCircle,
  Image,
  MessageSquare,
  Plus,
  Search,
  Folder,
  LayoutGrid,
  Lock,
  ChevronDown,
  ChevronRight,
  Sparkles,
  ShieldCheck,
  User,
  Paperclip,
  X,
} from "lucide-react";import type { ThreadSummary, DocumentItem, SavedTask } from "../types";

/** Compass rose SVG — decorative illustration matching the Figma design */
function CompassIllustration() {
  return (
    <svg viewBox="0 0 317 218" width="317" height="218" aria-hidden="true">
      <rect width="317" height="218" rx="8" fill="white" />
      <circle cx="158" cy="109" r="39" fill="none" stroke="#e2ecd8" strokeWidth="1" />
      <circle cx="158" cy="109" r="58" fill="none" stroke="#e2ecd8" strokeWidth="1" />
      <circle cx="158" cy="109" r="77" fill="none" stroke="#e2ecd8" strokeWidth="1" />
      <circle cx="158" cy="109" r="96" fill="none" stroke="#e2ecd8" strokeWidth="1" />
      <line x1="0" y1="109" x2="317" y2="109" stroke="#e2ecd8" strokeWidth="0.5" />
      <line x1="158" y1="0" x2="158" y2="218" stroke="#e2ecd8" strokeWidth="0.5" />
      <line x1="90" y1="41" x2="226" y2="177" stroke="#e2ecd8" strokeWidth="0.5" />
      <line x1="226" y1="41" x2="90" y2="177" stroke="#e2ecd8" strokeWidth="0.5" />
      <polygon points="158,56 165,109 158,116 151,109" fill="#304f40" />
      <polygon points="158,116 165,109 158,162 151,109" fill="#304f40" opacity="0.4" />
      <circle cx="158" cy="109" r="3" fill="#304f40" />
      <circle cx="158" cy="13" r="3" fill="#304f40" />
      <circle cx="303" cy="109" r="3" fill="#304f40" />
      <circle cx="13" cy="109" r="3" fill="#304f40" />
      <circle cx="171" cy="97" r="9" fill="#d8e8b5" />
      <text x="155" y="8" fontSize="9" fontWeight="700" fontFamily="Inter, sans-serif" fill="#395948">N</text>
      <text x="45" y="208" fontSize="9" fontWeight="700" fontFamily="Inter, sans-serif" fill="#395948">FIG. 01   /   WAYFINDING</text>
    </svg>
  );
}

type AttachTab = "device" | "space" | "tasks";

interface LandingPageProps {
  threads: ThreadSummary[];
  documents: DocumentItem[];
  tasks: SavedTask[];
  onNewChat: (initialMessage?: string) => void;
  onSelectThread: (id: string) => void;
  onOpenSpace: () => void;
  onOpenTaskLibrary: () => void;
  onOpenSearch: () => void;
  onOpenSkillLibrary: () => void;
  onOpenTools: () => void;
  onUploadFiles: (files: FileList) => void;
}

const TOOL_CARDS = [
  {
    label: "Web research",
    description: "Find answers with cited sources.",
    icon: <Globe size={15} />,
    iconBg: "#e4edda",
    prompt: "Research ",
  },
  {
    label: "Analyze files",
    description: "Find patterns in docs and data.",
    icon: <FileText size={15} />,
    iconBg: "#eae8f3",
    prompt: "Analyze my files and ",
  },
  {
    label: "Create a task",
    description: "Build a reusable workflow.",
    icon: <Image size={15} />,
    iconBg: "#f2e9da",
    prompt: "Create a task for ",
  },
];

export function LandingPage({
  threads,
  documents,
  tasks,
  onNewChat,
  onSelectThread,
  onOpenSpace,
  onOpenTaskLibrary,
  onOpenSearch,
  onOpenSkillLibrary,
  onOpenTools,
  onUploadFiles,
}: LandingPageProps) {
  const [text, setText] = useState("");
  const [attachOpen, setAttachOpen] = useState(false);
  const [attachTab, setAttachTab] = useState<AttachTab>("device");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  function submit() {
    const val = text.trim();
    if (!val) return;
    onNewChat(val);
  }

  /** Auto-grow the textarea up to ~200 px then scroll */
  function handleTextChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setText(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  }

  return (
    <div className="lp-root">
      {/* ── Sidebar ── */}
      <aside className="lp-sidebar">
        <div className="lp-sidebar-top">
          {/* Brand */}
          <div className="lp-brand">
            <div className="lp-compass-mark">
              <svg viewBox="0 0 22 22" width="14" height="14" aria-hidden="true">
                <polygon points="11,2 13,11 11,13 9,11" fill="#132620" />
                <polygon points="11,13 13,11 11,20 9,11" fill="#132620" opacity="0.5" />
                <circle cx="11" cy="11" r="2" fill="#132620" />
              </svg>
            </div>
            <span className="lp-brand-name">DigiFlex-AI</span>
          </div>

          {/* Primary nav */}
          <nav className="lp-nav">
            <button className="lp-nav-item lp-nav-active" onClick={() => onNewChat()}>
              <div className="lp-nav-icon"><Plus size={13} /></div>
              <span>New chat</span>
              <span className="lp-kbd">⌘ N</span>
            </button>
            <button className="lp-nav-item" onClick={onOpenSearch}>
              <div className="lp-nav-icon"><Search size={13} /></div>
              <span>Search chats</span>
              <span className="lp-kbd-pill">⌘ K</span>
            </button>
            <button className="lp-nav-item" onClick={onOpenSpace}>
              <div className="lp-nav-icon"><Folder size={13} /></div>
              <span>Space</span>
            </button>
            <button className="lp-nav-item" onClick={onOpenTaskLibrary}>
              <div className="lp-nav-icon"><LayoutGrid size={13} /></div>
              <span>Task Library</span>
            </button>
            <button className="lp-nav-item" onClick={onOpenSkillLibrary}>
              <div className="lp-nav-icon"><Sparkles size={13} /></div>
              <span>Skill Library</span>
            </button>
            <button className="lp-nav-item" onClick={onOpenTools}>
              <div className="lp-nav-icon"><ShieldCheck size={13} /></div>
              <span>Tools &amp; permissions</span>
            </button>
          </nav>

          <div className="lp-divider" />

          {/* Recent chats */}
          <div className="lp-section-label">RECENT CHATS</div>
          <div className="lp-recent-nav">
            {threads.slice(0, 5).map((t) => (
              <button
                key={t.thread_id}
                className="lp-nav-item"
                onClick={() => onSelectThread(t.thread_id)}
              >
                <div className="lp-nav-icon"><MessageSquare size={12} /></div>
                <span className="lp-recent-title">{t.title}</span>
              </button>
            ))}
            {threads.length === 0 && (
              <span className="lp-no-chats">No chats yet</span>
            )}
          </div>
        </div>

        {/* Account footer */}
        <div className="lp-sidebar-footer">
          <div className="lp-divider" />
          <button className="lp-nav-item">
            <div className="lp-nav-icon"><HelpCircle size={13} /></div>
            <span>Help &amp; shortcuts</span>
          </button>
          <div className="lp-divider" />
          <div className="lp-account">
            <div className="lp-account-avatar">
              <User size={14} />
            </div>
            <div className="lp-account-detail">
              <span className="lp-account-name">Personal workspace</span>
              <span className="lp-account-plan">Free plan</span>
            </div>
            <ChevronDown size={12} className="lp-muted-icon" />
          </div>
        </div>
      </aside>

      {/* ── Main workspace ── */}
      <main className="lp-main">
        {/* Toolbar */}
        <div className="lp-toolbar">
          <div className="lp-breadcrumb">
            <span className="lp-breadcrumb-muted">Workspace</span>
            <ChevronRight size={12} className="lp-muted-icon" />
            <span className="lp-breadcrumb-active">New chat</span>
          </div>
          <div className="lp-toolbar-pill">
            <Lock size={12} />
            <span>Private workspace</span>
          </div>
        </div>

        {/* Scrollable content */}
        <div className="lp-scroll">
          <div className="lp-content">

            {/* Welcome banner */}
            <div className="lp-banner">
              <div className="lp-banner-left">
                <div className="lp-workspace-label">
                  <Sparkles size={10} />
                  <span>YOUR AI WORKSPACE</span>
                </div>
                <h1 className="lp-headline">What are we exploring?</h1>
                <p className="lp-subtext">
                  Ask a question, work with a file, or follow a curious thought.
                </p>
              </div>
              <div className="lp-banner-right">
                <CompassIllustration />
              </div>
            </div>

            {/* ── Prompt composer ── */}
            <div className="lp-composer">
              {/* Textarea */}
              <textarea
                ref={textareaRef}
                className="lp-composer-textarea"
                placeholder="Ask anything or drop a file…"
                rows={3}
                value={text}
                onChange={handleTextChange}
                onKeyDown={handleKeyDown}
                autoFocus
              />

              {/* Controls row */}
              <div className="lp-composer-controls">
                {/* Left: attach + tools */}
                <div className="lp-composer-tools">

                  {/* Attach popover */}
                  <div className="lp-attach-wrap">
                    <button
                      className="lp-ctrl-btn"
                      title="Attach file"
                      onClick={() => setAttachOpen((o) => !o)}
                    >
                      <Paperclip size={15} />
                      <span>Attach</span>
                    </button>

                    {attachOpen && (
                      <div className="lp-attach-popover">
                        {/* Popover header */}
                        <div className="lp-attach-header">
                          <div className="lp-attach-tabs">
                            {(["device", "space", "tasks"] as AttachTab[]).map((t) => (
                              <button
                                key={t}
                                className={`lp-attach-tab ${attachTab === t ? "lp-attach-tab-active" : ""}`}
                                onClick={() => setAttachTab(t)}
                              >
                                {t === "device" ? "💻 Device" : t === "space" ? "🗂️ Space" : "🏷️ Tasks"}
                              </button>
                            ))}
                          </div>
                          <button className="lp-attach-close" onClick={() => setAttachOpen(false)}>
                            <X size={13} />
                          </button>
                        </div>

                        {/* Device tab */}
                        {attachTab === "device" && (
                          <div className="lp-attach-body">
                            <button
                              className="lp-attach-pick-btn"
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
                                  setAttachOpen(false);
                                  e.target.value = "";
                                }
                              }}
                            />
                            <p className="lp-attach-hint">PDF, DOCX, CSV, TXT, images…</p>
                          </div>
                        )}

                        {/* Space tab */}
                        {attachTab === "space" && (
                          <div className="lp-attach-body">
                            {documents.length === 0 ? (
                              <p className="lp-attach-hint">No files in Space yet.</p>
                            ) : (
                              documents.map((d) => (
                                <button
                                  key={d.filename}
                                  className="lp-attach-file-btn"
                                  onClick={() => {
                                    setText((v) => v + (v ? "\n" : "") + `[File: ${d.filename}]`);
                                    setAttachOpen(false);
                                  }}
                                >
                                  📄 {d.filename}
                                </button>
                              ))
                            )}
                          </div>
                        )}

                        {/* Tasks tab */}
                        {attachTab === "tasks" && (
                          <div className="lp-attach-body">
                            {tasks.length === 0 ? (
                              <p className="lp-attach-hint">No saved tasks yet.</p>
                            ) : (
                              tasks.map((t) => (
                                <button
                                  key={t.name}
                                  className="lp-attach-file-btn"
                                  onClick={() => {
                                    setText(`#${t.name} `);
                                    setAttachOpen(false);
                                    textareaRef.current?.focus();
                                  }}
                                >
                                  #{t.name} — {t.summary}
                                </button>
                              ))
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                </div>

                {/* Right: model + send */}
                <div className="lp-composer-right">
                  <button className="lp-model-selector">
                    <span>Auto model</span>
                    <ChevronDown size={12} />
                  </button>
                  <button
                    className="lp-send-btn"
                    onClick={submit}
                    disabled={!text.trim()}
                    title="Send (Enter)"
                  >
                    <ArrowUp size={16} />
                  </button>
                </div>
              </div>
            </div>

            {/* Tool cards */}
            <div className="lp-tools-section">
              <div className="lp-section-header">
                <span className="lp-section-title">Start with a tool</span>
                <button className="lp-section-link">
                  <span>Explore tools</span>
                  <ArrowRight size={12} />
                </button>
              </div>
              <div className="lp-tool-cards">
                {TOOL_CARDS.map((card) => (
                  <button
                    key={card.label}
                    className="lp-tool-card"
                    onClick={() => {
                      setText(card.prompt);
                      textareaRef.current?.focus();
                    }}
                  >
                    <div className="lp-tool-card-top">
                      <div className="lp-tool-icon" style={{ background: card.iconBg }}>
                        {card.icon}
                      </div>
                      <ArrowRight size={13} className="lp-muted-icon" />
                    </div>
                    <div className="lp-tool-card-copy">
                      <span className="lp-tool-name">{card.label}</span>
                      <span className="lp-tool-desc">{card.description}</span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Recent activity */}
            {threads.length > 0 && (
              <div className="lp-recent-section">
                <div className="lp-section-header">
                  <span className="lp-section-title">Pick up where you left off</span>
                  <button className="lp-section-link">
                    <span>View history</span>
                    <ArrowRight size={12} />
                  </button>
                </div>
                <div className="lp-recent-list">
                  {threads.slice(0, 4).map((t, i) => (
                    <div key={t.thread_id}>
                      <button
                        className="lp-recent-row"
                        onClick={() => onSelectThread(t.thread_id)}
                      >
                        <MessageSquare size={14} className="lp-muted-icon" />
                        <span className="lp-recent-row-title">{t.title}</span>
                        <span className="lp-recent-row-meta">General chat</span>
                        <span className="lp-recent-row-date">Recent</span>
                        <ChevronRight size={13} className="lp-muted-icon" />
                      </button>
                      {i < Math.min(threads.length, 4) - 1 && (
                        <div className="lp-row-divider" />
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

          </div>
        </div>
      </main>
    </div>
  );
}
