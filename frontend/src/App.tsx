import { useEffect, useRef, useState } from "react";
import * as api from "./api";
import { Sidebar } from "./components/Sidebar";
import { WelcomeScreen } from "./components/WelcomeScreen";
import { AssistantMessage } from "./components/AssistantMessage";
import { ApprovalCard } from "./components/ApprovalCard";
import { UploadPopover } from "./components/UploadPopover";
import { SaveTaskDialog, TaskLibraryDialog } from "./components/TaskDialogs";
import { KgViewerModal } from "./components/KgViewerModal";
import type { DocumentItem, Message, PendingApproval, SavedTask, ThreadSummary } from "./types";
import { Send } from "lucide-react";

interface KgBuildingState {
  [filename: string]: { done: number; total: number } | undefined;
}

export default function App() {
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [streamingText, setStreamingText] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [pendingApproval, setPendingApproval] = useState<PendingApproval | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [tasks, setTasks] = useState<SavedTask[]>([]);
  const [kgConfigured, setKgConfigured] = useState(false);
  const [kgBuilt, setKgBuilt] = useState<Set<string>>(new Set());
  const [kgBuilding, setKgBuilding] = useState<KgBuildingState>({});
  const [kgErrors, setKgErrors] = useState<Record<string, string>>({});
  const [kgViewerFile, setKgViewerFile] = useState<string | null>(null);

  const [taskLibraryOpen, setTaskLibraryOpen] = useState(false);
  const [taskDraft, setTaskDraft] = useState<any | null>(null);

  const scrollRef = useRef<HTMLDivElement>(null);

  // ---- initial load ----
  useEffect(() => {
    api.getThreads().then(setThreads).catch(() => {});
    api.getDocuments().then(setDocuments).catch(() => {});
    api.getTasks().then(setTasks).catch(() => {});
    api.getKgConfig().then((c) => setKgConfigured(c.configured)).catch(() => {});
    api.getKgFilenames().then((r) => setKgBuilt(new Set(r.filenames))).catch(() => {});
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, streamingText, status, pendingApproval]);

  const refreshThreads = () => api.getThreads().then(setThreads).catch(() => {});
  const refreshDocuments = () => api.getDocuments().then(setDocuments).catch(() => {});
  const refreshTasks = () => api.getTasks().then(setTasks).catch(() => {});

  function ensureThreadId(): string {
    if (activeThreadId) return activeThreadId;
    const id = crypto.randomUUID();
    setActiveThreadId(id);
    return id;
  }

  async function runStream(gen: AsyncGenerator<any>) {
    setBusy(true);
    setStreamingText("");
    setStatus("Thinking...");
    try {
      for await (const evt of gen) {
        if (evt.type === "token") {
          setStreamingText((t) => t + evt.text);
          setStatus(null);
        } else if (evt.type === "status") {
          setStatus(evt.text);
        } else if (evt.type === "interrupt") {
          setPendingApproval({ tool_name: evt.tool_name, tool_args: evt.tool_args });
          setStatus(null);
        } else if (evt.type === "done") {
          setMessages((m) => [...m, { role: "assistant", content: evt.full_text }]);
          setStreamingText("");
          setStatus(null);
          if (evt.title) refreshThreads();
        } else if (evt.type === "error") {
          setMessages((m) => [...m, { role: "assistant", content: `⚠️ Something went wrong: ${evt.message}` }]);
          setStreamingText("");
          setStatus(null);
        }
      }
    } finally {
      setBusy(false);
    }
  }

  async function sendMessage(text: string) {
    if (!text.trim() || busy) return;
    const threadId = ensureThreadId();
    setMessages((m) => [...m, { role: "user", content: text }]);
    setInput("");
    await runStream(api.streamChat(threadId, text));
  }

  async function decideApproval(action: "approve" | "edit" | "skip", args?: Record<string, any>) {
    if (!activeThreadId) return;
    setPendingApproval(null);
    await runStream(api.streamApprove(activeThreadId, action, args));
  }

  async function switchThread(id: string) {
    if (id === activeThreadId) return;
    if (activeThreadId && messages.length > 0) {
      api.finalizeTitle(activeThreadId).then(refreshThreads);
    }
    setActiveThreadId(id);
    setPendingApproval(null);
    setStreamingText("");
    setStatus(null);
    const msgs = await api.getThreadMessages(id);
    setMessages(msgs);
  }

  function newChat() {
    if (activeThreadId && messages.length > 0) {
      api.finalizeTitle(activeThreadId).then(refreshThreads);
    }
    setActiveThreadId(null);
    setMessages([]);
    setPendingApproval(null);
    setStreamingText("");
    setStatus(null);
  }

  async function deleteThreadHandler(id: string) {
    await api.deleteThread(id);
    setThreads((t) => t.filter((x) => x.thread_id !== id));
    if (id === activeThreadId) newChat();
  }

  // ---- Space / documents ----
  async function uploadFiles(files: FileList, noteInChat: boolean) {
    for (const file of Array.from(files)) {
      await api.uploadDocument(file);
      if (noteInChat) {
        const threadId = ensureThreadId();
        const note = await api.noteFileInConversation(threadId, file.name);
        setMessages((m) => [...m, note]);
      }
    }
    refreshDocuments();
  }

  async function attachSpaceFile(filename: string) {
    const threadId = ensureThreadId();
    const note = await api.noteFileInConversation(threadId, filename);
    setMessages((m) => [...m, note]);
  }

  async function deleteDocument(filename: string) {
    await api.deleteDocument(filename);
    refreshDocuments();
  }

  // ---- Knowledge graph ----
  async function buildKg(filename: string) {
    setKgErrors((e) => ({ ...e, [filename]: "" }));
    setKgBuilding((b) => ({ ...b, [filename]: { done: 0, total: 1 } }));
    for await (const evt of api.streamKgBuild(filename)) {
      if (evt.type === "progress") {
        setKgBuilding((b) => ({ ...b, [filename]: { done: evt.done, total: evt.total } }));
      } else if (evt.type === "done") {
        setKgBuilding((b) => ({ ...b, [filename]: undefined }));
        if (evt.stats.has_graph) {
          setKgBuilt((s) => new Set(s).add(filename));
          setKgViewerFile(filename);
        } else {
          setKgErrors((e) => ({ ...e, [filename]: "No entities extracted from this file." }));
        }
      } else if (evt.type === "error") {
        setKgBuilding((b) => ({ ...b, [filename]: undefined }));
        setKgErrors((e) => ({ ...e, [filename]: evt.message }));
      }
    }
  }

  async function deleteKgHandler(filename: string) {
    await api.deleteKg(filename);
    setKgBuilt((s) => {
      const next = new Set(s);
      next.delete(filename);
      return next;
    });
  }

  // ---- Tasks ----
  async function startSaveTaskFlow(threadId?: string) {
    const msgs = threadId && threadId !== activeThreadId ? await api.getThreadMessages(threadId) : messages;
    const lastAssistant = [...msgs].reverse().find((m) => m.role === "assistant");
    if (!lastAssistant) return;
    const transcript = msgs.map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`).join("\n\n");
    const draft = await api.draftTask(transcript, lastAssistant.content);
    setTaskDraft({
      name: "",
      summary: draft.summary,
      instructions: draft.instructions,
      schema: draft.schema_def,
    });
  }

  function editTask(task: SavedTask) {
    setTaskLibraryOpen(false);
    setTaskDraft({
      originalName: task.name,
      name: task.name,
      summary: task.summary,
      instructions: task.instructions,
      schema: task.schema,
    });
  }

  const canSaveTask = messages.some((m) => m.role === "assistant") && !pendingApproval;

  return (
    <div className="app-shell">
      <Sidebar
        threads={threads}
        activeThreadId={activeThreadId}
        onSelectThread={switchThread}
        onNewChat={newChat}
        onDeleteThread={deleteThreadHandler}
        onSaveAsTask={startSaveTaskFlow}
        onOpenTaskLibrary={() => setTaskLibraryOpen(true)}
        documents={documents}
        onUploadFiles={(files) => uploadFiles(files, false)}
        onDeleteDocument={deleteDocument}
        onClearDocuments={() => api.clearDocuments().then(refreshDocuments)}
        kgStatus={{ configured: kgConfigured, built: kgBuilt, building: kgBuilding, errors: kgErrors }}
        onBuildKg={buildKg}
        onViewKg={setKgViewerFile}
        onDeleteKg={deleteKgHandler}
        canSaveTask={canSaveTask}
      />

      <main className="chat-main">
        <div className="chat-scroll" ref={scrollRef}>
          {messages.length === 0 && !streamingText && !pendingApproval ? (
            <WelcomeScreen />
          ) : (
            <>
              {messages.map((m, i) =>
                m.role === "user" ? (
                  <div key={i} className="chat-message user">
                    {m.content}
                  </div>
                ) : (
                  <div key={i} className="chat-message assistant">
                    <AssistantMessage text={m.content} documents={documents} />
                  </div>
                ),
              )}

              {streamingText && (
                <div className="chat-message assistant">
                  <AssistantMessage text={streamingText} documents={documents} />
                </div>
              )}

              {status && !pendingApproval && <div className="status-line">{status === "Thinking..." ? "🤔" : "🔎"} {status}</div>}

              {pendingApproval && <ApprovalCard approval={pendingApproval} onDecide={decideApproval} />}
            </>
          )}
        </div>

        <div className="composer">
          <div className="composer-toolbar">
            <UploadPopover
              documents={documents}
              tasks={tasks}
              onUploadFiles={(files) => uploadFiles(files, true)}
              onAttachSpaceFile={attachSpaceFile}
              onPickTask={(name) => setInput(`#${name} `)}
            />
          </div>
          <form
            className="composer-input"
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage(input);
            }}
          >
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Type here"
              disabled={busy || Boolean(pendingApproval)}
            />
            <button type="submit" className="icon-button send-button" disabled={busy || Boolean(pendingApproval)}>
              <Send size={16} />
            </button>
          </form>
        </div>
      </main>

      {taskLibraryOpen && (
        <TaskLibraryDialog
          tasks={tasks}
          onClose={() => setTaskLibraryOpen(false)}
          onEdit={editTask}
          onChanged={refreshTasks}
        />
      )}

      {taskDraft && (
        <SaveTaskDialog
          draft={taskDraft}
          onClose={() => setTaskDraft(null)}
          onSaved={() => {
            setTaskDraft(null);
            refreshTasks();
          }}
        />
      )}

      {kgViewerFile && <KgViewerModal filename={kgViewerFile} onClose={() => setKgViewerFile(null)} />}
    </div>
  );
}