import { useEffect, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import * as api from "./api";
import { Sidebar } from "./components/Sidebar";
import { LandingPage } from "./components/LandingPage";
import { ChatSearchDialog } from "./components/ChatSearchDialog";
import { AssistantMessage } from "./components/AssistantMessage";
import { ApprovalCard } from "./components/ApprovalCard";
import { QuestionCard, answerSummary, questionMarkdown } from "./components/QuestionCard";
import { AddFilesButton, AttachmentChips, AttachmentTray, splitLegacyFileTags, useFileDrop } from "./components/AttachmentChips";
import { SpaceDialog } from "./components/SpaceDialog";
import { KgViewerModal } from "./components/KgViewerModal";
import { FileViewerDrawer } from "./components/FileViewerDrawer";
import { ToolsDialog } from "./components/ToolsDialog";
import SkillsWorkspace from "./components/skills/SkillsWorkspace";
import { AgentPanel, EMPTY_ACTIVITY, todoProgress } from "./components/AgentPanel";
import { LiveSkillSteps, SkillStepsSummary, upsertStep } from "./components/SkillSteps";
import type { Attachment, ComposerFile, DocumentItem, Message, PendingApproval, PendingQuestion, QuestionAnswer, ReasoningStep, ThreadActivity, ThreadSummary, ToolDecision } from "./types";
import * as Dialog from "@radix-ui/react-dialog";
import { ArrowUp, ListChecks, Menu, PanelRight, Sparkles } from "lucide-react";

const queryClient = new QueryClient();
const NO_TEXT_WARNING = "No text could be read from this file, so answers can't use its contents.";
// How often to ask whether an uploaded file has been read yet (DFX-117).
const INDEXING_POLL_MS = 1500;

interface KgBuildingState {
  [filename: string]: { done: number; total: number } | undefined;
}

function AppInner() {
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadIdState] = useState<string | null>(null);
  const openThreadRef = useRef<string | null>(null);
  const [activity, setActivity] = useState<ThreadActivity>(EMPTY_ACTIVITY);
  const [liveSkills, setLiveSkills] = useState<string[]>([]);
  const [activityOpen, setActivityOpen] = useState(false);
  const [narrowActivity, setNarrowActivity] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [streamingText, setStreamingText] = useState("");
  // The running skill's tool steps (DFX-121); moved onto the answer when it's done.
  const [liveSteps, setLiveSteps] = useState<ReasoningStep[]>([]);
  const liveStepsRef = useRef<ReasoningStep[]>([]);
  // Which stream run is current: a finished run that is still receiving its
  // title (DFX-140) must not touch a newer run's busy state.
  const runRef = useRef(0);
  // The plan changed during the current run: only then show "Step k of n" (DFX-77).
  const [planLive, setPlanLive] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [selectedSkill, setSelectedSkill] = useState<string | null>(null);
  const [pendingApproval, setPendingApproval] = useState<PendingApproval | null>(null);
  const [pendingQuestion, setPendingQuestion] = useState<PendingQuestion | null>(null); // DFX-78
  // Paused on a card (approval or question): the composer waits for it.
  const paused = Boolean(pendingApproval || pendingQuestion);
  // One composer state shared by the Home screen and the chat screen, so a
  // file attached on either is shown and sent with the next message.
  const [input, setInput] = useState("");
  const [composerFiles, setComposerFiles] = useState<ComposerFile[]>([]);
  const uploadAborts = useRef(new Map<string, () => void>());
  // The server's upload limit: too-large files are refused before sending (DFX-104).
  const [uploadLimit, setUploadLimit] = useState<{ bytes: number; message: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [workspaceError, setWorkspaceError] = useState("");

  function setActiveThreadId(id: string | null) {
    if (openThreadRef.current !== id) { setActivity(EMPTY_ACTIVITY); setLiveSkills([]); }
    openThreadRef.current = id;
    setActiveThreadIdState(id);
  }
  function refreshActivity(id: string) {
    api.getThreadActivity(id).then((next) => { if (openThreadRef.current === id) setActivity(next); }).catch(() => {});
  }
  useEffect(() => {
    const media = window.matchMedia("(max-width: 1100px)");
    const update = () => { setNarrowActivity(media.matches); setActivityOpen(false); };
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [kgConfigured, setKgConfigured] = useState(false);
  const [kgBuilt, setKgBuilt] = useState<Set<string>>(new Set());
  const [kgBuilding, setKgBuilding] = useState<KgBuildingState>({});
  const [kgErrors, setKgErrors] = useState<Record<string, string>>({});
  const [kgViewerFile, setKgViewerFile] = useState<string | null>(null);
  const [viewerFile, setViewerFile] = useState<{ url: string; filename: string; extractedText?: boolean } | null>(null);

  const [spaceOpen, setSpaceOpen] = useState(false);
  const [spaceNotice, setSpaceNotice] = useState("");
  const [toolsOpen, setToolsOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [skillView, setSkillView] = useState<string | null>(null);

  // ⌘K / Ctrl+K to open search
  useEffect(() => {
    const shortcut = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [mobileSidebar, setMobileSidebar] = useState(false);
  useEffect(() => {
    const media = window.matchMedia("(max-width: 720px)");
    const update = () => { setMobileSidebar(media.matches); setSidebarOpen(false); };
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  const closeSidebarOnMobile = () => setSidebarOpen(false);

  const scrollRef = useRef<HTMLDivElement>(null);
  const chatDrop = useFileDrop(addFiles, busy || paused);

  // ---- initial load ----
  useEffect(() => {
    api.getThreads().then(setThreads).catch(() => {});
    api.getDocuments().then(setDocuments).catch(() => {});
    api.getKgConfig().then((c) => setKgConfigured(c.configured)).catch(() => {});
    api.getKgFilenames().then((r) => setKgBuilt(new Set(r.filenames))).catch(() => {});
    api.getLimits().then((l) => setUploadLimit({ bytes: l.max_upload_bytes, message: l.too_large_message })).catch(() => {});
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, streamingText, status, pendingApproval, pendingQuestion]);

  const refreshThreads = () => api.getThreads().then(setThreads).catch(() => {});
  const refreshDocuments = () => api.getDocuments().then(setDocuments).catch(() => {});

  // While Space lists a file that is still being read, refresh it (DFX-117).
  // A file that could not be read leaves Space; say why.
  const documentsIndexing = documents.some((d) => d.status === "indexing");
  const indexingIds = useRef(new Set<string>());
  useEffect(() => {
    const present = new Set(documents.map((d) => d.file_id));
    for (const id of indexingIds.current) {
      if (present.has(id)) continue;
      api.getFileStatus(id)
        .then((st) => st.status === "failed" && setWorkspaceError(st.error || "A file could not be read."))
        .catch(() => {}); // deleted by the user
    }
    indexingIds.current = new Set(documents.filter((d) => d.status === "indexing").map((d) => d.file_id));
    if (!documentsIndexing) return;
    const timer = window.setTimeout(refreshDocuments, INDEXING_POLL_MS);
    return () => window.clearTimeout(timer);
  }, [documents, documentsIndexing]);

  function ensureThreadId(): string {
    if (activeThreadId) return activeThreadId;
    const id = crypto.randomUUID();
    setActiveThreadId(id);
    return id;
  }

  async function runStream(gen: AsyncGenerator<any>, threadId: string) {
    const run = ++runRef.current;
    setPlanLive(false);
    let answered = false; // "done" seen: later errors belong to no message (DFX-140)
    setBusy(true);
    setStreamingText("");
    liveStepsRef.current = [];
    setLiveSteps([]);
    // The steps so far, kept on the answer (or error) they led to.
    const takeSteps = () => {
      const steps = liveStepsRef.current;
      liveStepsRef.current = [];
      setLiveSteps([]);
      return steps.length ? { steps } : {};
    };
    setStatus("Thinking...");
    setSelectedSkill(null);
    try {
      for await (const evt of gen) {
        if (evt.type === "token") {
          setStreamingText((t) => t + evt.text);
          setStatus(null);
        } else if (evt.type === "status") {
          setStatus(evt.text);
        } else if (evt.type === "reasoning_step") {
          if (openThreadRef.current === threadId) {
            liveStepsRef.current = upsertStep(liveStepsRef.current, {
              tool_call_id: evt.tool_call_id, index: evt.index, tool: evt.tool, summary: evt.summary, status: evt.status,
            });
            setLiveSteps(liveStepsRef.current);
          }
        } else if (evt.type === "skill_selected" && typeof evt.skill_name === "string") {
          setSelectedSkill(evt.skill_name);
          if (openThreadRef.current === threadId)
            setLiveSkills((names) => names.includes(evt.skill_name) ? names : [...names, evt.skill_name]);
        } else if (evt.type === "interrupt") {
          // Only in the chat that asked: the user may have switched chats meanwhile.
          if (openThreadRef.current !== threadId) continue;
          if (evt.kind === "question") {
            setPendingQuestion({ kind: "question", tool_call_id: evt.tool_call_id, questions: evt.questions });
          } else {
            setPendingApproval({ tool_calls: evt.tool_calls });
          }
          refreshActivity(threadId);
          setStatus(null);
          refreshThreads(); // a new chat is listed even while it waits for approval (DFX-139)
        } else if (evt.type === "done") {
          const steps = takeSteps();
          setMessages((m) => [...m, { role: "assistant", content: evt.full_text, ...steps }]);
          setStreamingText("");
          setStatus(null);
          // The answer is complete: list the chat now (DFX-139) and free the
          // composer; a new chat's title may still follow as a "title" event.
          answered = true;
          refreshThreads();
          if (run === runRef.current) {
            setBusy(false);
            setSelectedSkill(null);
          }
        } else if (evt.type === "todo_updated") {
          // The checklist ticks off live in the activity panel (DFX-77).
          if (openThreadRef.current === threadId) {
            setActivity((a) => ({ ...a, todos: evt.todos }));
            if (run === runRef.current) setPlanLive(true);
          }
        } else if (evt.type === "retract") {
          if (run === runRef.current) setStreamingText("");
        } else if (evt.type === "title") {
          refreshThreads(); // the model-written title (DFX-140)
        } else if (evt.type === "error") {
          refreshThreads();
          // After "done" (only the title was still coming) or once a newer run
          // started, an error is not this chat's answer: don't show it.
          if (answered || run !== runRef.current) continue;
          const steps = takeSteps();
          setMessages((m) => [...m, { role: "assistant", content: `⚠️ Something went wrong: ${evt.message}`, ...steps }]);
          setStreamingText("");
          setStatus(null);
        }
      }
    } catch (error) {
      if (answered || run !== runRef.current) return; // the stream dropped while only the title was pending
      const steps = takeSteps();
      setMessages((m) => [...m, { role: "assistant", content: error instanceof Error ? error.message : "The request failed. Please try again.", ...steps }]);
      setStatus(null);
      setStreamingText("");
    } finally {
      if (run === runRef.current) {
        setBusy(false);
        setSelectedSkill(null);
      }
      refreshActivity(threadId);
    }
  }

  // Send waits until every file is uploaded; a failed one must be retried or removed (DFX-101).
  const filesSettled = composerFiles.every((f) => f.status === "ready");
  const canSend = (text: string) => Boolean(text.trim() || composerFiles.length) && filesSettled && !busy;

  async function sendMessage(text: string) {
    if (!canSend(text)) return;
    const message = text.trim();
    const files: Attachment[] = composerFiles.map((f) => ({ file_id: f.file_id!, filename: f.filename! }));
    const threadId = ensureThreadId();
    setMessages((m) => [...m, { role: "user", content: message, ...(files.length ? { attachments: files } : {}) }]);
    setInput("");
    setComposerFiles([]);
    await runStream(api.streamChat(threadId, message, files), threadId);
  }

  /** After answering a card: if the chat is still paused (the request failed,
   *  or another tab already answered), show the card again instead of leaving
   *  the chat stuck (DFX-78 review). */
  async function restorePendingCard(threadId: string) {
    const pending = await api.getThreadApproval(threadId).catch(() => null);
    if (openThreadRef.current !== threadId || !pending) return;
    if (pending.kind === "question") {
      if (pending.questions?.length) setPendingQuestion(pending);
    } else if (pending.tool_calls?.length) {
      setPendingApproval(pending);
    }
  }

  async function decideApproval(decisions: Record<string, ToolDecision>) {
    if (!activeThreadId) return;
    const threadId = activeThreadId;
    setPendingApproval(null);
    await runStream(api.streamApprove(threadId, decisions), threadId);
    await restorePendingCard(threadId);
  }

  async function answerQuestion(answers: QuestionAnswer[] | null) {
    if (!activeThreadId || !pendingQuestion) return;
    const { questions } = pendingQuestion;
    setPendingQuestion(null);
    // The exchange stays in the chat, as a reopened chat shows it.
    setMessages((m) => [
      ...m,
      { role: "assistant", content: questionMarkdown(questions) },
      { role: "user", content: answerSummary(questions, answers) },
    ]);
    const threadId = activeThreadId;
    await runStream(api.streamAnswer(threadId, answers ? { answers } : { skipped: true }), threadId);
    await restorePendingCard(threadId);
  }

  async function switchThread(id: string) {
    closeSidebarOnMobile();
    if (id === activeThreadId) return;
    if (activeThreadId && messages.length > 0) api.finalizeTitle(activeThreadId).then(refreshThreads);
    setActiveThreadId(id);
    setSelectedSkill(null);
    setPendingApproval(null);
    setPendingQuestion(null);
    setStreamingText("");
    setStatus(null);
    liveStepsRef.current = [];
    setLiveSteps([]);
    const [msgs, approval] = await Promise.all([
      api.getThreadMessages(id),
      api.getThreadApproval(id).catch(() => null),
    ]);
    if (openThreadRef.current !== id) return;
    setMessages(msgs);
    // A chat left paused on a tool approval or a question shows its card again.
    if (approval && approval.kind === "question") {
      setPendingQuestion(approval.questions?.length ? approval : null);
    } else {
      setPendingApproval(approval && approval.tool_calls?.length ? approval : null);
    }
    refreshActivity(id);
  }

  function newChat() {
    closeSidebarOnMobile();
    if (activeThreadId && messages.length > 0) api.finalizeTitle(activeThreadId).then(refreshThreads);
    setActiveThreadId(null);
    setSelectedSkill(null);
    setMessages([]);
    setPendingApproval(null);
    setPendingQuestion(null);
    setStreamingText("");
    setStatus(null);
    liveStepsRef.current = [];
    setLiveSteps([]);
  }

  async function deleteThreadHandler(id: string) {
    await api.deleteThread(id);
    setThreads((t) => t.filter((x) => x.thread_id !== id));
    if (id === activeThreadId) newChat();
  }

  // ---- Space / documents ----
  // Space dialog: upload to Space only (nothing is attached to the message).
  async function uploadToSpace(files: FileList) {
    setWorkspaceError("");
    setSpaceNotice("");
    const notes: string[] = [];
    try {
      for (const file of Array.from(files)) {
        const saved = await api.uploadDocument(file);
        if (saved.duplicate) notes.push(`"${file.name}" is already in Space as "${saved.filename}".`);
        else if (saved.readable === false) notes.push(`No text could be read from "${saved.filename}".`);
      }
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : "The file could not be uploaded.");
    } finally {
      setSpaceNotice(notes.join(" "));
      await refreshDocuments();
    }
  }

  /** Space → "New chat": a new chat with this file already attached (DFX-102). */
  function startChatWithFile(doc: DocumentItem) {
    setSpaceOpen(false);
    setSpaceNotice("");
    newChat();
    uploadAborts.current.forEach((abort) => abort());
    const key = crypto.randomUUID();
    setComposerFiles([{
      key,
      name: doc.filename,
      size: doc.size ?? 0,
      status: doc.status === "indexing" ? "indexing" : "ready",
      progress: 1,
      file_id: doc.file_id,
      filename: doc.filename,
      warning: doc.status === "no_text" ? NO_TEXT_WARNING : undefined,
    }]);
    if (doc.status === "indexing") pollIndexing(key, doc.file_id);
  }

  /** Space → "Open chat": the conversation the file was first sent in. */
  function openChatFromSpace(threadId: string) {
    setSpaceOpen(false);
    setSpaceNotice("");
    void switchThread(threadId).catch(() => setWorkspaceError("This conversation could not open. Please try again."));
  }

  // ---- Composer files (DFX-100 / DFX-101) ----
  const updateFile = (key: string, patch: Partial<ComposerFile>) =>
    setComposerFiles((prev) => prev.map((f) => (f.key === key ? { ...f, ...patch } : f)));

  function startUpload(key: string, file: File) {
    const { promise, abort } = api.uploadDocumentWithProgress(file, (progress) => updateFile(key, { progress }));
    uploadAborts.current.set(key, abort);
    promise
      .then((saved) => {
        // Use the name the server saved the file under: it may differ from
        // the local name (cleaned, or "report (2).pdf" for a repeat).
        const common = {
          progress: 1,
          file_id: saved.file_id,
          filename: saved.filename,
          note: saved.duplicate ? "Already in Space" : undefined,
        };
        if (saved.status === "indexing") {
          // Stored; the server reads it in the background (DFX-117). Keep
          // the File so a failed read can be retried.
          updateFile(key, { ...common, status: "indexing" });
          pollIndexing(key, saved.file_id);
        } else {
          updateFile(key, {
            ...common,
            status: "ready",
            file: undefined,
            warning: saved.readable === false ? NO_TEXT_WARNING : undefined,
          });
        }
        refreshDocuments();
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return; // removed
        updateFile(key, { status: "failed", error: error instanceof Error ? error.message : "Upload failed" });
      })
      .finally(() => {
        if (uploadAborts.current.get(key) === abort) uploadAborts.current.delete(key);
      });
  }

  /** Ask the server how reading an uploaded file is going until it is ready
   *  or failed (DFX-117). Removing the chip stops it. */
  function pollIndexing(key: string, fileId: string) {
    let timer = 0;
    let stopped = false;
    const stop = () => {
      stopped = true;
      window.clearTimeout(timer);
    };
    uploadAborts.current.set(key, stop);
    const finish = (patch: Partial<ComposerFile>) => {
      if (uploadAborts.current.get(key) === stop) uploadAborts.current.delete(key);
      updateFile(key, patch);
      refreshDocuments();
    };
    const check = async () => {
      if (stopped) return;
      let st: api.FileStatus | null = null;
      let gone = false;
      try {
        st = await api.getFileStatus(fileId);
      } catch (error) {
        gone = error instanceof Error && /no longer in Space/.test(error.message);
      }
      if (stopped) return;
      if (gone) finish({ status: "failed", error: "This file is no longer in Space." });
      else if (st?.status === "failed") finish({ status: "failed", error: st.error || "The file could not be read." });
      else if (st && st.status !== "indexing")
        finish({ status: "ready", file: undefined, warning: st.readable === false ? NO_TEXT_WARNING : undefined });
      else timer = window.setTimeout(check, INDEXING_POLL_MS); // still reading, or a network blip
    };
    timer = window.setTimeout(check, INDEXING_POLL_MS);
  }

  function addFiles(files: File[]) {
    const added: ComposerFile[] = files.map((file) => {
      const base = { key: crypto.randomUUID(), name: file.name || "pasted file", size: file.size, progress: 0 };
      // Too large: say so now, without sending it (retrying wouldn't help).
      if (uploadLimit && file.size > uploadLimit.bytes)
        return { ...base, status: "failed" as const, error: uploadLimit.message };
      return { ...base, status: "uploading" as const, file };
    });
    setComposerFiles((prev) => [...prev, ...added]);
    added.forEach((f) => f.status === "uploading" && startUpload(f.key, f.file!));
  }

  function retryFile(key: string) {
    const f = composerFiles.find((x) => x.key === key);
    if (!f?.file) return;
    updateFile(key, { status: "uploading", progress: 0, error: undefined });
    startUpload(key, f.file);
  }

  /** Open an attached (Space) file in the viewer (DFX-107). Old messages
   *  only know the file's name, so it is looked up in Space. */
  async function openAttachment(file: Attachment) {
    let id = file.file_id;
    if (!id) {
      const find = (docs: DocumentItem[]) => docs.find((d) => d.filename === file.filename)?.file_id;
      id = find(documents) ?? find(await api.getDocuments().catch(() => documents)) ?? "";
    }
    if (!id) {
      setWorkspaceError(`"${file.filename}" is no longer in Space, so it can't be opened.`);
      return;
    }
    setViewerFile({ url: `/api/files/${encodeURIComponent(id)}`, filename: file.filename, extractedText: true });
  }

  function removeFile(key: string) {
    uploadAborts.current.get(key)?.(); // cancel an upload still in progress
    setComposerFiles((prev) => prev.filter((f) => f.key !== key));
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

  const errorNotice = workspaceError ? (
    <div className="workspace-error" role="alert">
      {workspaceError}
      <button onClick={() => setWorkspaceError("")} aria-label="Dismiss error">×</button>
    </div>
  ) : null;

  const spaceDialog = (
    <SpaceDialog
      onClose={() => { setSpaceOpen(false); setSpaceNotice(""); }}
      documents={documents}
      threads={threads}
      notice={spaceNotice}
      onUploadFiles={(files) => uploadToSpace(files)}
      onDeleteDocument={deleteDocument}
      onClearDocuments={() => api.clearDocuments().then(refreshDocuments)}
      onViewFile={(d) => openAttachment({ file_id: d.file_id, filename: d.filename })}
      onStartChat={startChatWithFile}
      onOpenChat={openChatFromSpace}
      kgStatus={{ configured: kgConfigured, built: kgBuilt, building: kgBuilding, errors: kgErrors }}
      onBuildKg={buildKg}
      onViewKg={(f) => { setSpaceOpen(false); setKgViewerFile(f); }}
      onDeleteKg={deleteKgHandler}
    />
  );

  const searchDialog = searchOpen ? (
    <ChatSearchDialog
      onClose={() => setSearchOpen(false)}
      onSelect={(id) => {
        setSearchOpen(false);
        void switchThread(id).catch(() => setWorkspaceError("This conversation could not open. Please try again."));
      }}
    />
  ) : null;

  // Show skill library when navigated there
  if (skillView !== null) {
    const mode = skillView === "skills" ? "library"
      : skillView === "skills/new" ? "builder"
      : "details";
    const skillId = mode === "details" ? skillView.replace("skills/", "") : undefined;
    return (
      <SkillsWorkspace
        mode={mode}
        skillId={skillId}
        onNavigate={(path) => {
          if (path === "chat") setSkillView(null);
          else setSkillView(path);
        }}
      />
    );
  }

  // Show landing page when no active chat
  const isLanding = messages.length === 0 && !streamingText && !paused && !activeThreadId;

  if (isLanding) {
    return (
      <>
        {errorNotice}
        {searchDialog}
        <LandingPage
          threads={threads}
          text={input}
          onTextChange={setInput}
          files={composerFiles}
          canSend={canSend(input)}
          onSend={() => sendMessage(input)}
          onAddFiles={addFiles}
          onRemoveFile={removeFile}
          onRetryFile={retryFile}
          onOpenFile={openAttachment}
          onNewChat={() => setActiveThreadId(crypto.randomUUID())}
          onSelectThread={switchThread}
          onOpenSpace={() => setSpaceOpen(true)}
          onOpenSearch={() => setSearchOpen(true)}
          onOpenSkillLibrary={() => setSkillView("skills")}
          onOpenTools={() => setToolsOpen(true)}
          onOpenMenu={() => setSidebarOpen(true)}
        />
        {/* Phones (DFX-108): Home's sidebar is hidden, so its menu button opens
            the chat screen's navigation drawer. Each item closes it first. */}
        <Dialog.Root open={mobileSidebar && sidebarOpen} onOpenChange={setSidebarOpen}>
          <Dialog.Portal>
            <div className="app-shell home-drawer-host">
              <Dialog.Overlay className="chat-drawer-overlay" />
              <Dialog.Content className="chat-drawer" aria-describedby={undefined}>
                <Dialog.Title className="sr-only">Navigation</Dialog.Title>
                <Sidebar
                  open
                  onCloseMobile={closeSidebarOnMobile}
                  threads={threads}
                  activeThreadId={null}
                  onSelectThread={switchThread}
                  onNewChat={newChat}
                  onDeleteThread={deleteThreadHandler}
                  onOpenSpace={() => { closeSidebarOnMobile(); setSpaceOpen(true); }}
                  onOpenSearch={() => { closeSidebarOnMobile(); setSearchOpen(true); }}
                  onOpenSkillLibrary={() => { closeSidebarOnMobile(); setSkillView("skills"); }}
                  onOpenTools={() => { closeSidebarOnMobile(); setToolsOpen(true); }}
                />
              </Dialog.Content>
            </div>
          </Dialog.Portal>
        </Dialog.Root>
        {toolsOpen && <ToolsDialog onClose={() => setToolsOpen(false)} />}
        {spaceOpen && spaceDialog}
        {kgViewerFile && <KgViewerModal filename={kgViewerFile} onClose={() => setKgViewerFile(null)} />}
        {viewerFile && (
          <FileViewerDrawer
            url={viewerFile.url}
            filename={viewerFile.filename}
            extractedText={viewerFile.extractedText}
            onClose={() => setViewerFile(null)}
          />
        )}
      </>
    );
  }

  const hasChat = messages.length > 0 || Boolean(streamingText) || paused;
  const shownActivity: typeof activity = {
    ...activity,
    skills: [...activity.skills, ...liveSkills
      .filter((name) => !activity.skills.some((s) => s.name === name))
      .map((name) => ({ name }))],
  };

  const sidebarEl = (
    <Sidebar
      open={sidebarOpen}
      onCloseMobile={closeSidebarOnMobile}
      threads={threads}
      activeThreadId={activeThreadId}
      onSelectThread={switchThread}
      onNewChat={newChat}
      onDeleteThread={deleteThreadHandler}
      onOpenSpace={() => { closeSidebarOnMobile(); setSpaceOpen(true); }}
      onOpenSearch={() => setSearchOpen(true)}
      onOpenSkillLibrary={() => setSkillView("skills")}
      onOpenTools={() => { closeSidebarOnMobile(); setToolsOpen(true); }}
    />
  );

  return (
    <div className="app-shell">
      {errorNotice}
      {searchDialog}
      <a className="chat-skip-link" href="#chat-message-input">Skip to message composer</a>

      <Dialog.Root open={mobileSidebar && sidebarOpen} onOpenChange={setSidebarOpen}>
        {mobileSidebar ? (
          <>
            <Dialog.Overlay className="chat-drawer-overlay" />
            <Dialog.Content className="chat-drawer" aria-describedby={undefined}>
              <Dialog.Title className="sr-only">Chat navigation</Dialog.Title>
              {sidebarEl}
            </Dialog.Content>
          </>
        ) : sidebarEl}

        <main className="chat-main">
          <header className="chat-topbar">
            <Dialog.Trigger asChild>
              <button className="icon-button chat-menu-toggle" aria-label="Open menu">
                <Menu size={20} />
              </button>
            </Dialog.Trigger>
            <span className="mobile-topbar-title">
              {activeThreadId
                ? threads.find((t) => t.thread_id === activeThreadId)?.title || "New chat"
                : "New chat"}
            </span>
            {hasChat && narrowActivity && (
              <button className="chat-activity-toggle" aria-label="Show conversation activity" onClick={() => setActivityOpen(true)}>
                <PanelRight size={16} /><span>Activity</span>
              </button>
            )}
            <span className="chat-topbar-detail">DigiFlex-AI</span>
          </header>

          <div className="chat-scroll" ref={scrollRef}>
            {selectedSkill && (
              <div className="chat-skill-indicator">
                <Sparkles size={14} />
                <span>Using skill: <strong>{selectedSkill}</strong></span>
              </div>
            )}
            {messages.length === 0 && !streamingText && !paused ? (
              <div className="chat-welcome">
                <span className="chat-eyebrow">A little clarity starts here</span>
                <h1>What can I help you with?</h1>
                <p>Ask a question, untangle an idea, or work through something together.</p>
                <div className="chat-suggestions" role="group" aria-label="Suggested prompts">
                  {[
                    ["Write something", "Help me write a clear, friendly email about "],
                    ["Understand a topic", "Explain in simple terms how "],
                    ["Find a fresh idea", "Help me brainstorm ideas for "],
                  ].map(([label, prompt]) => (
                    <button
                      key={label}
                      onClick={() => {
                        setInput(prompt ?? "");
                        document.getElementById("chat-message-input")?.focus();
                      }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <>
                {messages.map((m, i) =>
                  m.role === "user" ? (
                    <UserMessage key={i} message={m} onOpenFile={openAttachment} />
                  ) : (
                    <div key={i} className="chat-message assistant">
                      {m.steps && <SkillStepsSummary steps={m.steps} />}
                      <AssistantMessage text={m.content} documents={documents} />
                    </div>
                  ),
                )}
                {status && !paused && (
                  <div className="status-line" role="status">
                    {status === "Thinking..." ? "🤔" : status.startsWith("Running skill") ? <><Sparkles size={13} /> {status}</> : "🔎 " + status}
                  </div>
                )}
                {/* Where the checklist is up to, while the work runs (DFX-77). */}
                {busy && planLive && todoProgress(activity.todos) && (
                  <div className="status-line todo-progress" role="status">
                    <ListChecks size={13} /> {todoProgress(activity.todos)}
                  </div>
                )}
                {/* The running skill's tool steps, under "Running skill…" (DFX-121). */}
                {busy && <LiveSkillSteps steps={liveSteps} />}
                {streamingText && (
                  <div className="chat-message assistant">
                    <AssistantMessage text={streamingText} documents={documents} />
                  </div>
                )}
                {pendingApproval && <ApprovalCard approval={pendingApproval} onDecide={decideApproval} />}
                {pendingQuestion && (
                  <QuestionCard key={pendingQuestion.tool_call_id} pending={pendingQuestion} onAnswer={answerQuestion} />
                )}
              </>
            )}
          </div>

          <div className="composer">
            <form
              className={`composer-input${chatDrop.dragging ? " is-dragging" : ""}`}
              {...chatDrop.dropProps}
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage(input);
              }}
            >
              <AttachmentTray files={composerFiles} onRemove={removeFile} onRetry={retryFile} onOpen={openAttachment} />
              <textarea
                onPaste={chatDrop.onPaste}
                id="chat-message-input"
                aria-label="Message"
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    if (!paused) sendMessage(input);
                  }
                }}
                placeholder="Ask anything…"
                disabled={busy || paused}
              />
              <div className="composer-actions">
                <AddFilesButton onFiles={addFiles} disabled={busy || paused} />
                <button
                  type="submit"
                  aria-label="Send message"
                  className="icon-button send-button"
                  disabled={!canSend(input) || paused}
                >
                  <ArrowUp size={19} />
                </button>
              </div>
            </form>
            <p className="composer-note">Enter to send · Shift+Enter for a new line</p>
            <p className="composer-note">AI can make mistakes. Double-check important details.</p>
          </div>
        </main>
      </Dialog.Root>

      {hasChat && !narrowActivity && (
        <aside className="chat-activity" aria-label="Conversation activity">
          <AgentPanel
            activity={shownActivity}
            documents={documents}
            onOpenFile={(url, filename) => setViewerFile({ url, filename })}
            onOpenUpload={(filename) => openAttachment({ file_id: "", filename })}
          />
        </aside>
      )}
      <Dialog.Root open={hasChat && narrowActivity && activityOpen} onOpenChange={setActivityOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="chat-drawer-overlay" />
          <Dialog.Content className="chat-activity-drawer" aria-describedby={undefined}>
            <Dialog.Title className="sr-only">Conversation activity</Dialog.Title>
            <AgentPanel
              activity={shownActivity}
              documents={documents}
              onOpenFile={(url, filename) => {
                setActivityOpen(false);
                setViewerFile({ url, filename });
              }}
              onOpenUpload={(filename) => {
                setActivityOpen(false);
                openAttachment({ file_id: "", filename });
              }}
            />
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>

      {viewerFile && (
        <FileViewerDrawer
          url={viewerFile.url}
          filename={viewerFile.filename}
          extractedText={viewerFile.extractedText}
          onClose={() => setViewerFile(null)}
        />
      )}
      {spaceOpen && spaceDialog}
      {kgViewerFile && <KgViewerModal filename={kgViewerFile} onClose={() => setKgViewerFile(null)} />}
      {toolsOpen && <ToolsDialog onClose={() => setToolsOpen(false)} />}
    </div>
  );
}

/** A user message: its files as chips, then its text. Old messages carried
 *  files as "[File: name]" text; those show as chips too. */
function UserMessage({ message, onOpenFile }: { message: Message; onOpenFile: (file: Attachment) => void }) {
  const legacy = message.attachments?.length ? null : splitLegacyFileTags(message.content);
  const files = message.attachments?.length ? message.attachments : legacy!.attachments;
  const text = legacy ? legacy.text : message.content;
  return (
    <div className="chat-message user">
      <AttachmentChips attachments={files} onOpen={onOpenFile} />
      {text}
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AppInner />
    </QueryClientProvider>
  );
}
