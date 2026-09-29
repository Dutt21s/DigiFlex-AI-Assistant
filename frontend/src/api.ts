import type {
  ChatEvent,
  DocumentItem,
  KgBuildEvent,
  KgInfo,
  Message,
  SavedTask,
  ThreadSummary,
} from "./types";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text.slice(0, 300) || `Request failed (${res.status})`);
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? ((await res.json()) as T) : (undefined as T);
}

// POST endpoints that stream Server-Sent Events back use fetch's readable
// stream (not EventSource — EventSource can't send a POST body), parsed by
// hand: split on the SSE "data: ...\n\n" frame format.
async function* streamSSE<T>(path: string, body: unknown): AsyncGenerator<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.body) throw new Error("No response stream");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;
      yield JSON.parse(line.slice(6)) as T;
    }
  }
}

export const streamChat = (threadId: string, message: string) =>
  streamSSE<ChatEvent>("/api/chat/stream", { thread_id: threadId, message });

export const streamApprove = (
  threadId: string,
  action: "approve" | "edit" | "skip",
  args?: Record<string, any>,
) => streamSSE<ChatEvent>("/api/chat/approve", { thread_id: threadId, action, args });

export const streamKgBuild = (filename: string) =>
  streamSSE<KgBuildEvent>(`/api/kg/${encodeURIComponent(filename)}/build`, {});

// ---- Threads ----
export const getThreads = () => req<ThreadSummary[]>("/api/threads");
export const deleteThread = (id: string) => req(`/api/threads/${id}`, { method: "DELETE" });
export const getThreadMessages = (id: string) => req<Message[]>(`/api/threads/${id}/messages`);
export const finalizeTitle = (id: string) =>
  req<{ title: string | null }>(`/api/threads/${id}/finalize-title`, { method: "POST" });
export const noteFileInConversation = (id: string, filename: string) =>
  req<Message>(`/api/threads/${id}/note-file`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
  });

// ---- Documents / Space ----
export const getDocuments = () => req<DocumentItem[]>("/api/documents");
export const uploadDocument = (file: File) => {
  const form = new FormData();
  form.append("file", file);
  return req<{ filename: string; rag_chunks: number }>("/api/documents", {
    method: "POST",
    body: form,
  });
};
export const deleteDocument = (filename: string) =>
  req(`/api/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
export const clearDocuments = () => req("/api/documents", { method: "DELETE" });
export const documentDownloadUrl = (filename: string) =>
  `/api/documents/${encodeURIComponent(filename)}/download`;

// ---- Knowledge Graph ----
export const getKgConfig = () => req<{ configured: boolean }>("/api/kg-config");
export const getKgFilenames = () => req<{ filenames: string[] }>("/api/kg");
export const getKg = (filename: string) => req<KgInfo>(`/api/kg/${encodeURIComponent(filename)}`);
export const deleteKg = (filename: string) =>
  req(`/api/kg/${encodeURIComponent(filename)}`, { method: "DELETE" });

// ---- Tasks ----
export const getTasks = () => req<SavedTask[]>("/api/tasks");
export const createTask = (task: {
  name: string;
  summary: string;
  instructions: string;
  schema_def: any;
}) =>
  req("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(task),
  });
export const updateTask = (
  originalName: string,
  task: { name: string; summary: string; instructions: string; schema_def: any },
) =>
  req(`/api/tasks/${encodeURIComponent(originalName)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(task),
  });
export const deleteTask = (name: string) =>
  req(`/api/tasks/${encodeURIComponent(name)}`, { method: "DELETE" });
export const draftTask = (transcript: string, finalAnswer: string) =>
  req<{ instructions: string; summary: string; schema_def: any }>("/api/tasks/draft", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ transcript, final_answer: finalAnswer }),
  });