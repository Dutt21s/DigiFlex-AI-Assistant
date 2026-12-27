import type {
  Attachment,
  ChatEvent,
  DocumentItem,
  KgBuildEvent,
  KgInfo,
  Message,
  PendingApproval,
  PendingQuestion,
  QuestionAnswer,
  Skill,
  ThreadSummary,
  ToolDecision,
  ToolDecisionRecord,
  ToolInfo,
  ToolPolicy,
} from "./types";

async function errorFrom(res: Response): Promise<Error> {
  const text = await res.text().catch(() => "");
  // FastAPI errors are {"detail": "..."}; show just the message.
  let message = text;
  try {
    const detail = JSON.parse(text)?.detail;
    if (typeof detail === "string") message = detail;
  } catch {
    /* not JSON */
  }
  return new Error(message.slice(0, 300) || `Request failed (${res.status})`);
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) throw await errorFrom(res);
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
  if (!res.ok) throw await errorFrom(res);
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

export const streamChat = (threadId: string, message: string, attachments: Attachment[] = []) =>
  streamSSE<ChatEvent>("/api/chat/stream", { thread_id: threadId, message, attachments });

// One decision per pending tool call, keyed by tool_call_id.
export const streamApprove = (threadId: string, decisions: Record<string, ToolDecision>) =>
  streamSSE<ChatEvent>("/api/chat/approve", { thread_id: threadId, decisions });

// Answer the question card a chat is paused on (DFX-78), or skip it.
export const streamAnswer = (threadId: string, body: { answers?: QuestionAnswer[]; skipped?: boolean }) =>
  streamSSE<ChatEvent>("/api/chat/answer", { thread_id: threadId, ...body });

export const streamKgBuild = (filename: string) =>
  streamSSE<KgBuildEvent>(`/api/kg/${encodeURIComponent(filename)}/build`, {});

// ---- Threads ----
export const getThreads = () => req<ThreadSummary[]>("/api/threads");
export const searchThreads = (query: string, offset = 0, signal?: AbortSignal) =>
  req<{ results: (ThreadSummary & { snippet: string; match_type: string })[]; hasMore: boolean }>(
    `/api/threads/search?q=${encodeURIComponent(query)}&offset=${offset}`,
    signal ? { signal } : undefined,
  );
export const deleteThread = (id: string) => req(`/api/threads/${id}`, { method: "DELETE" });
export const getThreadApproval = (id: string) =>
  req<PendingApproval | PendingQuestion | null>(`/api/threads/${id}/approval`);
export const getThreadMessages = (id: string) => req<Message[]>(`/api/threads/${id}/messages`);
export const getThreadActivity = (id: string) => req<import("./types").ThreadActivity>(`/api/threads/${id}/activity`);
export const finalizeTitle = (id: string) =>
  req<{ title: string | null }>(`/api/threads/${id}/finalize-title`, { method: "POST" });

// ---- Documents / Space ----
export const getDocuments = () => req<DocumentItem[]>("/api/documents");
export const uploadDocument = (file: File) => {
  const form = new FormData();
  form.append("file", file);
  return req<UploadResult>("/api/documents", {
    method: "POST",
    body: form,
  });
};
export const getLimits = () => req<{ max_upload_bytes: number; too_large_message: string }>("/api/limits");

export interface UploadResult {
  filename: string;
  file_id: string;
  rag_chunks: number;
  // "indexing" until the server has read the file (DFX-117); `readable` is set after.
  status?: "indexing" | "ready" | "no_text";
  readable?: boolean;
  duplicate?: boolean; // same content was already in Space; this is that entry (DFX-102)
}

/** Upload one file to Space, reporting progress (0–1) as bytes are sent.
 *  fetch() can't report upload progress, so this uses XMLHttpRequest.
 *  Rejects with the server's message; call abort() to cancel. */
export function uploadDocumentWithProgress(file: File, onProgress: (fraction: number) => void) {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<UploadResult>((resolve, reject) => {
    xhr.open("POST", "/api/documents");
    xhr.responseType = "text";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total > 0) onProgress(Math.min(1, e.loaded / e.total));
    };
    xhr.onload = () => {
      let body: any = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* not JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) resolve(body as UploadResult);
      else {
        const detail = typeof body?.detail === "string" ? body.detail : xhr.responseText;
        reject(new Error((detail || `Upload failed (${xhr.status})`).slice(0, 300)));
      }
    };
    xhr.onerror = () => reject(new Error("The upload failed. Check your connection and try again."));
    xhr.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
  return { promise, abort: () => xhr.abort() };
}

/** A Space file's reading status (DFX-117): "failed" means it could not be
 *  read and is no longer in Space. */
export interface FileStatus {
  file_id: string;
  filename?: string;
  status: "indexing" | "ready" | "no_text" | "failed";
  readable?: boolean;
  error?: string;
}
export const getFileStatus = (fileId: string) =>
  req<FileStatus>(`/api/files/${encodeURIComponent(fileId)}/status`);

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

// ---- Agent Skills ----
export const getSkills = (params?: { category?: string; status?: string; source?: string }) => {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.status) qs.set("status", params.status);
  if (params?.source) qs.set("source", params.source);
  const q = qs.toString();
  return req<Skill[]>(`/api/skills${q ? `?${q}` : ""}`);
};
export const getSkill = (id: string) => req<Skill>(`/api/skills/${encodeURIComponent(id)}`);
export const createSkill = (body: {
  name: string;
  description: string;
  category: string;
  instructions: string;
  tools?: string[];
  knowledge_sources?: string[];
  example_prompts?: string[];
  input_requirements?: string;
  output_format?: string;
}) =>
  req<Skill>("/api/skills", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
export const updateSkillContent = (id: string, content: string) =>
  req<Skill>(`/api/skills/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
  });
export const publishSkill = (id: string) =>
  req<Skill>(`/api/skills/${encodeURIComponent(id)}/publish`, { method: "POST" });
export const disableSkill = (id: string) =>
  req<Skill>(`/api/skills/${encodeURIComponent(id)}/disable`, { method: "POST" });
export const enableSkill = (id: string) =>
  req<Skill>(`/api/skills/${encodeURIComponent(id)}/enable`, { method: "POST" });
export const rollbackSkill = (id: string, version: number) =>
  req<Skill>(`/api/skills/${encodeURIComponent(id)}/rollback/${version}`, { method: "POST" });
export const deleteSkill = (id: string) =>
  req(`/api/skills/${encodeURIComponent(id)}`, { method: "DELETE" });
export const testSkill = (id: string, message: string) =>
  streamSSE<ChatEvent>(`/api/skills/${encodeURIComponent(id)}/test`, { message });
export const getSkillExecutions = (id: string, limit = 20) =>
  req<any[]>(`/api/skills/${encodeURIComponent(id)}/executions?limit=${limit}`);

// ---- Tools & permissions ----
export const getTools = () => req<ToolInfo[]>("/api/tools");
export const setToolPolicy = (name: string, policy: ToolPolicy) =>
  req<ToolInfo>(`/api/tools/${encodeURIComponent(name)}/policy`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ policy }),
  });
export const resetToolPolicy = (name: string) =>
  req<ToolInfo>(`/api/tools/${encodeURIComponent(name)}/policy`, { method: "DELETE" });
export const getToolDecisions = (limit = 20) =>
  req<ToolDecisionRecord[]>(`/api/tools/decisions?limit=${limit}`);
