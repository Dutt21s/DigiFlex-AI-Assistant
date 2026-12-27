export type Role = "user" | "assistant";

/** A Space file attached to a message (DFX-99). */
export interface Attachment {
  file_id: string;
  filename: string;
}

/** A file in the composer, from picking it until the message is sent (DFX-101). */
export interface ComposerFile {
  key: string; // local id
  name: string; // local file name
  size: number;
  // "indexing": uploaded, and the server is still reading it (DFX-117).
  status: "uploading" | "indexing" | "ready" | "failed";
  progress: number; // 0–1 of bytes sent
  error?: string; // server message when failed
  warning?: string; // ready, but no text could be read
  note?: string; // e.g. "Already in Space" for a duplicate (DFX-102)
  file_id?: string; // set when ready
  filename?: string; // name saved in Space (may differ, e.g. "report (2).pdf")
  file?: File; // kept for retry
}

/** A tool call inside a running skill (DFX-115/DFX-121). */
export interface ReasoningStep {
  tool_call_id: string;
  index: number;
  tool: string;
  summary: string;
  status: "running" | "done" | "error" | "blocked";
}

export interface Message {
  role: Role;
  content: string;
  attachments?: Attachment[];
  steps?: ReasoningStep[]; // a skill's tool steps, this session only (not stored)
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
}

export type ToolRisk = "read" | "write" | "destructive" | "internal";
export type ToolPolicy = "auto" | "ask" | "never";

export interface PendingToolCall {
  tool_call_id: string;
  tool_name: string;
  tool_args: Record<string, any>;
  risk: ToolRisk;
}

// A question card (DFX-78): the assistant asks the user to choose.
export interface QuestionOption {
  label: string;
  description?: string;
}

export interface UserQuestion {
  header: string;
  question: string;
  options: QuestionOption[];
  multi_select: boolean;
}

export interface PendingQuestion {
  kind: "question";
  tool_call_id: string;
  questions: UserQuestion[];
}

export interface QuestionAnswer {
  selected: string[];
  other?: string | null;
}

export interface PendingApproval {
  kind?: "approval";
  tool_calls: PendingToolCall[];
}

export type ToolDecisionAction = "approve" | "edit" | "skip";

export interface ToolDecision {
  action: ToolDecisionAction;
  args?: Record<string, any>;
  always?: boolean; // "Always allow for this tool"
}

export interface ToolInfo {
  name: string;
  label: string;
  description: string;
  risk: ToolRisk;
  policy: ToolPolicy;
  default_policy: ToolPolicy;
  is_default: boolean;
  // From the tool registry (DFX-75); optional so older responses still type-check.
  category?: string;
  runs_in?: "server" | "runtime" | "sandbox";
  activation?: string; // "always" or "on_file:csv"
  available?: boolean;
  unavailable_reason?: string | null;
  active?: boolean; // only with ?thread_id=
  reason?: string;
}

export interface ToolDecisionRecord {
  id: number;
  thread_id: string;
  tool_name: string;
  tool_call_id: string;
  decision: "auto" | "approve" | "approve_always" | "edit" | "skip" | "blocked";
  policy: ToolPolicy;
  args: Record<string, any>;
  created_at: string;
}

export interface DocumentItem {
  filename: string;
  file_id: string;
  type?: string; // extension, e.g. "pdf"
  size?: number | null;
  status?: "indexing" | "ready" | "no_text";
  source_thread_id?: string | null; // chat it was first sent in (DFX-102)
  file_path: string;
  uploaded_at: string;
  rag_chunks: number;
}

export interface KgInfo {
  html: string;
  node_count: number;
  rel_count: number;
  built_at: string;
}

// Everything the right-hand activity panel shows for one conversation.
// The assistant's checklist for multi-step work (DFX-77).
export interface TodoItem {
  id: string;
  title: string;
  status: "pending" | "in_progress" | "done" | "blocked";
  note?: string;
}

export interface ThreadActivity {
  todos?: TodoItem[];
  skills: { name: string }[];
  tools: { id: string; name: string; detail: string; status: "used" | "skipped" | "waiting" }[];
  input_files: string[];
  output_files: { filename: string; url?: string }[];
}

export interface SkillVersion {
  version_number: number;
  published_at: string;
}

export interface Skill {
  id: string;
  name: string;
  description: string;
  category: string;
  status: "draft" | "published" | "disabled";
  source: "platform" | "user";
  owner: string;
  visibility: "public" | "private";
  current_version: number;
  created_at: string;
  updated_at: string;
  // detail fields (present when fetched via GET /api/skills/:id)
  content?: string;
  body?: string;
  tools?: string[];
  knowledge_sources?: string[];
  example_prompts?: string[];
  input_requirements?: string;
  output_format?: string;
  versions?: SkillVersion[];
}

// SSE event shapes coming out of /api/chat/stream and /api/chat/approve
export type ChatEvent =
  | { type: "token"; text: string }
  | { type: "status"; text: string }
  | { type: "tool_call"; tool_name: string; tool_args?: Record<string, any> }
  | { type: "skill_selected"; skill_id: string; skill_name: string; confidence: number | null; trigger: string | null }
  // A tool call inside a running skill (DFX-115), shown live by SkillSteps (DFX-121).
  | ({ type: "reasoning_step"; skill_id: string } & ReasoningStep)
  | { type: "interrupt"; kind?: "approval"; tool_calls: PendingToolCall[]; tool_name: string; tool_args: Record<string, any> }
  | { type: "interrupt"; kind: "question"; tool_call_id: string; questions: UserQuestion[] }
  | { type: "done"; full_text: string; title: string | null }
  // A new chat's model-written title, sent after "done" (DFX-140).
  | { type: "title"; title: string }
  // The checklist changed (DFX-77).
  | { type: "todo_updated"; todos: TodoItem[] }
  // Drop the answer text streamed so far: the assistant went back to finish its checklist (DFX-77).
  | { type: "retract" }
  | { type: "error"; message: string };

export type KgBuildEvent =
  | { type: "progress"; done: number; total: number }
  | { type: "done"; stats: Record<string, any> }
  | { type: "error"; message: string };