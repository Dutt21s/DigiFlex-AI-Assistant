export type Role = "user" | "assistant";

export interface Message {
  role: Role;
  content: string;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
}

export type ToolRisk = "read" | "write" | "destructive";
export type ToolPolicy = "auto" | "ask" | "never";

export interface PendingToolCall {
  tool_call_id: string;
  tool_name: string;
  tool_args: Record<string, any>;
  risk: ToolRisk;
}

export interface PendingApproval {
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
  file_path: string;
  uploaded_at: string;
  rag_chunks: number;
}

export interface SchemaField {
  _id: string;
  name: string;
  type: "string" | "integer" | "number" | "boolean";
  description: string;
}

export interface TaskSchema {
  is_list: boolean;
  fields: SchemaField[];
  extra_fields: SchemaField[];
}

export interface SavedTask {
  name: string;
  summary: string;
  instructions: string;
  schema: TaskSchema;
  created_at: string;
}

export interface KgInfo {
  html: string;
  node_count: number;
  rel_count: number;
  built_at: string;
}

// Everything the right-hand activity panel shows for one conversation.
export interface ThreadActivity {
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
  | { type: "interrupt"; tool_calls: PendingToolCall[]; tool_name: string; tool_args: Record<string, any> }
  | { type: "done"; full_text: string; title: string | null }
  | { type: "error"; message: string };

export type KgBuildEvent =
  | { type: "progress"; done: number; total: number }
  | { type: "done"; stats: Record<string, any> }
  | { type: "error"; message: string };