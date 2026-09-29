export type Role = "user" | "assistant";

export interface Message {
  role: Role;
  content: string;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
}

export interface PendingApproval {
  tool_name: string;
  tool_args: Record<string, any>;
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

// SSE event shapes coming out of /api/chat/stream and /api/chat/approve
export type ChatEvent =
  | { type: "token"; text: string }
  | { type: "status"; text: string }
  | { type: "interrupt"; tool_name: string; tool_args: Record<string, any> }
  | { type: "done"; full_text: string; title: string | null }
  | { type: "error"; message: string };

export type KgBuildEvent =
  | { type: "progress"; done: number; total: number }
  | { type: "done"; stats: Record<string, any> }
  | { type: "error"; message: string };