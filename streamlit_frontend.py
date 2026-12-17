import streamlit as st
import uuid
import re
import os
from langgraph.types import Command
from documents_backend import (
    save_and_register, list_documents, remove_document, clear_all_documents,
)
from tasks_backend import (
    list_tasks, get_task, save_task, update_task, delete_task,
    distill_task_instructions, generate_task_summary, infer_schema_from_message,
)
from kg_backend import (
    is_neo4j_configured, build_knowledge_graph_for_file, get_kg_for_file,
    list_kg_filenames, delete_kg_for_file,
)
from langgraph_backend import chatbot, retrieve_all_threads, maybe_generate_title, delete_thread
from langchain_core.messages import HumanMessage, AIMessage

THINK_START = "<think>"
THINK_END = "</think>"

FIELD_TYPES = ["string", "integer", "number", "boolean"]
UPLOAD_TYPES = ["pdf", "docx", "doc", "txt", "md", "xlsx", "xls", "pptx", "png", "jpg", "jpeg"]


# ---------- Citation badge rendering ----------

_CITATION_RE = re.compile(r'\[([^\]]+)\]\((https?://[^\s)]+)\)')

_CITATION_CSS = """
<style>
.cite-badge {
    position: relative;
    display: inline-block;
    cursor: pointer;
    color: #4C9AFF;
    font-weight: 700;
    margin: 0 1px;
    font-size: 0.8em;
    vertical-align: super;
}
.cite-popover {
    display: none;
    position: absolute;
    bottom: 130%;
    left: 0;
    background: #1c1f26;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 6px;
    min-width: 220px;
    max-width: 320px;
    max-height: 170px;
    overflow-y: auto;
    z-index: 50;
    box-shadow: 0 4px 14px rgba(0,0,0,0.45);
}
.cite-badge:hover .cite-popover {
    display: block;
}
.cite-item {
    display: block;
    padding: 5px 6px;
    border-radius: 5px;
    color: #e6e6e6 !important;
    text-decoration: none !important;
    font-size: 12.5px;
    font-weight: 400;
    white-space: normal;
    line-height: 1.3;
}
.cite-item:hover {
    background: #2a2e37;
}
.cite-num {
    display: inline-block;
    background: #4C9AFF;
    color: #0e1117;
    border-radius: 50%;
    width: 15px;
    height: 15px;
    text-align: center;
    line-height: 15px;
    font-size: 9px;
    font-weight: 700;
    margin-right: 5px;
}
</style>
"""


def _transform_citations_to_badges(text: str) -> str:
    """Replaces raw [Title](URL) citation links with small numbered badges.
    Citations that appear back-to-back (the same claim citing multiple
    sources) collapse into one badge whose hover popover lists all of
    them — pure CSS, no JavaScript needed, so it works inside st.markdown."""
    matches = list(_CITATION_RE.finditer(text))
    if not matches:
        return text

    url_to_num = {}
    next_num = 1
    for m in matches:
        url = m.group(2)
        if url not in url_to_num:
            url_to_num[url] = next_num
            next_num += 1

    clusters = [[matches[0]]]
    for prev, curr in zip(matches, matches[1:]):
        gap = text[prev.end():curr.start()]
        if re.fullmatch(r'[\s,;]*', gap):
            clusters[-1].append(curr)
        else:
            clusters.append([curr])

    pieces = []
    cursor = 0
    for cluster in clusters:
        start, end = cluster[0].start(), cluster[-1].end()
        pieces.append(text[cursor:start])

        items_html = ""
        nums = []
        for m in cluster:
            title, url = m.group(1), m.group(2)
            num = url_to_num[url]
            nums.append(str(num))
            short_title = title if len(title) <= 60 else title[:57] + "…"
            items_html += (
                f'<a href="{url}" target="_blank" class="cite-item">'
                f'<span class="cite-num">{num}</span>{short_title}</a>'
            )

        badge_label = ",".join(nums)
        pieces.append(
            f'<span class="cite-badge">[{badge_label}]'
            f'<span class="cite-popover">{items_html}</span></span>'
        )
        cursor = end

    pieces.append(text[cursor:])
    return "".join(pieces)


# ---------- Thread / session helpers ----------

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id, title=None):
    existing_title = None
    for entry in st.session_state['chat_threads']:
        if entry['thread_id'] == thread_id:
            existing_title = entry['title']
            break

    st.session_state['chat_threads'] = [
        e for e in st.session_state['chat_threads'] if e['thread_id'] != thread_id
    ]
    st.session_state['chat_threads'].insert(0, {
        'thread_id': thread_id,
        'title': title or existing_title or "New conversation",
    })


def get_thread_title(thread_id):
    for entry in st.session_state['chat_threads']:
        if entry['thread_id'] == thread_id:
            return entry['title']
    return None


def finalize_active_thread_title():
    if st.session_state['message_history']:
        title = maybe_generate_title(st.session_state['thread_id'], force=True)
        if title:
            add_thread(st.session_state['thread_id'], title)


def reset_chat():
    if not st.session_state['message_history']:
        return
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []


def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])


def convert_messages_for_display(messages):
    display_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            display_messages.append({'role': 'user', 'content': msg.content or ""})
        elif isinstance(msg, AIMessage):
            content = msg.content or ""
            if not content:
                continue
            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
            display_messages.append({'role': 'assistant', 'content': content})
    return display_messages


def sync_pending_approval():
    state = chatbot.get_state(CONFIG)
    if state.next and state.tasks and state.tasks[0].interrupts:
        st.session_state['pending_approval'] = state.tasks[0].interrupts[0].value
    else:
        st.session_state['pending_approval'] = None


def do_upload(filename, file_bytes):
    if filename in {d['filename'] for d in list_documents()}:
        return
    try:
        saved_name, num_chunks = save_and_register(filename, file_bytes)
        st.session_state['upload_msg'] = ("success", f"Indexed '{saved_name}' ({num_chunks} chunks)")
    except Exception as e:
        st.session_state['upload_msg'] = ("error", f"Failed to index '{filename}': {e}")


def note_file_in_conversation(filename):
    note = f"📎 Uploaded '{filename}' to this conversation."
    st.session_state['message_history'].append({'role': 'user', 'content': note})
    chatbot.update_state(CONFIG, {"messages": [HumanMessage(content=note)]})


def render_source_citations(text):
    docs = list_documents()
    matched = [d for d in docs if d['filename'] in text]
    if not matched:
        return
    with st.expander(f"📎 Referenced document{'s' if len(matched) > 1 else ''}"):
        for d in matched:
            if os.path.exists(d['file_path']):
                with open(d['file_path'], 'rb') as f:
                    st.download_button(
                        f"⬇️ {d['filename']}", data=f.read(), file_name=d['filename'],
                        key=f"srcdl_{d['filename']}_{uuid.uuid4().hex[:6]}",
                    )


def render_message_with_citations(role, content):
    with st.chat_message(role):
        if role == 'assistant':
            st.markdown(_transform_citations_to_badges(content), unsafe_allow_html=True)
            render_source_citations(content)
        else:
            st.markdown(content)


# ---------- Shared schema editor (used by both Save and Edit dialogs) ----------

def _render_field_row(f, cols, key_prefix, field_kind):
    f['name'] = cols[0].text_input(
        "Field name", value=f['name'], key=f"{key_prefix}_{field_kind}name_{f['_id']}", label_visibility="collapsed"
    )
    f['type'] = cols[1].selectbox(
        "Type", FIELD_TYPES, index=FIELD_TYPES.index(f.get('type', 'string')),
        key=f"{key_prefix}_{field_kind}type_{f['_id']}", label_visibility="collapsed",
    )
    f['description'] = cols[2].text_input(
        "Description", value=f.get('description', ''),
        key=f"{key_prefix}_{field_kind}desc_{f['_id']}", label_visibility="collapsed",
    )
    return cols[3].button("🗑", key=f"{key_prefix}_{field_kind}del_{f['_id']}")


def _render_schema_editor(schema_def, key_prefix):
    schema_def['is_list'] = st.checkbox(
        "This task produces a list of repeated records (a table)",
        value=schema_def.get('is_list', False),
        key=f"{key_prefix}_is_list",
    )

    st.caption("Table / record fields" if schema_def['is_list'] else "Fields")
    fields = schema_def['fields']
    for f in list(fields):
        cols = st.columns([3, 2, 4, 1])
        if _render_field_row(f, cols, key_prefix, "f"):
            fields.remove(f)
            st.rerun(scope="fragment")

    if st.button("➕ Add field", key=f"{key_prefix}_addfield"):
        fields.append({"_id": str(uuid.uuid4())[:8], "name": "", "type": "string", "description": ""})
        st.rerun(scope="fragment")

    if schema_def.get('is_list'):
        st.divider()
        st.caption("Additional whole-response fields (not part of the table — e.g. a summary or next steps)")
        extra_fields = schema_def.setdefault('extra_fields', [])
        for f in list(extra_fields):
            cols = st.columns([3, 2, 4, 1])
            if _render_field_row(f, cols, key_prefix, "e"):
                extra_fields.remove(f)
                st.rerun(scope="fragment")

        if st.button("➕ Add extra field", key=f"{key_prefix}_addextra"):
            extra_fields.append({"_id": str(uuid.uuid4())[:8], "name": "", "type": "string", "description": ""})
            st.rerun(scope="fragment")
    else:
        schema_def.setdefault('extra_fields', [])


# ---------- Save-as-Task flow ----------

def start_save_task_flow(thread_id=None) -> bool:
    if thread_id is None or thread_id == st.session_state['thread_id']:
        messages_for_draft = st.session_state['message_history']
    else:
        raw_messages = load_conversation(thread_id)
        messages_for_draft = convert_messages_for_display(raw_messages)

    if not any(m['role'] == 'assistant' for m in messages_for_draft):
        st.error("This conversation has no assistant reply yet — nothing to save.")
        return False

    transcript_lines = []
    for m in messages_for_draft:
        role = "User" if m['role'] == 'user' else "Assistant"
        transcript_lines.append(f"{role}: {m['content']}")
    transcript = "\n\n".join(transcript_lines)
    final_answer = messages_for_draft[-1]['content']

    with st.spinner("Distilling this conversation into a reusable task..."):
        instructions = distill_task_instructions(transcript)
        summary = generate_task_summary(instructions)
        schema_def = infer_schema_from_message(final_answer)

    st.session_state['task_draft'] = {
        "name": "", "summary": summary, "instructions": instructions, "schema": schema_def,
    }
    st.session_state['show_save_task_dialog'] = True
    return True


@st.dialog("💾 Save as Task", width="large")
def save_task_dialog():
    st.session_state['show_save_task_dialog'] = False
    draft = st.session_state['task_draft']

    draft['name'] = st.text_input("Task name (e.g. plan-my-day — used as #plan-my-day)", value=draft['name'])
    draft['summary'] = st.text_input("One-line summary", value=draft['summary'])
    draft['instructions'] = st.text_area("Reusable instructions", value=draft['instructions'], height=150)

    st.markdown("**Output schema**")
    _render_schema_editor(draft['schema'], key_prefix="save")

    st.divider()
    col_save, col_cancel = st.columns(2)
    if col_save.button("✅ Save Task", use_container_width=True, type="primary"):
        if not draft['name'].strip():
            st.error("Please give the task a name.")
        else:
            save_task(draft['name'].strip(), draft['summary'], draft['instructions'], draft['schema'])
            st.session_state.pop('task_draft', None)
            st.rerun()
    if col_cancel.button("Cancel", use_container_width=True):
        st.session_state.pop('task_draft', None)
        st.rerun()


# ---------- Edit Task flow ----------

def start_edit_task_flow(task_name: str) -> bool:
    task = get_task(task_name)
    if task is None:
        st.error("That task no longer exists.")
        return False
    st.session_state['task_edit_draft'] = {
        "original_name": task['name'],
        "name": task['name'],
        "summary": task['summary'],
        "instructions": task['instructions'],
        "schema": task['schema'],
    }
    st.session_state['show_edit_task_dialog'] = True
    return True


@st.dialog("✏️ Edit Task", width="large")
def edit_task_dialog():
    st.session_state['show_edit_task_dialog'] = False
    draft = st.session_state['task_edit_draft']

    draft['name'] = st.text_input("Task name", value=draft['name'])
    draft['summary'] = st.text_input("One-line summary", value=draft['summary'])
    draft['instructions'] = st.text_area("Reusable instructions", value=draft['instructions'], height=150)

    st.markdown("**Output schema**")
    _render_schema_editor(draft['schema'], key_prefix="edit")

    st.divider()
    col_save, col_cancel = st.columns(2)
    if col_save.button("✅ Save Changes", use_container_width=True, type="primary"):
        if not draft['name'].strip():
            st.error("Please give the task a name.")
        else:
            update_task(
                draft['original_name'], draft['name'].strip(),
                draft['summary'], draft['instructions'], draft['schema'],
            )
            st.session_state.pop('task_edit_draft', None)
            st.rerun()
    if col_cancel.button("Cancel", use_container_width=True):
        st.session_state.pop('task_edit_draft', None)
        st.rerun()


@st.dialog("🗂 Task Library", width="large")
def task_library_dialog():
    st.session_state['show_task_library'] = False

    tasks = list_tasks()
    if not tasks:
        st.info("No saved tasks yet. Save one from an active conversation using '💾 Save as Task'.")
    for t in tasks:
        with st.expander(f"**{t['name']}** — {t['summary']}"):
            st.markdown(f"**Instructions:**\n\n{t['instructions']}")
            st.markdown("**Schema:**")
            st.caption("List of records" if t['schema'].get('is_list') else "Single record")
            for f in t['schema']['fields']:
                st.write(f"- `{f['name']}` ({f['type']}) — {f.get('description', '')}")
            if t['schema'].get('extra_fields'):
                st.caption("Extra whole-response fields:")
                for f in t['schema']['extra_fields']:
                    st.write(f"- `{f['name']}` ({f['type']}) — {f.get('description', '')}")
            st.caption(f"Created: {t['created_at']}")

            col_edit, col_delete = st.columns(2)
            if col_edit.button("✏️ Edit", key=f"edit_task_{t['name']}", use_container_width=True):
                if start_edit_task_flow(t['name']):
                    st.rerun()
            if col_delete.button("🗑️ Delete task", key=f"del_task_{t['name']}", use_container_width=True):
                delete_task(t['name'])
                st.rerun()
    if st.button("Close"):
        st.rerun()


# ---------- Knowledge Graph viewer (per file) ----------

@st.dialog("🕸️ Knowledge Graph", width="large")
def kg_viewer_dialog():
    st.session_state['show_kg_viewer'] = False
    fname = st.session_state.get('kg_view_file')
    st.markdown(f"**{fname}**")

    kg_info = st.session_state['kg_info_cache'].get(fname)
    if kg_info is None:
        try:
            kg_info = get_kg_for_file(fname)
            st.session_state['kg_info_cache'][fname] = kg_info
        except Exception as e:
            st.error(f"Couldn't load this graph: {e}")
            if st.button("Close"):
                st.rerun()
            return

    if kg_info is None:
        st.info("No graph found for this file.")
    else:
        st.caption(f"{kg_info['node_count']} entities · {kg_info['rel_count']} relationships — try the layout dropdown inside the graph")
        st.components.v1.html(kg_info['html'], height=670, scrolling=True)
        st.download_button(
            "⬇️ Download (open in a new browser tab)", data=kg_info['html'],
            file_name=f"{fname}_graph.html", mime="text/html",
        )

    if st.button("Close"):
        st.rerun()


# ---------- Welcome screen ----------

def show_welcome_screen():
    st.markdown(
        """
        <style>
        .welcome-wrap {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            height: 48vh;
        }
        .welcome-emoji { font-size: 2.6rem; margin-bottom: 0.75rem; }
        .welcome-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem; }
        .welcome-subtitle { font-size: 1.05rem; color: #9ca3af; max-width: 460px; line-height: 1.5; }
        </style>
        <div class="welcome-wrap">
            <div class="welcome-emoji">💬</div>
            <div class="welcome-title">Where should we start?</div>
            <div class="welcome-subtitle">
                Ask a question, brainstorm an idea, or drop in something you're working on.
                Type your first message below to begin.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Streaming helpers ----------

def _split_on_tag(buffer: str, tag: str):
    idx = buffer.find(tag)
    if idx != -1:
        return buffer[:idx], buffer[idx + len(tag):], True
    max_hold = min(len(tag) - 1, len(buffer))
    for i in range(max_hold, 0, -1):
        if buffer.endswith(tag[:i]):
            return buffer[:-i], buffer[-i:], False
    return buffer, "", False


def make_answer_stream(stream_iter, status_placeholder, result_box):
    def answer_stream():
        in_think = False
        buffer = ""
        status_cleared = False

        for chunk, metadata in stream_iter:
            node = metadata.get('langgraph_node')

            if node == 'tools':
                status_placeholder.markdown("🔎 *Checking a source...*")
                continue

            if node not in ('chat_node', 'task_passthrough'):
                continue

            token = chunk.content or ""
            if not token:
                continue
            buffer += token

            while True:
                if in_think:
                    _, buffer, found = _split_on_tag(buffer, THINK_END)
                    if not found:
                        break
                    in_think = False
                    continue
                else:
                    pre, buffer, found = _split_on_tag(buffer, THINK_START)
                    if pre:
                        if not status_cleared:
                            status_placeholder.empty()
                            status_cleared = True
                        result_box["got_text"] = True
                        yield pre
                    if found:
                        in_think = True
                        status_placeholder.markdown("🤔 *Thinking...*")
                        continue
                    break

        status_placeholder.empty()

    return answer_stream


def handle_stream(stream_iter):
    status_placeholder = st.empty()
    status_placeholder.markdown("🤔 *Thinking...*")
    result_box = {"got_text": False}

    # A manually-controlled placeholder instead of st.write_stream — this is
    # what lets us swap the raw streamed text for the polished citation-badge
    # version the instant streaming finishes, without duplicating content.
    answer_placeholder = st.empty()
    accumulated = ""

    try:
        for token in make_answer_stream(stream_iter, status_placeholder, result_box)():
            accumulated += token
            answer_placeholder.markdown(accumulated)

        full_response = accumulated

        state = chatbot.get_state(CONFIG)
        if state.next and state.tasks and state.tasks[0].interrupts:
            st.session_state['pending_approval'] = state.tasks[0].interrupts[0].value
            st.rerun()

        st.session_state['pending_approval'] = None

        if not result_box["got_text"] or not full_response.strip():
            full_response = "⚠️ The model didn't produce an answer. Try again."
            answer_placeholder.markdown(full_response)
        else:
            answer_placeholder.markdown(_transform_citations_to_badges(full_response), unsafe_allow_html=True)

        render_source_citations(full_response)

        title = maybe_generate_title(st.session_state['thread_id'])
        if not title:
            title = st.session_state['message_history'][0]['content'][:40]
        add_thread(st.session_state['thread_id'], title)

        st.session_state['message_history'].append({'role': 'assistant', 'content': full_response})

    except Exception as e:
        answer_placeholder.empty()
        status_placeholder.empty()
        error_text = f"⚠️ Something went wrong: {e}"
        st.error(error_text)
        st.session_state['pending_approval'] = None
        st.session_state['message_history'].append({'role': 'assistant', 'content': error_text})


def render_approval_card():
    payload = st.session_state['pending_approval']
    tool_name = payload.get('tool_name')
    tool_args = payload.get('tool_args', {}) or {}

    with st.chat_message('assistant'):
        st.markdown(f"🛑 **Wants to use a tool: `{tool_name}`**")

        edited_args = {}
        for key, value in tool_args.items():
            edited_args[key] = st.text_input(
                f"{key}", value=str(value), key=f"edit_{key}_{st.session_state['thread_id']}"
            )

        col1, col2, col3 = st.columns(3)
        approve_clicked = col1.button("✅ Approve", use_container_width=True, key=f"approve_{st.session_state['thread_id']}")
        edit_clicked = col2.button("✏️ Approve edited", use_container_width=True, key=f"editbtn_{st.session_state['thread_id']}")
        skip_clicked = col3.button("❌ Skip", use_container_width=True, key=f"skip_{st.session_state['thread_id']}")

    decision = None
    if approve_clicked:
        decision = {"action": "approve"}
    elif edit_clicked:
        decision = {"action": "edit", "args": edited_args}
    elif skip_clicked:
        decision = {"action": "skip"}

    if decision:
        with st.chat_message('assistant'):
            stream_iter = chatbot.stream(Command(resume=decision), config=CONFIG, stream_mode="messages")
            handle_stream(stream_iter)
        st.rerun()


# ---------- Session state init ----------

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'pending_approval' not in st.session_state:
    st.session_state['pending_approval'] = None

if 'show_kg_viewer' not in st.session_state:
    st.session_state['show_kg_viewer'] = False

if 'kg_info_cache' not in st.session_state:
    st.session_state['kg_info_cache'] = {}

if 'kg_status' not in st.session_state:
    st.session_state['kg_status'] = (
        {f: 'built' for f in list_kg_filenames()} if is_neo4j_configured() else {}
    )

if 'kg_build_msg' not in st.session_state:
    st.session_state['kg_build_msg'] = {}

if 'upload_msg' not in st.session_state:
    st.session_state['upload_msg'] = None

CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

st.markdown(_CITATION_CSS, unsafe_allow_html=True)

sync_pending_approval()

if st.session_state.get('show_save_task_dialog'):
    save_task_dialog()

if st.session_state.get('show_edit_task_dialog'):
    edit_task_dialog()

if st.session_state.get('show_task_library'):
    task_library_dialog()

if st.session_state.get('show_kg_viewer'):
    kg_viewer_dialog()


# ---------- Sidebar: header + Task Library + Start Chat ----------

title_col, lib_col = st.sidebar.columns([4, 1])
title_col.title("LangGraph Chatbot")
if lib_col.button("⋮", key="task_library_btn"):
    st.session_state['show_task_library'] = True
    st.rerun()

if st.sidebar.button("➕ Start Chat", use_container_width=True):
    finalize_active_thread_title()
    reset_chat()
    st.rerun()

current_title = get_thread_title(st.session_state['thread_id']) or "New conversation"
st.sidebar.caption(f"📝 {current_title}")

has_assistant_reply = any(m['role'] == 'assistant' for m in st.session_state['message_history'])
if has_assistant_reply and not st.session_state['pending_approval']:
    if st.sidebar.button("💾 Save as Task", use_container_width=True):
        if start_save_task_flow():
            st.rerun()


# ---------- Sidebar: Space (documents + per-file knowledge graph) ----------

st.sidebar.divider()
st.sidebar.subheader("🗂️ Space")

space_uploads = st.sidebar.file_uploader(
    "Upload files", type=UPLOAD_TYPES, accept_multiple_files=True,
    label_visibility="collapsed", key="space_uploader",
)

if space_uploads:
    for f in space_uploads:
        do_upload(f.name, f.getbuffer())
    if st.session_state['upload_msg']:
        level, msg = st.session_state['upload_msg']
        getattr(st.sidebar, level)(msg)
        st.session_state['upload_msg'] = None

space_docs = list_documents()

if not space_docs:
    st.sidebar.caption("No files uploaded yet.")
else:
    for doc in space_docs:
        fname = doc['filename']
        is_expanded = fname in st.session_state['kg_build_msg']
        with st.sidebar.expander(f"📄 {fname}", expanded=is_expanded):
            st.caption(f"{doc['rag_chunks']} RAG chunks · uploaded {doc['uploaded_at'][:10]}")

            if fname in st.session_state['kg_build_msg']:
                level, msg = st.session_state['kg_build_msg'][fname]
                getattr(st, level)(msg)

            if not is_neo4j_configured():
                st.caption("Set NEO4J_URI/USERNAME/PASSWORD in .env to enable graphs.")
            elif st.session_state['kg_status'].get(fname) == 'built':
                if fname not in st.session_state['kg_info_cache']:
                    try:
                        st.session_state['kg_info_cache'][fname] = get_kg_for_file(fname)
                    except Exception:
                        st.session_state['kg_info_cache'][fname] = None
                kg_info = st.session_state['kg_info_cache'][fname]

                if kg_info:
                    st.caption(f"🕸️ {kg_info['node_count']} entities, {kg_info['rel_count']} relationships")
                    col_view, col_del = st.columns(2)
                    if col_view.button("👁️ View", key=f"kgview_{fname}", use_container_width=True):
                        st.session_state['kg_view_file'] = fname
                        st.session_state['show_kg_viewer'] = True
                        st.rerun()
                    if col_del.button("🗑️ Graph", key=f"kgdel_{fname}", use_container_width=True):
                        delete_kg_for_file(fname)
                        st.session_state['kg_status'].pop(fname, None)
                        st.session_state['kg_info_cache'].pop(fname, None)
                        st.session_state['kg_build_msg'].pop(fname, None)
                        st.rerun()
                else:
                    st.caption("Graph data not found — try rebuilding.")
                    st.session_state['kg_status'].pop(fname, None)
            else:
                if st.button("Build Knowledge Graph", key=f"kgbuild_{fname}", use_container_width=True):
                    progress_bar = st.progress(0.0, text="Extracting entities...")

                    def _progress(done, total, _bar=progress_bar):
                        _bar.progress(done / total, text=f"Extracting entities... ({done}/{total})")

                    try:
                        stats = build_knowledge_graph_for_file(fname, progress_callback=_progress)
                        progress_bar.empty()
                        if stats['has_graph']:
                            msg = f"Extracted {stats['nodes']} entities, {stats['relationships']} relationships"
                            if stats['chunks_failed']:
                                msg += f" ({stats['chunks_failed']} chunk(s) failed)"
                            st.session_state['kg_build_msg'][fname] = ("success", msg)
                            st.session_state['kg_status'][fname] = 'built'
                            st.session_state['kg_info_cache'][fname] = {
                                'html': stats['html'], 'node_count': stats['nodes'], 'rel_count': stats['relationships'],
                            }
                            st.session_state['kg_view_file'] = fname
                            st.session_state['show_kg_viewer'] = True
                        else:
                            detail = "; ".join(stats['sample_errors']) if stats['sample_errors'] else "no reason captured"
                            st.session_state['kg_build_msg'][fname] = (
                                "error", f"No entities extracted ({stats['chunks_failed']} chunk(s) failed). First error: {detail}"
                            )
                        st.rerun()
                    except RuntimeError as e:
                        progress_bar.empty()
                        st.session_state['kg_build_msg'][fname] = ("error", str(e))
                        st.rerun()

            if st.button("🗑️ Remove from Space", key=f"docremove_{fname}", use_container_width=True):
                remove_document(fname)
                st.session_state['kg_build_msg'].pop(fname, None)
                st.rerun()

    if st.sidebar.button("🗑️ Clear all documents", use_container_width=True):
        clear_all_documents()
        st.session_state['kg_info_cache'] = {}
        st.rerun()

st.sidebar.divider()


# ---------- Sidebar: conversation list (newest-first) ----------

st.sidebar.header("My Conversations")

for entry in st.session_state['chat_threads']:
    thread_id = entry['thread_id']
    title = entry['title']
    is_active = thread_id == st.session_state['thread_id']
    label = f"🟢 {title}" if is_active else title

    row_cols = st.sidebar.columns([5, 1])

    with row_cols[0]:
        if st.button(label, key=f"select_{thread_id}", use_container_width=True):
            finalize_active_thread_title()
            st.session_state['thread_id'] = thread_id
            messages = load_conversation(thread_id)
            st.session_state['message_history'] = convert_messages_for_display(messages)
            add_thread(thread_id)
            st.rerun()

    with row_cols[1]:
        with st.popover("⋮", use_container_width=True):
            st.markdown(f"**{title}**")
            if st.button("💾 Save as Task", key=f"savetask_{thread_id}", use_container_width=True):
                if start_save_task_flow(thread_id):
                    st.rerun()
            if st.button("🗑️ Delete", key=f"delete_{thread_id}", use_container_width=True):
                delete_thread(thread_id)
                st.session_state['chat_threads'] = [
                    e for e in st.session_state['chat_threads'] if e['thread_id'] != thread_id
                ]
                if thread_id == st.session_state['thread_id']:
                    st.session_state['thread_id'] = generate_thread_id()
                    st.session_state['message_history'] = []
                st.rerun()


# ---------- Main front: chat only ----------

if st.session_state['pending_approval']:
    for message in st.session_state['message_history']:
        render_message_with_citations(message['role'], message['content'])
    render_approval_card()
else:
    user_input = st.chat_input('Type here', key="chat_input_box")

    if not st.session_state['message_history'] and not user_input:
        show_welcome_screen()
    else:
        for message in st.session_state['message_history']:
            render_message_with_citations(message['role'], message['content'])

    all_tasks = list_tasks()
    with st.popover("📎 Upload Files"):
        tab_device, tab_space, tab_tasks = st.tabs(["💻 From Device", "🗂️ From Space", "🏷️ Tasks"])

        with tab_device:
            new_files = st.file_uploader(
                "Upload from your device", type=UPLOAD_TYPES,
                accept_multiple_files=True, label_visibility="collapsed",
                key="chat_attach_uploader",
            )
            if new_files:
                for f in new_files:
                    do_upload(f.name, f.getbuffer())
                    note_file_in_conversation(f.name)
                if st.session_state['upload_msg']:
                    level, msg = st.session_state['upload_msg']
                    getattr(st, level)(msg)
                    st.session_state['upload_msg'] = None
                st.rerun()

        with tab_space:
            space_docs_for_attach = list_documents()
            if not space_docs_for_attach:
                st.caption("No files in Space yet — try 'From Device'.")
            else:
                st.caption("Click a file to add it to this conversation's context:")
                for doc in space_docs_for_attach:
                    if st.button(f"📄 {doc['filename']}", key=f"attach_space_{doc['filename']}", use_container_width=True):
                        note_file_in_conversation(doc['filename'])
                        st.rerun()

        with tab_tasks:
            if not all_tasks:
                st.caption("No saved tasks yet.")
            else:
                for t in all_tasks:
                    if st.button(f"#{t['name']} — {t['summary']}", key=f"pick_task_{t['name']}", use_container_width=True):
                        st.session_state['chat_input_box'] = f"#{t['name']} "
                        st.rerun()

    if user_input:
        st.session_state['message_history'].append({'role': 'user', 'content': user_input})
        with st.chat_message('user'):
            st.markdown(user_input)

        with st.chat_message('assistant'):
            stream_iter = chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            )
            handle_stream(stream_iter)