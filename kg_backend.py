import html as _html
import re
import uuid
import time
import json
import pathlib
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from dotenv import load_dotenv
from core.settings import get_settings
from typing import List
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_neo4j import Neo4jGraph, LLMGraphTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from shared_backend import LOADER_MAP, KG_MODEL
import request_context

load_dotenv()

_settings = get_settings()  # read after load_dotenv() above (DFX-133)
NEO4J_URI = _settings.neo4j_uri
NEO4J_USERNAME = _settings.neo4j_username
NEO4J_PASSWORD = _settings.neo4j_password
NEO4J_DATABASE = _settings.neo4j_database
OPENAI_API_KEY = _settings.openai_api_key

if OPENAI_API_KEY:
    _kg_llm = ChatOpenAI(model="gpt-4.1-mini", max_tokens=4000, temperature=0)
else:
    _kg_llm = ChatGroq(model=KG_MODEL, max_tokens=4000, reasoning_effort="low")

CHUNK_DELAY_SECONDS = 1

_kg_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1500,
    chunk_overlap=0,
)

MAX_KG_CHUNKS = 40
MAX_RETRY_SPLIT_DEPTH = 2
MIN_RETRY_CHUNK_CHARS = 300

# Entity-resolution: an entity type needs at least this many distinct names
# before we bother spending an LLM call checking it for duplicates — a
# handful of genuinely distinct entities isn't worth the round trip.
DEDUP_TYPE_THRESHOLD = 6

_graph = None
_transformer = None

_PALETTE = [
    "#4C9AFF", "#F87171", "#34D399", "#FBBF24", "#A78BFA",
    "#F472B6", "#60A5FA", "#FCD34D", "#2DD4BF", "#FB923C",
]

_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="__VIS_NETWORK_URL__"></script>
<style>
  html, body { margin:0; padding:0; background:#0e1117; font-family: -apple-system, Arial, sans-serif; }
  #controls {
    position:absolute; top:12px; left:12px; z-index:10;
    background:#1c1f26; padding:8px 14px; border-radius:8px;
    border:1px solid #333; color:#e6e6e6; font-size:13px;
  }
  #controls select {
    background:#0e1117; color:#fff; border:1px solid #444;
    padding:4px 8px; border-radius:4px; margin-left:6px; font-size:13px;
  }
  #legend {
    position:absolute; top:12px; right:12px; z-index:10;
    background:#1c1f26; padding:10px 14px; border-radius:8px;
    border:1px solid #333; color:#e6e6e6; font-size:12px; max-width:220px;
  }
  #legend .item { margin:3px 0; }
  #legend .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
  #network { width:100%; height:650px; }
</style>
</head>
<body>
<div id="controls">
  <label>Layout:</label>
  <select id="layoutSelect">
    <option value="force1">Force-based layout 1</option>
    <option value="force2">Force-based layout 2</option>
    <option value="hierarchical">Hierarchical layout</option>
    <option value="circular">Circular layout</option>
    <option value="grid">Grid layout</option>
  </select>
</div>
<div id="legend">__LEGEND_HTML__</div>
<div id="network"></div>
<script>
  const nodesData = new vis.DataSet(__NODES_JSON__);
  const edgesData = new vis.DataSet(__EDGES_JSON__);
  const container = document.getElementById('network');
  const data = { nodes: nodesData, edges: edgesData };

  const baseNodes = {shape:'dot', borderWidth:2, font:{size:16,color:'#ffffff',strokeWidth:3,strokeColor:'#0e1117'}};
  const baseEdges = {
    arrows:{to:{enabled:true,scaleFactor:0.6}},
    color:{color:'#7c8494',highlight:'#ffffff'},
    smooth:{type:'continuous'},
    font:{size:11,color:'#c9ccd1',strokeWidth:0,align:'middle',background:'rgba(14,17,23,0.75)'}
  };
  const baseInteraction = {hover:true, navigationButtons:true, keyboard:true};

  const layouts = {
    force1: {
      nodes: baseNodes, edges: baseEdges, interaction: baseInteraction,
      physics:{solver:'forceAtlas2Based', forceAtlas2Based:{gravitationalConstant:-80,springLength:160,springConstant:0.06,avoidOverlap:0.6}, stabilization:{enabled:true,iterations:400,fit:true}},
      layout:{hierarchical:{enabled:false}}
    },
    force2: {
      nodes: baseNodes, edges: baseEdges, interaction: baseInteraction,
      physics:{solver:'barnesHut', barnesHut:{gravitationalConstant:-20000,springLength:200,springConstant:0.04,avoidOverlap:0.3}, stabilization:{enabled:true,iterations:300,fit:true}},
      layout:{hierarchical:{enabled:false}}
    },
    hierarchical: {
      nodes: baseNodes, edges: baseEdges, interaction: baseInteraction,
      physics:{enabled:false},
      layout:{hierarchical:{enabled:true,direction:'UD',sortMethod:'hubsize',nodeSpacing:150,levelSeparation:150}}
    },
    circular: {
      nodes: baseNodes, edges: baseEdges, interaction: baseInteraction,
      physics:{enabled:false}, layout:{hierarchical:{enabled:false}}
    },
    grid: {
      nodes: baseNodes, edges: baseEdges, interaction: baseInteraction,
      physics:{enabled:false}, layout:{hierarchical:{enabled:false}}
    }
  };

  function clearFixed() {
    const ids = nodesData.getIds();
    nodesData.update(ids.map(id => ({id, fixed:{x:false,y:false}})));
  }

  function applyCircularPositions() {
    const ids = nodesData.getIds();
    const n = ids.length;
    const radius = Math.max(200, n * 22);
    nodesData.update(ids.map((id, i) => {
      const angle = (2*Math.PI*i)/n;
      return {id, x: radius*Math.cos(angle), y: radius*Math.sin(angle), fixed:{x:true,y:true}};
    }));
  }

  function applyGridPositions() {
    const ids = nodesData.getIds();
    const cols = Math.ceil(Math.sqrt(ids.length));
    const spacing = 170;
    nodesData.update(ids.map((id, i) => {
      const row = Math.floor(i/cols);
      const col = i % cols;
      return {id, x: col*spacing, y: row*spacing, fixed:{x:true,y:true}};
    }));
  }

  const network = new vis.Network(container, data, layouts.force1);

  document.getElementById('layoutSelect').addEventListener('change', function(e) {
    const val = e.target.value;
    clearFixed();
    if (val === 'circular') {
      applyCircularPositions();
      network.setOptions(layouts.circular);
    } else if (val === 'grid') {
      applyGridPositions();
      network.setOptions(layouts.grid);
    } else {
      network.setOptions(layouts[val]);
      if (val === 'force1' || val === 'force2') { network.stabilize(400); }
    }
  });
</script>
</body>
</html>
"""


def is_neo4j_configured() -> bool:
    return bool(NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD)


def _get_graph() -> Neo4jGraph:
    global _graph
    if _graph is None:
        if not is_neo4j_configured():
            raise RuntimeError(
                "Neo4j isn't configured — set NEO4J_URI, NEO4J_USERNAME and "
                "NEO4J_PASSWORD in your .env file."
            )
        _graph = Neo4jGraph(
            url=NEO4J_URI,
            username=NEO4J_USERNAME,
            password=NEO4J_PASSWORD,
            database=NEO4J_DATABASE,
            refresh_schema=False,
        )
    return _graph


def _verify_graph_reachable(graph: Neo4jGraph):
    try:
        graph.query("RETURN 1")
    except Exception as e:
        raise RuntimeError(
            f"Can't reach the Neo4j database (database='{NEO4J_DATABASE}'). "
            "Check NEO4J_URI / NEO4J_DATABASE in your .env, and confirm the "
            f"instance is running and that database actually exists. Details: {e}"
        ) from e


def _get_transformer() -> LLMGraphTransformer:
    global _transformer
    if _transformer is None:
        _transformer = LLMGraphTransformer(llm=_kg_llm)
    return _transformer


def _extract_with_retry(transformer, text, metadata, depth=0):
    try:
        doc = Document(page_content=text, metadata=metadata)
        return transformer.convert_to_graph_documents([doc]), None
    except Exception as e:
        if depth >= MAX_RETRY_SPLIT_DEPTH or len(text) < MIN_RETRY_CHUNK_CHARS:
            return [], f"{type(e).__name__}: {e}"

        mid = len(text) // 2
        split_at = text.rfind(" ", 0, mid)
        if split_at == -1:
            split_at = mid
        left, right = text[:split_at], text[split_at:]

        left_docs, left_err = _extract_with_retry(transformer, left, metadata, depth + 1)
        right_docs, right_err = _extract_with_retry(transformer, right, metadata, depth + 1)
        return left_docs + right_docs, (left_err or right_err)


# ========== Entity resolution: collapse fragmented duplicate entities ==========

def _apply_id_mapping(graph_documents, mapping):
    """mapping: {(type, old_id): new_id}. Rewrites node ids in place across
    both the node list and every relationship's source/target."""
    for gd in graph_documents:
        for node in gd.nodes:
            key = (node.type, node.id)
            if key in mapping:
                node.id = mapping[key]
        for rel in gd.relationships:
            src_key = (rel.source.type, rel.source.id)
            tgt_key = (rel.target.type, rel.target.id)
            if src_key in mapping:
                rel.source.id = mapping[src_key]
            if tgt_key in mapping:
                rel.target.id = mapping[tgt_key]
    return graph_documents


def _normalize_key(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


def _deterministic_dedup(graph_documents):
    """Free, no LLM: collapses ids that differ only by whitespace or casing
    ('Amazon', ' amazon ', 'AMAZON') into one canonical spelling — the most
    common original casing for that (type, normalized-name) group."""
    groups = defaultdict(Counter)
    for gd in graph_documents:
        for node in gd.nodes:
            groups[(node.type, _normalize_key(node.id))][node.id] += 1

    mapping = {}
    for (etype, _norm_key), counter in groups.items():
        best = counter.most_common(1)[0][0]
        for original_id in counter:
            mapping[(etype, original_id)] = best

    return _apply_id_mapping(graph_documents, mapping)


class _EntityGroup(BaseModel):
    canonical_name: str = Field(description="The best, most complete name to use for this entity")
    aliases: List[str] = Field(description=(
        "Every name in the input list that refers to this SAME real-world "
        "entity, including the canonical name itself"
    ))


class _EntityResolution(BaseModel):
    groups: List[_EntityGroup] = Field(description=(
        "Only include entities that have 2 or more aliases referring to the "
        "same real-world thing. Do not include anything that is already "
        "unique — no single-alias groups."
    ))


def _semantic_dedup(graph_documents):
    """One LLM call per entity type (only when there are enough distinct
    names to be worth checking) to catch duplicates a string match can't —
    abbreviations, full names, reworded phrasings of the same thing."""
    by_type = defaultdict(set)
    for gd in graph_documents:
        for node in gd.nodes:
            by_type[node.type].add(node.id)

    mapping = {}
    for etype, names in by_type.items():
        if len(names) < DEDUP_TYPE_THRESHOLD:
            continue

        prompt = [
            SystemMessage(content=(
                f"These are entity names of type '{etype}', all extracted from "
                "one document. Some may be different ways of referring to the "
                "exact same real-world entity (abbreviations, full names, "
                "slight rewordings). Group ONLY genuine duplicates — never "
                "group entities that are merely related but actually distinct."
            )),
            HumanMessage(content="\n".join(sorted(names))),
        ]

        for method in ("json_schema", "function_calling"):
            try:
                structured_llm = _kg_llm.with_structured_output(_EntityResolution, method=method)
                result = structured_llm.invoke(prompt)
                for group in result.groups:
                    for alias in group.aliases:
                        if alias in names:
                            mapping[(etype, alias)] = group.canonical_name
                break
            except Exception:
                continue  # dedup is a nice-to-have — never let it block the build

    return _apply_id_mapping(graph_documents, mapping)


# vis-network is served by the app itself, pinned (DFX-12): no CDN, no
# unpinned "@9". Graphs saved before carry the old CDN tag; it is rewritten
# when they are read (see get_kg_for_file).
VIS_NETWORK_URL = "/api/vendor/vis-network-9.1.2.min.js"
_OLD_VIS_TAG = '<script src="https://unpkg.com/vis-network@9/standalone/umd/vis-network.min.js"></script>'


def _script_json(obj) -> str:
    """JSON that is safe inside a <script> block: entity names come from the
    model's reading of uploaded documents, so "</script>" or "<!--" in a
    name must not end the script (DFX-12)."""
    return (json.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _graph_documents_to_html(graph_documents):
    degree = {}
    for gd in graph_documents:
        for rel in gd.relationships:
            degree[rel.source.id] = degree.get(rel.source.id, 0) + 1
            degree[rel.target.id] = degree.get(rel.target.id, 0) + 1

    color_map = {}
    nodes = {}
    edges = []

    def _ensure_node(node):
        if node.id in nodes:
            return
        if node.type not in color_map:
            color_map[node.type] = _PALETTE[len(color_map) % len(_PALETTE)]
        size = 14 + min(degree.get(node.id, 0) * 4, 26)
        nodes[node.id] = {
            "id": node.id, "label": node.id, "title": node.type,
            "color": color_map[node.type], "size": size,
        }

    for gd in graph_documents:
        for node in gd.nodes:
            _ensure_node(node)
        for rel in gd.relationships:
            _ensure_node(rel.source)
            _ensure_node(rel.target)
            edges.append({"from": rel.source.id, "to": rel.target.id, "label": rel.type})

    legend_html = "".join(
        f'<div class="item"><span class="dot" style="background:{_html.escape(color)}"></span>'
        f'{_html.escape(str(etype))}</div>'
        for etype, color in color_map.items()
    )

    return (
        _HTML_TEMPLATE
        .replace("__VIS_NETWORK_URL__", VIS_NETWORK_URL)
        .replace("__NODES_JSON__", _script_json(list(nodes.values())))
        .replace("__EDGES_JSON__", _script_json(edges))
        .replace("__LEGEND_HTML__", legend_html)
    )


def build_knowledge_graph_for_file(filename: str, progress_callback=None) -> dict:
    # Look the stored path up in the Space registry instead of building it
    # from the route's file name (DFX-11).
    from documents_backend import get_document_path
    file_path = get_document_path(filename)
    if file_path is None:
        raise FileNotFoundError(f"'{filename}' was not found in Space.")
    ext = pathlib.Path(filename).suffix.lower()
    loader_fn = LOADER_MAP.get(ext)
    if loader_fn is None:
        raise ValueError(f"Unsupported file type: {ext}")

    graph = _get_graph()
    _verify_graph_reachable(graph)

    raw_docs = loader_fn(file_path)
    for d in raw_docs:
        d.metadata["source"] = filename
    chunks = _kg_splitter.split_documents(raw_docs)[:MAX_KG_CHUNKS]
    if not chunks:
        return {"chunks_processed": 0, "chunks_failed": 0, "nodes": 0, "relationships": 0,
                "has_graph": False, "html": None, "sample_errors": []}

    transformer = _get_transformer()
    all_graph_documents = []
    failed = 0
    sample_errors = []
    total_steps = len(chunks) + 1  # +1 reserved for the cleanup/dedup pass

    for i, chunk in enumerate(chunks):
        graph_documents, err = _extract_with_retry(transformer, chunk.page_content, chunk.metadata)
        if graph_documents:
            all_graph_documents.extend(graph_documents)
        if err:
            failed += 1
            if len(sample_errors) < 3:
                sample_errors.append(err)
        if progress_callback:
            progress_callback(i + 1, total_steps)
        if i < len(chunks) - 1:
            time.sleep(CHUNK_DELAY_SECONDS)

    html = None
    total_nodes = 0
    total_rels = 0

    if all_graph_documents:
        # Cleanup pass: collapse duplicate/fragmented entities BEFORE writing
        # anything to Neo4j, rather than writing scattered data and hoping to
        # clean it up after.
        all_graph_documents = _deterministic_dedup(all_graph_documents)
        all_graph_documents = _semantic_dedup(all_graph_documents)
        if progress_callback:
            progress_callback(total_steps, total_steps)

        distinct_nodes = {(n.type, n.id) for gd in all_graph_documents for n in gd.nodes}
        distinct_rels = {(r.source.id, r.type, r.target.id) for gd in all_graph_documents for r in gd.relationships}
        total_nodes = len(distinct_nodes)
        total_rels = len(distinct_rels)

        try:
            graph.add_graph_documents(all_graph_documents, baseEntityLabel=True)
            html = _graph_documents_to_html(all_graph_documents)
        except Exception as e:
            failed += 1
            sample_errors.append(f"Write to Neo4j failed: {type(e).__name__}: {e}")

    if html:
        graph.query(
            "MERGE (d:KGFile {filename: $filename, workspace_id: $workspace_id, user_id: $user_id}) "
            "SET d.html = $html, d.node_count = $node_count, d.rel_count = $rel_count, "
            "d.built_at = $built_at",
            params=_owner_params(
                filename=filename,
                html=html,
                node_count=total_nodes,
                rel_count=total_rels,
                built_at=datetime.now(timezone.utc).isoformat(),
            ),
        )

    return {
        "chunks_processed": len(chunks) - failed,
        "chunks_failed": failed,
        "nodes": total_nodes,
        "relationships": total_rels,
        "has_graph": html is not None,
        "html": html,
        "sample_errors": sample_errors,
    }


# KGFile records belong to a user in a workspace (DFX-15); records saved
# before have no owner properties and count as the default user's.
_OWNED = ("coalesce(d.workspace_id, 'default') = $workspace_id "
          "AND coalesce(d.user_id, 'default') = $user_id")


def _owner_params(**params) -> dict:
    ctx = request_context.current()
    return {"workspace_id": ctx.workspace_id, "user_id": ctx.user_id, **params}


def get_kg_for_file(filename: str):
    graph = _get_graph()
    _verify_graph_reachable(graph)
    result = graph.query(
        f"MATCH (d:KGFile {{filename: $filename}}) WHERE {_OWNED} "
        "RETURN d.html AS html, d.node_count AS node_count, d.rel_count AS rel_count, d.built_at AS built_at "
        "ORDER BY d.built_at DESC LIMIT 1",
        params=_owner_params(filename=filename),
    )
    if not result:
        return None
    row = dict(result[0])
    if row.get("html"):
        row["html"] = row["html"].replace(_OLD_VIS_TAG, f'<script src="{VIS_NETWORK_URL}"></script>')
    return row


def list_kg_filenames() -> set:
    try:
        graph = _get_graph()
        result = graph.query(f"MATCH (d:KGFile) WHERE {_OWNED} RETURN d.filename AS filename", params=_owner_params())
        return {r["filename"] for r in result}
    except Exception:
        return set()


def delete_kg_for_file(filename: str):
    graph = _get_graph()
    graph.query(f"MATCH (d:KGFile {{filename: $filename}}) WHERE {_OWNED} DETACH DELETE d",
                params=_owner_params(filename=filename))