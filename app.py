import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import os
from pathlib import Path

# Anchor project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# Streamlit Page Configuration
st.set_page_config(
    page_title="ScriptureRAG",
    page_icon="🕉️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Clean Claude-Inspired Dark Styling
st.markdown("""
<style>
    /* Dark Theme matching Claude */
    .stApp {
        background-color: #212121;
        color: #ECECEC;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    section[data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #2E2E2E;
    }
    
    /* Centered Title */
    .hero-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-top: 8vh;
        margin-bottom: 1.5rem;
    }

    /* Claude-style bottom composer: model selector INSIDE the chat input box, left of ↑ arrow */
    div[data-testid="stBottom"] > div {
        padding-top: 0.4rem !important;
        padding-bottom: 0.85rem !important;
    }
    div[data-testid="stBottom"] div[data-testid="stVerticalBlock"] {
        position: relative !important;
        gap: 0 !important;
    }
    /* Hide helper anchor and collapse any wrapper height above stChatInput */
    div[data-testid="stBottom"] .element-container:has(#bottom-composer-anchor),
    div[data-testid="stBottom"] div[data-testid="stElementContainer"]:has(#bottom-composer-anchor) {
        display: none !important;
    }
    div[data-testid="stBottom"] .element-container:has(div[data-testid="stPopover"]),
    div[data-testid="stBottom"] div[data-testid="stElementContainer"]:has(div[data-testid="stPopover"]),
    div[data-testid="stBottom"] div[data-testid="stLayoutWrapper"]:has(div[data-testid="stPopover"]) {
        position: static !important;
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: visible !important;
    }
    /* Pin model list button directly inside the chat input box, left of the ↑ send arrow */
    div[data-testid="stBottom"] div[data-testid="stPopover"] {
        position: absolute !important;
        right: 56px !important;
        bottom: 14px !important;
        width: auto !important;
        height: 30px !important;
        z-index: 1000 !important;
        margin: 0 !important;
    }
    div[data-testid="stBottom"] button[data-testid="stPopoverButton"] {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        color: #C7C7C7 !important;
        border-radius: 8px !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0 0.55rem !important;
        height: 30px !important;
        min-height: 30px !important;
        line-height: 1 !important;
        white-space: nowrap !important;
        transition: background-color 0.15s ease, color 0.15s ease;
    }
    div[data-testid="stBottom"] button[data-testid="stPopoverButton"]:hover {
        background-color: #3A3A3A !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stChatInput"] textarea {
        padding-right: 190px !important;
    }
    div[data-testid="stChatInput"] {
        border-radius: 14px !important;
    }
    div[data-testid="stChatInput"] > div {
        background-color: #2A2A2A !important;
        border: 1px solid #404040 !important;
        border-radius: 14px !important;
    }

    /* Model menu item buttons inside popover */
    div[data-testid="stPopoverBody"] {
        background-color: #262626 !important;
        border: 1px solid #3C3C3C !important;
        border-radius: 14px !important;
        padding: 0.6rem !important;
        min-width: 310px !important;
    }
    div[data-testid="stPopoverBody"] button {
        text-align: left !important;
        justify-content: space-between !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 9px !important;
        color: #ECECEC !important;
        padding: 0.5rem 0.65rem !important;
        margin-bottom: 2px !important;
    }
    div[data-testid="stPopoverBody"] button:hover {
        background-color: #333333 !important;
    }
    div[data-testid="stPopoverBody"] button[kind="primary"] {
        background-color: #2E3440 !important;
        border: 1px solid #3B82F6 !important;
        color: #FFFFFF !important;
    }
    .model-desc {
        font-size: 0.76rem;
        color: #A0A0A0;
        margin-top: -8px;
        margin-bottom: 8px;
        padding-left: 0.65rem;
    }
    .model-badge-footer {
        font-size: 0.78rem;
        color: #8E8E8E;
        margin-top: -6px;
    }
    
    /* Chat message spacing */
    .stChatMessage {
        background-color: transparent !important;
        padding: 0.8rem 0rem;
    }
    div[data-testid="stChatMessageContent"] {
        color: #ECECEC !important;
        font-size: 1.03rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# Cache Pipeline Initialization
@st.cache_resource(show_spinner=False)
def load_rag_pipeline():
    from src.guardrails import MahapuranaGuardrail
    from src.query_processor import ScriptureQueryProcessor
    from src.vector_db import ScriptureVectorDB
    from src.reranker import ScriptureReranker
    from src.llm_engine import ScriptureLLMEngine
    from src.validation import ScriptureOutputGuardrail

    local_chroma = "data/chroma_db"
    local_sqlite = os.path.join(local_chroma, "chroma.sqlite3")
    tmp_chroma = "/tmp/chroma_db"
    parts_dir = "data/chroma_db_parts"
    index_src_dir = "data/chroma_index"
    sqlite_target = os.path.join(tmp_chroma, "chroma.sqlite3")

    # Prefer the complete local ChromaDB (includes full HNSW vector index files).
    # On Streamlit Cloud, reconstruct chroma.sqlite3 from split parts AND copy the full HNSW index.
    if os.path.exists(local_sqlite) and os.path.getsize(local_sqlite) >= 1000000:
        chroma_dir = local_chroma
        print("[VectorDB] Using complete local ChromaDB at data/chroma_db")
    elif os.path.exists(parts_dir):
        import shutil
        os.makedirs(tmp_chroma, exist_ok=True)
        if not os.path.exists(sqlite_target) or os.path.getsize(sqlite_target) < 1000000:
            print("[VectorDB] Reconstructing ChromaDB from split parts...")
            part_files = sorted([f for f in os.listdir(parts_dir) if f.startswith("part_")])
            with open(sqlite_target, "wb") as outfile:
                for part in part_files:
                    part_path = os.path.join(parts_dir, part)
                    with open(part_path, "rb") as infile:
                        outfile.write(infile.read())
            print(f"[VectorDB] Reconstructed database size: {os.path.getsize(sqlite_target)/(1024*1024):.2f} MB")

        # Copy full HNSW vector index folders so all 10,582 vectors are searchable
        if os.path.exists(index_src_dir):
            for entry in os.listdir(index_src_dir):
                src_sub = os.path.join(index_src_dir, entry)
                if os.path.isdir(src_sub):
                    dst_sub = os.path.join(tmp_chroma, entry)
                    length_file = os.path.join(dst_sub, "length.bin")
                    if not os.path.exists(length_file) or os.path.getsize(length_file) < 10000:
                        os.makedirs(dst_sub, exist_ok=True)
                        for fname in os.listdir(src_sub):
                            shutil.copy2(os.path.join(src_sub, fname), os.path.join(dst_sub, fname))
                        print(f"[VectorDB] Copied HNSW index folder: {entry}")
        chroma_dir = tmp_chroma
    else:
        chroma_dir = local_chroma

    vector_db = ScriptureVectorDB(persist_dir=chroma_dir)

    from src.llm_engine import get_available_providers
    available_providers = get_available_providers()

    return {
        "guardrail": MahapuranaGuardrail,
        "processor": ScriptureQueryProcessor,
        "vector_db": vector_db,
        "reranker": ScriptureReranker(),
        "llm": ScriptureLLMEngine(),
        "validator": ScriptureOutputGuardrail(),
        "providers": available_providers
    }

with st.spinner("🕉️ Initializing ScriptureRAG knowledge base..."):
    pipeline = load_rag_pipeline()

# Session State for Messages & Selected Model
if "messages" not in st.session_state:
    st.session_state.messages = []

available_providers = pipeline.get("providers", {})
if not available_providers:
    from src.llm_engine import get_available_providers
    available_providers = get_available_providers()

if "selected_provider" not in st.session_state or st.session_state.selected_provider not in available_providers:
    st.session_state.selected_provider = "gemini" if "gemini" in available_providers else next(iter(available_providers), "gemini")

active_provider_id = st.session_state.selected_provider
active_provider_cfg = available_providers.get(active_provider_id, {"label": "Gemini Flash", "subtitle": "Default"})

# Sidebar (Claude-inspired minimal left rail)
with st.sidebar:
    st.markdown("### 🕉️ ScriptureRAG")
    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(f"**Active Model**\n\n{active_provider_cfg['label']}\n\n<span style='color:#9B9B9B;font-size:0.82rem;'>{active_provider_cfg['subtitle']}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "💡 **Smart Length:**\n"
        "- Default: Crisp **5 to 7 lines** explanation.\n"
        "- Need more? Ask with *'in detail'* or *'long explanation'*!"
    )
    st.markdown("---")
    st.markdown(f"<span style='color:#8E8E8E;font-size:0.8rem;'>{len(available_providers)} working APIs active. Auto-fallback to Gemini Flash enabled.</span>", unsafe_allow_html=True)

# Welcome Title (only when no conversation yet)
if len(st.session_state.messages) == 0:
    st.markdown('<div class="hero-title">Where should we begin?</div>', unsafe_allow_html=True)

# Render Conversation History
for msg in st.session_state.messages:
    avatar = "🕉️" if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("fallback_notice"):
            st.warning(msg["fallback_notice"])
        st.markdown(msg["content"])
        if msg.get("model_footer"):
            st.markdown(f"<div class='model-badge-footer'>{msg['model_footer']}</div>", unsafe_allow_html=True)

# Claude-style Model Selector pinned INSIDE the bottom chat input box (left of send arrow)
with st._bottom:
    st.markdown('<span id="bottom-composer-anchor"></span>', unsafe_allow_html=True)
    with st.popover(f"{active_provider_cfg['label']}", use_container_width=False):
        st.markdown("<div style='font-size:0.78rem;color:#9B9B9B;padding:0 0.5rem 0.4rem;'>Select model</div>", unsafe_allow_html=True)
        for pid, pcfg in available_providers.items():
            is_selected = (pid == active_provider_id)
            btn_label = f"{pcfg['label']}   ✓" if is_selected else pcfg["label"]
            if st.button(
                btn_label,
                key=f"pick_model_{pid}",
                type="primary" if is_selected else "secondary",
                use_container_width=True
            ):
                st.session_state.selected_provider = pid
                st.rerun()
            st.markdown(f"<div class='model-desc'>{pcfg['subtitle']}</div>", unsafe_allow_html=True)

# Chat Input Box
user_query = st.chat_input("Ask ScriptureRAG about the Mahapuranas...")

if user_query:
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Process and Display Assistant Response
    with st.chat_message("assistant", avatar="🕉️"):
        with st.spinner("Consulting sacred Mahapuranas..."):
            try:
                import re
                q_clean = user_query.strip().lower()

                # Smart Length Auto-detection:
                # Default is always crisp 5 to 7 lines explanation.
                # Only if user explicitly requests detail/depth, switch to long explanation.
                long_triggers = [
                    "detail", "detailed", "in detail", "in-depth", "indepth", "elaborate", 
                    "long explanation", "long answer", "explain deeply", "deep dive", 
                    "full explanation", "comprehensive", "everything about", "long"
                ]
                wants_long = any(re.search(rf"\b{re.escape(trigger)}\b", q_clean) for trigger in long_triggers)
                is_short = not wants_long

                # Handle Greetings & Introductions naturally (e.g. "Hi I'm Surya", "my name is Nilay")
                name_match = re.search(r'\b(?:my name is|my name|i am|i\'m|im|call me)\s+([a-zA-Z]+)', user_query, re.IGNORECASE)
                if name_match and len(q_clean.split()) <= 5:
                    user_name = name_match.group(1).capitalize()
                    greeting_resp = (
                        f"Namaste **{user_name}**! 🙏\n\n"
                        f"I am **ScriptureRAG**, your AI spiritual guide grounded in the 18 Ashtadasha Mahapuranas. "
                        f"How may I assist your inquiries into dharma, philosophy, or the sacred Puranas today?"
                    )
                    st.markdown(greeting_resp)
                    st.session_state.messages.append({"role": "assistant", "content": greeting_resp})
                elif q_clean in ["hi", "hello", "hey", "namaste", "pranam", "who are you", "what can you do"]:
                    greeting_resp = (
                        "Namaste! 🙏\n\n"
                        "I am **ScriptureRAG**, an authentic AI conversational counselor for the 18 Ashtadasha Mahapuranas "
                        "(including the Vishnu, Bhagavata, Shiva, Agni, Garuda, and Padma Puranas).\n\n"
                        "Feel free to ask about spiritual duties, stories of deities, or philosophical reflections. Where shall we begin?"
                    )
                    st.markdown(greeting_resp)
                    st.session_state.messages.append({"role": "assistant", "content": greeting_resp})
                else:
                    # Stage 1: Guardrail Check
                    guard_res = pipeline["guardrail"].check_query(user_query)

                    if not guard_res.allowed:
                        blocked_msg = f"I am dedicated exclusively to providing spiritual and philosophical guidance from the 18 Ashtadasha Mahapuranas. I cannot fulfill requests outside of Vedic scriptures ({guard_res.reason})."
                        st.markdown(blocked_msg)
                        st.session_state.messages.append({"role": "assistant", "content": blocked_msg})
                    else:
                        # Stage 2: Query Expansion
                        expanded = pipeline["processor"].process_query(user_query)

                        # Stage 3: Vector Search (across all 10,582 chunks)
                        candidates = pipeline["vector_db"].search(
                            query=expanded.expanded_query,
                            top_k=6
                        )

                        # Stage 4: Cross-Encoder Re-Ranking
                        top_passages = pipeline["reranker"].rerank(
                            query=user_query,
                            retrieved_docs=candidates,
                            top_k=3
                        )

                        # Stage 5: Grounded LLM Generation (selected provider with automatic Gemini fallback)
                        llm_res = pipeline["llm"].generate_response(
                            query=user_query,
                            retrieved_passages=top_passages,
                            is_short=is_short,
                            provider=active_provider_id
                        )

                        # Show polite notice if selected API failed and fell back to Gemini
                        fallback_notice = llm_res.get("fallback_notice", "")
                        if fallback_notice:
                            st.warning(fallback_notice)

                        # Stage 6: Output Guardrail Validation
                        val_report = pipeline["validator"].validate_output(
                            query=user_query,
                            response_text=llm_res["response_text"],
                            retrieved_passages=top_passages
                        )

                        # Output Response
                        st.markdown(val_report.sanitized_response)
                        model_footer = f"Answered by {llm_res.get('provider_label', active_provider_cfg['label'])} · {llm_res.get('model_used', '')}"
                        st.markdown(f"<div class='model-badge-footer'>{model_footer}</div>", unsafe_allow_html=True)

                        # Save to History
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": val_report.sanitized_response,
                            "fallback_notice": fallback_notice,
                            "model_footer": model_footer
                        })
            except Exception as err:
                err_msg = f"An error occurred while processing your query: `{str(err)}`"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
