"""
Python AI Chatbot
A modern ChatGPT-style chatbot powered by TF-IDF similarity matching on faq_dataset.csv
with local Ollama fallback, persistent chat sessions, professional sidebar, two-sided chat layout,
and a clean input bar with speech-to-text microphone and send button.
"""
import os
import json
import time
import uuid
import base64
import markdown
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# 1. Page Configuration & Custom CSS (Clean ChatGPT Dark Theme)
# ==============================================================================
st.set_page_config(
    page_title="Python AI Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    /* Global page layout */
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 6.5rem;
        max-width: 880px;
    }

    /* Sidebar Dark Theme */
    section[data-testid="stSidebar"] {
        background-color: #17171a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }

    /* New Chat Button */
    .new-chat-wrapper div.stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        border-radius: 10px !important;
        padding: 9px 16px !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3) !important;
        transition: all 0.15s ease !important;
        margin-bottom: 6px !important;
        justify-content: center !important;
    }
    .new-chat-wrapper div.stButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #1e40af) !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.45) !important;
        transform: translateY(-1px) !important;
    }

    /* Sidebar Section Headings */
    .sidebar-heading {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin: 14px 0 8px 0;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    /* Sidebar Recent Chat Columns & Spacing */
    div[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        gap: 4px !important;
        align-items: center !important;
        margin-bottom: 3px !important;
    }

    /* Target recent chats row specifically so delete column stays compact */
    div[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.recent-del-btn) > div[data-testid="column"]:first-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
    }

    div[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.recent-del-btn) > div[data-testid="column"]:last-child {
        flex: 0 0 32px !important;
        min-width: 28px !important;
        max-width: 36px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    /* Recent Chat Buttons */
    .recent-chat-active div.stButton > button {
        border-radius: 6px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0 10px !important;
        height: 34px !important;
        min-height: 34px !important;
        max-height: 34px !important;
        font-size: 13px !important;
        background-color: #232530 !important;
        border: 1px solid #3b82f6 !important;
        color: #ffffff !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
        display: flex !important;
        align-items: center !important;
    }

    .recent-chat-inactive div.stButton > button {
        border-radius: 6px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0 10px !important;
        height: 34px !important;
        min-height: 34px !important;
        max-height: 34px !important;
        font-size: 13px !important;
        background-color: #1a1b20 !important;
        border: 1px solid #282a32 !important;
        color: #cbd5e1 !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
        transition: all 0.15s ease !important;
        display: flex !important;
        align-items: center !important;
    }
    .recent-chat-inactive div.stButton > button:hover {
        background-color: #262730 !important;
        color: #ffffff !important;
        border-color: #3f4250 !important;
    }

    /* Small & Adjustable Delete Button in Recent Chats */
    .recent-del-btn {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
    }

    .recent-del-btn div.stButton {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
    }

    .recent-del-btn div.stButton > button {
        height: 34px !important;
        min-height: 34px !important;
        max-height: 34px !important;
        width: 30px !important;
        min-width: 26px !important;
        max-width: 34px !important;
        border-radius: 6px !important;
        background-color: #1a1b20 !important;
        border: 1px solid #282a32 !important;
        color: #94a3b8 !important;
        padding: 0 !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-sizing: border-box !important;
        overflow: visible !important;
        transition: all 0.15s ease !important;
    }

    .recent-del-btn div.stButton > button:hover {
        background-color: #2b171a !important;
        border-color: #ef4444 !important;
        color: #ef4444 !important;
        transform: scale(1.05) !important;
    }

    /* Prevent Streamlit from clipping or hiding the trash icon */
    .recent-del-btn div.stButton > button div[data-testid="stMarkdownContainer"],
    .recent-del-btn div.stButton > button div[data-testid="stMarkdownContainer"] p,
    .recent-del-btn div.stButton > button p {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 13px !important;
        line-height: 1 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: nowrap !important;
        width: auto !important;
        min-width: 14px !important;
    }

    /* Sample Questions Card Buttons */
    .sample-container div.stButton > button {
        border-radius: 8px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 8px 12px !important;
        font-size: 13px !important;
        background-color: #1a1b20 !important;
        border: 1px solid #282a32 !important;
        color: #cbd5e1 !important;
        transition: all 0.15s ease !important;
        margin-bottom: 3px !important;
    }
    .sample-container div.stButton > button:hover {
        background-color: #242630 !important;
        border-color: #3b82f6 !important;
        color: #ffffff !important;
        transform: translateY(-1px) !important;
    }

    /* PDF Knowledge Base Card */
    .pdf-card {
        background-color: #1a1b20;
        border: 1px solid #282a32;
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 4px;
        margin-bottom: 10px;
        transition: all 0.15s ease;
    }
    .pdf-card:hover {
        border-color: #3b82f6;
    }
    .pdf-title {
        font-weight: 600;
        font-size: 13.5px;
        color: #f1f5f9;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
    }
    .pdf-meta {
        font-size: 11.5px;
        color: #94a3b8;
        margin-bottom: 10px;
    }

    /* Main Chat Header */
    .chat-header {
        text-align: center;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .chat-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.6rem;
    }
    .chat-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Two-Sided Chat Layout */
    .chat-row {
        display: flex;
        align-items: flex-start;
        margin: 14px 0;
        width: 100%;
        animation: fadeIn 0.25s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-row { justify-content: flex-end; }
    .bot-row { justify-content: flex-start; }

    /* Avatars */
    .chat-avatar {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 17px;
        flex-shrink: 0;
        user-select: none;
    }
    .user-avatar {
        margin-left: 10px;
        background: linear-gradient(135deg, #3b82f6, #1d4ed8);
        color: #ffffff;
        box-shadow: 0 2px 6px rgba(59, 130, 246, 0.3);
    }
    .bot-avatar {
        margin-right: 10px;
        background: linear-gradient(135deg, #10a37f, #059669);
        color: #ffffff;
        box-shadow: 0 2px 6px rgba(16, 163, 127, 0.3);
    }

    /* Chat Bubbles */
    .chat-bubble {
        padding: 12px 18px;
        line-height: 1.6;
        font-size: 15px;
        max-width: 78%;
        word-wrap: break-word;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
    }
    .user-bubble {
        background-color: #2b2d31;
        color: #f2f3f5;
        border: 1px solid #383a40;
        border-radius: 18px 18px 4px 18px;
    }
    .bot-bubble {
        background-color: #1e1f22;
        color: #dbdee1;
        border: 1px solid #2e3136;
        border-radius: 18px 18px 18px 4px;
    }
    .chat-bubble p { margin: 0 0 8px 0; }
    .chat-bubble p:last-child { margin-bottom: 0; }
    .chat-bubble pre {
        background-color: #111214;
        border: 1px solid #2b2d31;
        border-radius: 8px;
        padding: 12px;
        overflow-x: auto;
        color: #e3e5e8;
        margin: 10px 0;
    }
    .chat-bubble code {
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 13.5px;
    }
    .chat-bubble :not(pre) > code {
        background-color: rgba(255, 255, 255, 0.08);
        padding: 2px 6px;
        border-radius: 4px;
        color: #38bdf8;
    }

    /* Clean Bottom Input Bar */
    div[data-testid="stChatInput"] {
        background-color: #212124 !important;
        border: 1px solid #383a40 !important;
        border-radius: 28px !important;
        padding: 4px 8px 4px 16px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4) !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #4b5563 !important;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.55) !important;
    }
    div[data-testid="stChatInput"] > div {
        background-color: transparent !important;
        border: none !important;
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #f2f3f5 !important;
        font-size: 15.5px !important;
        border: none !important;
        box-shadow: none !important;
        padding: 8px 6px !important;
        flex-grow: 1 !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #94a3b8 !important;
        font-size: 15px !important;
    }

    /* Microphone Icon */
    .custom-mic-btn {
        background: transparent !important;
        border: none !important;
        color: #9ca3af !important;
        cursor: pointer !important;
        width: 36px !important;
        height: 36px !important;
        border-radius: 50% !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.15s ease !important;
        padding: 0 !important;
        margin-right: 6px !important;
        flex-shrink: 0 !important;
    }
    .custom-mic-btn:hover {
        color: #f3f4f6 !important;
        background-color: rgba(255, 255, 255, 0.08) !important;
    }
    .custom-mic-btn.listening {
        color: #ef4444 !important;
        background-color: rgba(239, 68, 68, 0.15) !important;
        animation: mic-pulse 1.2s infinite ease-in-out !important;
    }
    @keyframes mic-pulse {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.5); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }

    /* Send Button */
    button[data-testid="stChatInputSubmitButton"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border-radius: 50% !important;
        width: 34px !important;
        height: 34px !important;
        min-width: 34px !important;
        min-height: 34px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        border: none !important;
        cursor: pointer !important;
        transition: transform 0.15s ease, background-color 0.15s ease !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.3) !important;
    }
    button[data-testid="stChatInputSubmitButton"]:hover {
        background-color: #1d4ed8 !important;
        transform: scale(1.05) !important;
    }
    button[data-testid="stChatInputSubmitButton"]:disabled {
        background-color: #374151 !important;
        opacity: 0.5 !important;
        cursor: not-allowed !important;
        box-shadow: none !important;
        transform: none !important;
    }
    button[data-testid="stChatInputSubmitButton"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
        stroke: #ffffff !important;
        width: 17px !important;
        height: 17px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# 2. Chat Sessions Persistence (Saved across browser refreshes)
# ==============================================================================
SESSIONS_FILE = os.path.join(os.path.dirname(__file__), "chat_sessions.json")

def create_empty_session():
    """Factory helper to build a fresh, cleanly structured chat session."""
    s_id = str(uuid.uuid4())[:8]
    now_ts = time.time()
    return {
        "id": s_id,
        "title": "New Chat",
        "timestamp": now_ts,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "messages": [
            {
                "role": "assistant",
                "content": "Hello! I am your Python Assistant. Ask me anything about Python programming, or use the microphone to speak your question."
            }
        ]
    }

def get_session_sort_key(s_data):
    """Returns a float timestamp to reliably sort newest chats at the top."""
    if "timestamp" in s_data and s_data["timestamp"]:
        try:
            return float(s_data["timestamp"])
        except (ValueError, TypeError):
            pass
    up = s_data.get("updated_at", "")
    try:
        if len(up) >= 19:
            return time.mktime(time.strptime(up[:19], "%Y-%m-%d %H:%M:%S"))
    except Exception:
        pass
    return 0.0

def load_saved_sessions():
    """Loads chat sessions from disk or creates default."""
    if os.path.exists(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "sessions" in data and data["sessions"]:
                    return data
        except Exception:
            pass
    
    first_session = create_empty_session()
    return {
        "current_id": first_session["id"],
        "sessions": {first_session["id"]: first_session}
    }

def save_all_sessions(data):
    """Saves chat sessions to disk."""
    try:
        with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving chat sessions: {e}")

if "all_sessions" not in st.session_state:
    saved = load_saved_sessions()
    st.session_state.all_sessions = saved["sessions"]
    st.session_state.current_session_id = saved.get("current_id")
    if st.session_state.current_session_id not in st.session_state.all_sessions:
        st.session_state.current_session_id = next(iter(st.session_state.all_sessions))

curr_session = st.session_state.all_sessions[st.session_state.current_session_id]

# ==============================================================================
# 3. Data Loading, Similarity Matching & PDF Verification
# ==============================================================================
def clean_text(text):
    """Cleans up text encoding artifacts."""
    if not isinstance(text, str):
        return ""
    return (
        text.replace("\x83?\x9c", "->")
        .replace("\x83?\x9d", '"')
        .replace("\x83??", "'")
        .strip()
    )

@st.cache_data
def load_dataset():
    """Loads faq_dataset.csv quietly in the background."""
    paths = [
        os.path.join(os.path.dirname(__file__), "faq_dataset.csv"),
        "faq_dataset.csv"
    ]
    for p in paths:
        if os.path.exists(p):
            for enc in ["utf-8", "latin-1", "cp1252"]:
                try:
                    df_loaded = pd.read_csv(p, encoding=enc)
                    if "Question" in df_loaded.columns and "Answer" in df_loaded.columns:
                        df_loaded["Question"] = df_loaded["Question"].apply(clean_text)
                        df_loaded["Answer"] = df_loaded["Answer"].apply(clean_text)
                        return df_loaded, p
                except Exception:
                    continue
    return None, None

df, dataset_path = load_dataset()
if df is None:
    st.error("⚠️ Dataset `faq_dataset.csv` not found in project directory.")
    st.stop()

# Ensure PDF file exists
PDF_PATH = os.path.join(os.path.dirname(__file__), "faq_dataset.pdf")
if not os.path.exists(PDF_PATH):
    try:
        from generate_pdf import generate_faq_pdf
        generate_faq_pdf()
    except Exception:
        pass

@st.cache_resource
def get_search_index(questions):
    """Builds word and character n-gram TF-IDF matrices for hybrid similarity."""
    word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    word_matrix = word_vec.fit_transform(questions)

    char_vec = TfidfVectorizer(ngram_range=(2, 4), analyzer="char_wb")
    char_matrix = char_vec.fit_transform(questions)

    return word_vec, word_matrix, char_vec, char_matrix

word_vec, word_matrix, char_vec, char_matrix = get_search_index(df["Question"])

def find_best_faq_answer(user_query, threshold=0.45):
    """Finds the closest matching question from the FAQ dataset."""
    q_clean = clean_text(user_query).lower()

    # Exact match check first
    for idx, row_q in enumerate(df["Question"]):
        if q_clean == row_q.lower():
            return df.iloc[idx]["Question"], df.iloc[idx]["Answer"], 1.0, []

    # Hybrid TF-IDF cosine similarity scoring
    qw = word_vec.transform([user_query])
    qc = char_vec.transform([user_query])

    scores = 0.5 * cosine_similarity(qw, word_matrix)[0] + 0.5 * cosine_similarity(qc, char_matrix)[0]
    top_indices = np.argsort(scores)[::-1]

    best_idx = top_indices[0]
    best_score = float(scores[best_idx])
    related = [df.iloc[i]["Question"] for i in top_indices[1:4] if scores[i] > 0.15]

    if best_score >= threshold:
        return df.iloc[best_idx]["Question"], df.iloc[best_idx]["Answer"], best_score, related
    return None, None, best_score, related

# ==============================================================================
# 4. Ollama Local AI Connection & Model Management
# ==============================================================================
@st.cache_resource
def get_ollama_info():
    """Detects if Ollama is connected and lists available models."""
    try:
        import ollama
        res = ollama.list()
        models = [m.model for m in res.models] if hasattr(res, "models") else []
        return True, (models if models else ["qwen3.5:4b"])
    except Exception:
        return False, []

ollama_connected, available_models = get_ollama_info()

if "selected_ollama_model" not in st.session_state:
    st.session_state.selected_ollama_model = "qwen3.5:4b" if "qwen3.5:4b" in available_models else (available_models[0] if available_models else "qwen3.5:4b")

def generate_ollama_response(messages_context, model_name):
    """Generates response using local Ollama model with context."""
    try:
        import ollama
        res = ollama.chat(model=model_name, messages=messages_context)
        return res.message.content.strip()
    except Exception as e:
        return f"Unable to reach local Ollama ({model_name}): {e}"

# Modal Dialogs
@st.dialog("📄 Python FAQ Knowledge Base Document", width="large")
def show_pdf_dialog():
    if os.path.exists(PDF_PATH):
        with open(PDF_PATH, "rb") as f:
            b64_pdf = base64.b64encode(f.read()).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64_pdf}" width="100%" height="550" type="application/pdf" style="border-radius:8px; border:1px solid #334155;"></iframe>',
            unsafe_allow_html=True
        )
        st.caption("163 Python Programming FAQ Pairs • Official Knowledge Base")
    else:
        st.warning("PDF document is currently unavailable.")

@st.dialog("🗑️ Delete Conversation", width="small")
def confirm_delete_dialog(chat_id, chat_title):
    st.markdown(
        f"<div style='font-size:14px; margin-bottom:12px; color:#e2e8f0;'>"
        f"Are you sure you want to delete <strong>\"{chat_title}\"</strong>?<br><br>"
        f"<span style='color:#94a3b8; font-size:12px;'>This will permanently remove this conversation from storage.</span>"
        f"</div>",
        unsafe_allow_html=True
    )
    col_del, col_cancel = st.columns(2)
    with col_del:
        if st.button("Delete", type="primary", use_container_width=True, key=f"dlg_confirm_{chat_id}"):
            if chat_id in st.session_state.all_sessions:
                del st.session_state.all_sessions[chat_id]

            if st.session_state.current_session_id == chat_id:
                if st.session_state.all_sessions:
                    newest_id = sorted(
                        st.session_state.all_sessions.keys(),
                        key=lambda k: get_session_sort_key(st.session_state.all_sessions[k]),
                        reverse=True
                    )[0]
                    st.session_state.current_session_id = newest_id
                else:
                    fresh_session = create_empty_session()
                    st.session_state.all_sessions[fresh_session["id"]] = fresh_session
                    st.session_state.current_session_id = fresh_session["id"]

            save_all_sessions({
                "current_id": st.session_state.current_session_id,
                "sessions": st.session_state.all_sessions
            })
            st.session_state["pending_delete_id"] = None
            st.rerun()

    with col_cancel:
        if st.button("Cancel", use_container_width=True, key=f"dlg_cancel_{chat_id}"):
            st.session_state["pending_delete_id"] = None
            st.rerun()

# ==============================================================================
# 5. SIDEBAR: Redesigned in Exact Requested Order:
# 1. ➕ New Chat
# 2. 💬 Recent Chats (with small adjustable delete button)
# 3. 💡 Sample Questions to Try
# 4. 📄 FAQ Dataset / Knowledge Base (PDF with View & Download)
# 5. 🤖 Ollama AI Controls
# ==============================================================================
with st.sidebar:
    # --------------------------------------------------------------------------
    # SECTION 1: ➕ New Chat
    # --------------------------------------------------------------------------
    st.markdown("<div class='new-chat-wrapper'>", unsafe_allow_html=True)
    if st.button("➕ New Chat", use_container_width=True):
        new_session = create_empty_session()
        st.session_state.all_sessions[new_session["id"]] = new_session
        st.session_state.current_session_id = new_session["id"]
        save_all_sessions({
            "current_id": new_session["id"],
            "sessions": st.session_state.all_sessions
        })
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SECTION 2: 💬 Recent Chats (Moved above Sample Questions)
    # --------------------------------------------------------------------------
    st.markdown("<div class='sidebar-heading'>💬 Recent Chats</div>", unsafe_allow_html=True)

    display_sessions = []
    for s_id, s_data in st.session_state.all_sessions.items():
        msgs = s_data.get("messages", [])
        has_user_msgs = any(m.get("role") == "user" for m in msgs)
        if has_user_msgs or s_id == st.session_state.current_session_id:
            display_sessions.append((s_id, s_data))

    display_sessions.sort(key=lambda item: get_session_sort_key(item[1]), reverse=True)

    with st.container(height=190):
        for s_id, s_data in display_sessions:
            c_btn, c_del = st.columns([0.85, 0.15])
            title = s_data.get("title", "New Chat")
            display_title = title if len(title) <= 19 else title[:17] + "..."
            is_active = (s_id == st.session_state.current_session_id)

            with c_btn:
                btn_cls = "recent-chat-active" if is_active else "recent-chat-inactive"
                st.markdown(f"<div class='{btn_cls}'>", unsafe_allow_html=True)
                if st.button(f"💬 {display_title}", key=f"chat_nav_{s_id}", use_container_width=True):
                    st.session_state.current_session_id = s_id
                    save_all_sessions({
                        "current_id": s_id,
                        "sessions": st.session_state.all_sessions
                    })
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

            with c_del:
                st.markdown("<div class='recent-del-btn'>", unsafe_allow_html=True)
                if st.button("🗑️", key=f"del_icon_{s_id}", help="Delete chat", use_container_width=True):
                    st.session_state["pending_delete_id"] = s_id
                    st.session_state["pending_delete_title"] = title
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.get("pending_delete_id"):
        confirm_delete_dialog(
            st.session_state["pending_delete_id"],
            st.session_state.get("pending_delete_title", "Chat")
        )

    # --------------------------------------------------------------------------
    # SECTION 3: 💡 Sample Questions to Try (Below Recent Chats)
    # --------------------------------------------------------------------------
    st.markdown("<div class='sidebar-heading'>💡 Sample Questions to Try</div>", unsafe_allow_html=True)
    sample_list = [
        "What is Python?",
        "Who created Python?",
        "When was Python first released?",
        "Is Python free?",
        "What is a list?",
        "What is a dictionary?",
        "How do you comment in Python?",
        "What is a decorator?",
        "What is pip?",
        "How to install a package?",
        "What is a tuple?",
        "What is a lambda function?",
        "What is list comprehension?",
        "What is the difference between list and tuple?",
        "What is venv?"
    ]

    pending_query = None
    with st.container(height=230):
        st.markdown("<div class='sample-container'>", unsafe_allow_html=True)
        for idx, sq in enumerate(sample_list):
            if st.button(sq, key=f"sq_btn_{idx}", use_container_width=True):
                pending_query = sq
        st.markdown("</div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SECTION 4: 📄 FAQ Dataset / Knowledge Base
    # --------------------------------------------------------------------------
    st.markdown("<div class='sidebar-heading'>📄 FAQ Dataset / Knowledge Base</div>", unsafe_allow_html=True)

    pdf_size_kb = int(os.path.getsize(PDF_PATH) / 1024) if os.path.exists(PDF_PATH) else 87
    st.markdown(
        f"""
        <div class="pdf-card">
            <div class="pdf-title">📄 python_faq_dataset.pdf</div>
            <div class="pdf-meta">163 Q&amp;A Pairs • {pdf_size_kb} KB • Official Knowledge Base</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_view, col_down = st.columns(2)
    with col_view:
        if st.button("👁️ View PDF", use_container_width=True):
            show_pdf_dialog()

    with col_down:
        if os.path.exists(PDF_PATH):
            with open(PDF_PATH, "rb") as f:
                pdf_bytes = f.read()
            st.download_button(
                label="⬇️ Download",
                data=pdf_bytes,
                file_name="python_faq_dataset.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    # --------------------------------------------------------------------------
    # SECTION 5: 🤖 Ollama AI Engine Section (Bottom of Sidebar)
    # --------------------------------------------------------------------------
    st.markdown("<div class='sidebar-heading'>🤖 Ollama AI Engine</div>", unsafe_allow_html=True)

    if ollama_connected:
        st.markdown(
            "<div style='display:flex; align-items:center; gap:6px; font-size:12.5px; color:#10b981; margin-bottom:6px;'>"
            "<span style='font-size:15px;'>●</span> <strong>Connected</strong></div>",
            unsafe_allow_html=True
        )

        try:
            cur_idx = available_models.index(st.session_state.selected_ollama_model)
        except ValueError:
            cur_idx = 0

        chosen_model = st.selectbox(
            "Select Ollama Model",
            options=available_models,
            index=cur_idx,
            label_visibility="collapsed"
        )
        st.session_state.selected_ollama_model = chosen_model

        if st.button("🔄 Check Connection", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    else:
        st.markdown(
            "<div style='display:flex; align-items:center; gap:6px; font-size:12.5px; color:#ef4444; margin-bottom:6px;'>"
            "<span style='font-size:15px;'>●</span> <strong>Disconnected</strong> (Ollama offline)</div>",
            unsafe_allow_html=True
        )
        if st.button("🔄 Retry Connection", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

# ==============================================================================
# 6. MAIN CHAT AREA (Two-Sided Chat Layout)
# ==============================================================================
def render_message(role, content):
    """Renders messages with user on the right and assistant on the left."""
    html_body = markdown.markdown(content, extensions=["fenced_code", "tables", "nl2br"])
    if role == "user":
        html = f"""
        <div class="chat-row user-row">
            <div class="chat-bubble user-bubble">{html_body}</div>
            <div class="chat-avatar user-avatar">👤</div>
        </div>
        """
    else:
        html = f"""
        <div class="chat-row bot-row">
            <div class="chat-avatar bot-avatar">🤖</div>
            <div class="chat-bubble bot-bubble">{html_body}</div>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)

# Main App Header
st.markdown(
    """
    <div class="chat-header">
        <h1>💬 Python AI Chatbot</h1>
        <p>Ask anything about Python programming • Type or Speak</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Display Messages from Current Chat Session
for msg in curr_session["messages"]:
    render_message(msg["role"], msg["content"])

# ==============================================================================
# 7. Clean Chat Input Bar: Placeholder "Ask anything...", Working Mic & Send
# ==============================================================================
user_text = st.chat_input("Ask anything...")

# Robust Microphone Speech-to-Text Integration
components.html(
    """
    <script>
    (function() {
        const topWin = window.parent || window;
        const topDoc = topWin.document;

        // Reset any previous interval to prevent duplicate runners
        if (topWin._chatbotMicInterval) {
            try { clearInterval(topWin._chatbotMicInterval); } catch (e) {}
            topWin._chatbotMicInterval = null;
        }

        topWin._chatbotIsRecording = false;

        // Restore normal grey icon and placeholder
        topWin._chatbotResetMicUI = function() {
            try {
                const micBtn = topDoc.getElementById('chat-mic-btn');
                if (micBtn) {
                    micBtn.classList.remove('listening');
                    micBtn.title = 'Speak using microphone';
                }
                const chatInput = topDoc.querySelector('div[data-testid="stChatInput"]');
                const textarea = chatInput ? chatInput.querySelector('textarea') : null;
                if (textarea && textarea.placeholder && textarea.placeholder.includes('Listening')) {
                    textarea.placeholder = 'Ask anything...';
                }
            } catch (err) {}
        };

        // Permanent stop recording function
        topWin._chatbotStopRecording = function() {
            topWin._chatbotIsRecording = false;

            if (topWin._silenceTimer) {
                clearTimeout(topWin._silenceTimer);
                topWin._silenceTimer = null;
            }

            if (topWin._chatbotRecognition) {
                const rec = topWin._chatbotRecognition;
                topWin._chatbotRecognition = null;
                try {
                    rec.stop();
                } catch (e) {
                    try { rec.abort(); } catch (e2) {}
                }
            }

            topWin._chatbotResetMicUI();
        };

        // React-compatible input updater
        topWin._chatbotUpdateInput = function(newText) {
            try {
                const chatInput = topDoc.querySelector('div[data-testid="stChatInput"]');
                if (!chatInput) return;
                const textarea = chatInput.querySelector('textarea');
                if (!textarea) return;

                const setter = Object.getOwnPropertyDescriptor(topWin.HTMLTextAreaElement.prototype, 'value')?.set;
                if (setter) {
                    setter.call(textarea, newText);
                } else {
                    textarea.value = newText;
                }

                textarea.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
                textarea.dispatchEvent(new Event('change', { bubbles: true, composed: true }));

                const submitBtn = chatInput.querySelector('button[data-testid="stChatInputSubmitButton"]');
                if (submitBtn) {
                    submitBtn.disabled = false;
                    submitBtn.removeAttribute('disabled');
                }
            } catch (err) {
                console.error('Error updating chat input value:', err);
            }
        };

        // Toggle speech recognition
        topWin._chatbotToggleMic = function(e) {
            if (e) {
                e.preventDefault();
                e.stopPropagation();
            }

            if (topWin._chatbotIsRecording) {
                topWin._chatbotStopRecording();
                return;
            }

            const SpeechRec = topWin.SpeechRecognition || topWin.webkitSpeechRecognition;
            if (!SpeechRec) {
                alert('Voice speech recognition requires Google Chrome, Microsoft Edge, or Safari.\\n\\nPlease open this page in Chrome or Edge to speak your questions.');
                return;
            }

            topWin._chatbotStopRecording();

            try {
                const recognition = new SpeechRec();
                topWin._chatbotRecognition = recognition;
                recognition.continuous = true;
                recognition.interimResults = true;
                recognition.lang = (topWin.navigator ? topWin.navigator.language : 'en-US') || 'en-US';

                const chatInput = topDoc.querySelector('div[data-testid="stChatInput"]');
                const textarea = chatInput ? chatInput.querySelector('textarea') : null;
                const micBtn = topDoc.getElementById('chat-mic-btn');

                let initialText = textarea ? textarea.value.trim() : '';
                let finalText = '';

                recognition.onstart = function() {
                    topWin._chatbotIsRecording = true;
                    if (micBtn) {
                        micBtn.classList.add('listening');
                        micBtn.title = 'Listening... Click to stop';
                    }
                    if (textarea) {
                        textarea.placeholder = '🔴 Listening... Speak your question now';
                    }
                };

                recognition.onresult = function(ev) {
                    let interimText = '';
                    for (let i = ev.resultIndex; i < ev.results.length; ++i) {
                        if (ev.results[i].isFinal) {
                            finalText += ev.results[i][0].transcript + ' ';
                        } else {
                            interimText += ev.results[i][0].transcript;
                        }
                    }

                    const spoken = (finalText + interimText).trim();
                    const fullMessage = initialText ? (initialText + ' ' + spoken) : spoken;

                    if (fullMessage) {
                        topWin._chatbotUpdateInput(fullMessage);
                    }

                    // Auto-off: 2.0s after silence, stop recording
                    if (topWin._silenceTimer) {
                        clearTimeout(topWin._silenceTimer);
                    }
                    topWin._silenceTimer = setTimeout(function() {
                        if (topWin._chatbotIsRecording) {
                            topWin._chatbotStopRecording();
                        }
                    }, 2000);
                };

                recognition.onerror = function(ev) {
                    if (ev.error === 'not-allowed') {
                        alert('Microphone access was denied. Please allow microphone permissions in your browser address bar.');
                    }
                    topWin._chatbotStopRecording();
                };

                recognition.onend = function() {
                    topWin._chatbotStopRecording();
                };

                try {
                    recognition.start();
                } catch (startEx) {
                    setTimeout(function() {
                        try {
                            if (topWin._chatbotRecognition === recognition) {
                                recognition.start();
                            }
                        } catch (retryEx) {
                            topWin._chatbotStopRecording();
                        }
                    }, 150);
                }

            } catch (startErr) {
                console.error('Speech recognition error:', startErr);
                topWin._chatbotStopRecording();
            }
        };

        // Attach microphone icon to chat input bar
        topWin._ensureMicAttached = function() {
            try {
                const chatInput = topDoc.querySelector('div[data-testid="stChatInput"]');
                if (!chatInput) return;

                const textarea = chatInput.querySelector('textarea');
                const submitBtn = chatInput.querySelector('button[data-testid="stChatInputSubmitButton"]');
                if (!textarea || !submitBtn) return;

                // Stop recording when Enter key or Submit button is used
                if (!textarea._hasMicEnterHandler) {
                    textarea.addEventListener('keydown', function(e) {
                        if (e.key === 'Enter' && !e.shiftKey) {
                            topWin._chatbotStopRecording();
                        }
                    });
                    textarea._hasMicEnterHandler = true;
                }

                if (!submitBtn._hasMicClickHandler) {
                    submitBtn.addEventListener('click', function() {
                        topWin._chatbotStopRecording();
                    });
                    submitBtn._hasMicClickHandler = true;
                }

                // Insert mic button if not present
                let micBtn = chatInput.querySelector('#chat-mic-btn');
                if (!micBtn) {
                    micBtn = topDoc.createElement('button');
                    micBtn.id = 'chat-mic-btn';
                    micBtn.className = 'custom-mic-btn';
                    micBtn.type = 'button';
                    micBtn.title = 'Speak using microphone';
                    micBtn.setAttribute('aria-label', 'Speak question with microphone');
                    micBtn.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
                        '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>' +
                        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>' +
                        '<line x1="12" y1="19" x2="12" y2="22"></line>' +
                    '</svg>';

                    submitBtn.parentNode.insertBefore(micBtn, submitBtn);
                }

                micBtn.onclick = function(e) {
                    topWin._chatbotToggleMic(e);
                };

                if (!topWin._chatbotIsRecording) {
                    topWin._chatbotResetMicUI();
                }

            } catch (err) {}
        };

        topWin._chatbotStopRecording();
        topWin._ensureMicAttached();
        topWin._chatbotMicInterval = setInterval(topWin._ensureMicAttached, 180);
    })();
    </script>
    """,
    height=0,
    width=0
)

# ==============================================================================
# 8. Query Processing (Dataset First, then Ollama AI with Conversation Context)
# ==============================================================================
if user_text:
    pending_query = user_text

if pending_query:
    clean_query = pending_query.strip()

    # 1. Update session title if fresh chat
    if curr_session["title"] == "New Chat":
        clean_title = clean_query if clean_query else pending_query
        if len(clean_title) > 26:
            clean_title = clean_title[:24] + "..."
        curr_session["title"] = clean_title

    # 2. Add user message
    now_ts = time.time()
    curr_session["messages"].append({"role": "user", "content": pending_query})
    curr_session["timestamp"] = now_ts
    curr_session["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # 3. Check FAQ Dataset First
    with st.spinner("Thinking..."):
        matched_q, answer, score, related = find_best_faq_answer(clean_query if clean_query else pending_query)

        if answer is not None:
            reply = answer
        else:
            # Fallback to local Ollama with conversation context
            if ollama_connected:
                system_instruction = (
                    "You are an expert Python AI assistant. Answer clearly, accurately, "
                    "and concisely in 2-4 sentences with short code examples when helpful. "
                    "Understand and respond naturally to follow-up questions in context."
                )
                context_messages = [{"role": "system", "content": system_instruction}]
                for m in curr_session["messages"][-6:]:
                    if m.get("role") in ["user", "assistant"]:
                        context_messages.append({"role": m["role"], "content": m["content"]})

                selected_m = st.session_state.selected_ollama_model
                reply = generate_ollama_response(context_messages, selected_m)
            else:
                reply = "I couldn't find an answer in the FAQ dataset and Ollama is currently offline."
                if related:
                    reply += "\n\n**Did you mean one of these?**\n"
                    for rq in related:
                        reply += f"- {rq}\n"

        # 4. Add assistant response
        now_ts = time.time()
        curr_session["messages"].append({"role": "assistant", "content": reply})
        curr_session["timestamp"] = now_ts
        curr_session["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # 5. Persist updated sessions to disk
    save_all_sessions({
        "current_id": st.session_state.current_session_id,
        "sessions": st.session_state.all_sessions
    })

    st.rerun()
