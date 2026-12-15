import base64
import html
from datetime import datetime
import streamlit as st
from rag_utils import (
    clean_api_key,
    load_api_key,
    extract_pdf_text,
    create_vector_store,
    ask_document_question,
    translate_text,
)

LANGUAGES = [
    "English",
    "Hindi",
    "Telugu",
    "Tamil",
    "Kannada",
    "Malayalam",
    "Marathi",
    "Spanish",
    "French",
    "German",
    "Arabic",
    "Japanese",
    "Chinese",
    "Other (Custom)",
]

EXAMPLE_QUESTIONS = [
    "What is the main topic of this document?",
    "Explain the key concepts in simple words.",
    "What are the main benefits or conclusions?",
]

st.set_page_config(
    page_title="DocMind AI - Document Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _svg_data_uri(svg: str) -> str:
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


SIDEBAR_BOT_URI = _svg_data_uri(
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6b5ce7"/>
      <stop offset="100%" stop-color="#4b3fd6"/>
    </linearGradient>
    <linearGradient id="head" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#d8def8"/>
    </linearGradient>
  </defs>
  <circle cx="60" cy="60" r="56" fill="#24274d" stroke="#4c5296" stroke-width="2"/>
  <line x1="60" y1="18" x2="60" y2="30" stroke="#7c8cff" stroke-width="4" stroke-linecap="round"/>
  <circle cx="60" cy="14" r="6" fill="#6df0ff"/>
  <rect x="26" y="30" width="68" height="54" rx="22" fill="url(#head)"/>
  <rect x="18" y="47" width="9" height="20" rx="4.5" fill="#6b5ce7"/>
  <rect x="93" y="47" width="9" height="20" rx="4.5" fill="#6b5ce7"/>
  <rect x="35" y="40" width="50" height="32" rx="13" fill="#171b36"/>
  <circle cx="49" cy="54" r="5" fill="#5cebff"/>
  <circle cx="71" cy="54" r="5" fill="#5cebff"/>
  <path d="M51 64 Q60 70 69 64" fill="none" stroke="#5cebff" stroke-width="3" stroke-linecap="round"/>
  <path d="M40 88 Q60 82 80 88 L76 102 Q60 106 44 102 Z" fill="url(#bg)"/>
  <path d="M97 22 L100 28 L106 31 L100 34 L97 40 L94 34 L88 31 L94 28 Z" fill="#ffd166"/>
</svg>"""
)

HERO_BOT_URI = _svg_data_uri(
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 170">
  <defs>
    <linearGradient id="hbody" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#cfd8f7"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6f63f6"/>
      <stop offset="100%" stop-color="#4e43d8"/>
    </linearGradient>
  </defs>
  <ellipse cx="122" cy="154" rx="56" ry="9" fill="#a7aee8" opacity="0.45"/>
  <line x1="126" y1="16" x2="126" y2="30" stroke="#6f63f6" stroke-width="5" stroke-linecap="round"/>
  <circle cx="126" cy="12" r="7" fill="#57e6ff"/>
  <rect x="82" y="28" width="88" height="68" rx="28" fill="url(#hbody)"/>
  <rect x="72" y="49" width="12" height="24" rx="6" fill="url(#accent)"/>
  <rect x="168" y="49" width="12" height="24" rx="6" fill="url(#accent)"/>
  <rect x="94" y="41" width="64" height="40" rx="16" fill="#171b38"/>
  <path d="M107 58 Q113 51 119 58" fill="none" stroke="#5cebff" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M133 58 Q139 51 145 58" fill="none" stroke="#5cebff" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M115 69 Q126 76 137 69" fill="none" stroke="#5cebff" stroke-width="3.5" stroke-linecap="round"/>
  <rect x="96" y="100" width="60" height="46" rx="22" fill="url(#hbody)"/>
  <circle cx="126" cy="121" r="10" fill="url(#accent)"/>
  <path d="M158 106 Q178 112 174 128" fill="none" stroke="url(#hbody)" stroke-width="12" stroke-linecap="round"/>
  <path d="M94 108 Q74 114 78 128" fill="none" stroke="url(#hbody)" stroke-width="12" stroke-linecap="round"/>
  <g transform="translate(36,88) rotate(-10)">
    <rect x="0" y="0" width="46" height="58" rx="7" fill="#ffffff" stroke="#d9dff5" stroke-width="2"/>
    <path d="M32 0 L46 14 L32 14 Z" fill="#e2e7fb"/>
    <rect x="6" y="21" width="34" height="16" rx="4" fill="#e53935"/>
    <text x="23" y="33" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#ffffff" text-anchor="middle">PDF</text>
    <line x1="8" y1="45" x2="36" y2="45" stroke="#cfd6f0" stroke-width="3" stroke-linecap="round"/>
    <line x1="8" y1="51" x2="28" y2="51" stroke="#cfd6f0" stroke-width="3" stroke-linecap="round"/>
  </g>
  <path d="M46 48 L60 56" stroke="#7c6df0" stroke-width="3.5" stroke-linecap="round"/>
  <path d="M40 66 L56 68" stroke="#7c6df0" stroke-width="3.5" stroke-linecap="round"/>
  <path d="M48 82 L60 77" stroke="#7c6df0" stroke-width="3.5" stroke-linecap="round"/>
</svg>"""
)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _now_str() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def _init_state():
    defaults = {
        "vector_store": None,
        "processed_file": None,
        "doc_info": None,
        "doc_text": "",
        "translated_text": "",
        "translated_lang": "",
        "messages": [],
        "uploader_key": 0,
        "nav_page": "Home",
        "workspace_mode": "Chat",
        "answer_lang": "English",
        "custom_answer_lang": "",
        "custom_api_key": "",
        "dark_mode": False,
        "pending_question": "",
        "session_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_chat():
    st.session_state.messages = []


def reset_document():
    st.session_state.vector_store = None
    st.session_state.processed_file = None
    st.session_state.doc_info = None
    st.session_state.doc_text = ""
    st.session_state.translated_text = ""
    st.session_state.translated_lang = ""
    st.session_state.messages = []
    st.session_state.pending_question = ""
    st.session_state.uploader_key += 1


def _save_to_history():
    """Update the current document entry inside session_history."""
    doc = st.session_state.doc_info
    if not doc:
        return
    entry = {
        "name": doc["name"],
        "size": doc["size"],
        "pages": doc["pages"],
        "chunks": doc["chunks"],
        "time": doc["time"],
        "messages": list(st.session_state.messages),
    }
    for idx, item in enumerate(st.session_state.session_history):
        if item["name"] == doc["name"] and item["time"] == doc["time"]:
            st.session_state.session_history[idx] = entry
            return
    st.session_state.session_history.insert(0, entry)


def inject_styles(dark_mode: bool):
    if dark_mode:
        app_bg = "#0f1225"
        card_bg = "#171a33"
        card_border = "#292e54"
        text_primary = "#f1f3ff"
        text_muted = "#a4aacf"
        hero_bg = "linear-gradient(120deg, #1f2247 0%, #2a2c61 55%, #37347c 100%)"
        hero_accent = "#a78bfa"
        bubble_user = "#2b2f5a"
        bubble_bot = "#1f2342"
        example_bg = "#1d2140"
        drop_bg = "#151830"
        input_bg = "#1c203d"
    else:
        app_bg = "#f4f5fb"
        card_bg = "#ffffff"
        card_border = "#e4e7f4"
        text_primary = "#1c1f37"
        text_muted = "#666d8f"
        hero_bg = "linear-gradient(115deg, #f3f4fc 0%, #e1e4fb 55%, #c5caf8 100%)"
        hero_accent = "#6b2bd9"
        bubble_user = "#eceefb"
        bubble_bot = "#f2f4fa"
        example_bg = "#eff0fc"
        drop_bg = "#fafbff"
        input_bg = "#ffffff"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {app_bg};
            color: {text_primary};
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            padding-top: 1.1rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1440px;
        }}

        /* Left dark navy sidebar */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #171936 0%, #1d2042 100%);
            border-right: 1px solid #262a52;
            width: 245px !important;
        }}

        section[data-testid="stSidebar"] * {{
            color: #d9def8;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            display: flex;
            flex-direction: column;
            padding-top: 1.2rem;
            padding-bottom: 1.2rem;
        }}

        .dm-brand {{
            text-align: center;
            padding: 0.25rem 0.5rem 1.1rem 0.5rem;
        }}

        .dm-brand img {{
            width: 72px;
            height: 72px;
            margin-bottom: 0.45rem;
            filter: drop-shadow(0 6px 14px rgba(80, 72, 229, 0.38));
        }}

        .dm-brand-title {{
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff !important;
            margin: 0;
        }}

        .dm-brand-title span {{
            color: #7c74ff !important;
        }}

        .dm-brand-sub {{
            font-size: 0.82rem;
            color: #a9b0d6 !important;
            margin-top: 0.2rem;
            line-height: 1.35;
        }}

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 12px !important;
            padding: 0.62rem 1rem !important;
            font-weight: 600 !important;
            font-size: 0.94rem !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            color: #c8cef0 !important;
            transition: all 0.16s ease;
            margin-bottom: 0.15rem;
        }}

        section[data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(111, 99, 246, 0.18) !important;
            color: #ffffff !important;
        }}

        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #5a50e5 0%, #756af8 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 6px 16px rgba(90, 80, 229, 0.35);
        }}

        .dm-sidebar-footer {{
            margin-top: 2.2rem;
            text-align: center;
            font-size: 0.86rem;
            line-height: 1.4;
            color: #b4bbe2 !important;
            transform: rotate(-4deg);
            opacity: 0.9;
            padding: 0.75rem 0.5rem;
        }}

        /* Top bar */
        .dm-avatar {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: linear-gradient(135deg, #5e53e6, #7d6ef8);
            color: #ffffff;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            box-shadow: 0 4px 10px rgba(94, 83, 230, 0.28);
        }}

        /* Hero Banner */
        .dm-hero {{
            background: {hero_bg};
            border: 1px solid {card_border};
            border-radius: 18px;
            padding: 1.05rem 1.8rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.2rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(32, 38, 92, 0.06);
        }}

        .dm-hero-title {{
            font-size: clamp(1.55rem, 2.5vw, 2.15rem);
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {text_primary};
            margin: 0 0 0.35rem 0;
            line-height: 1.15;
        }}

        .dm-hero-title span {{
            color: {hero_accent};
        }}

        .dm-hero-sub {{
            font-size: 1rem;
            color: {text_muted};
            margin: 0;
            font-weight: 500;
        }}

        .dm-hero img {{
            height: 110px;
            width: auto;
            flex-shrink: 0;
        }}

        /* Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {card_bg};
            border: 1px solid {card_border} !important;
            border-radius: 16px !important;
            box-shadow: 0 6px 20px rgba(28, 33, 74, 0.05);
            padding: 0.35rem 0.45rem;
        }}

        .dm-card-header {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 1.1rem;
            font-weight: 700;
            color: {text_primary};
            margin-bottom: 0.4rem;
        }}

        .dm-icon-badge {{
            width: 30px;
            height: 30px;
            border-radius: 9px;
            background: rgba(98, 88, 240, 0.14);
            color: #6258f0;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
        }}

        /* Uploader styling */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {drop_bg} !important;
            border: 1.8px dashed #bfc5ee !important;
            border-radius: 14px !important;
            padding: 1.1rem 0.9rem !important;
            text-align: center;
        }}

        [data-testid="stFileUploaderDropzone"] button {{
            background: linear-gradient(90deg, #5a50e5 0%, #6f64f6 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.45rem 1.15rem !important;
        }}

        .dm-or-divider {{
            display: flex;
            align-items: center;
            text-align: center;
            color: {text_muted};
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.45rem 0;
        }}
        .dm-or-divider::before,
        .dm-or-divider::after {{
            content: '';
            flex: 1;
            border-bottom: 1px solid {card_border};
        }}
        .dm-or-divider::before {{ margin-right: 0.65rem; }}
        .dm-or-divider::after {{ margin-left: 0.65rem; }}

        .dm-file-pill {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            background: {drop_bg};
            border: 1px solid {card_border};
            border-radius: 12px;
            padding: 0.65rem 0.85rem;
        }}

        .dm-pdf-tag {{
            background: #e53935;
            color: #ffffff;
            font-weight: 800;
            font-size: 0.68rem;
            padding: 0.45rem 0.4rem;
            border-radius: 7px;
            letter-spacing: 0.03em;
            flex-shrink: 0;
        }}

        .dm-file-name {{
            font-weight: 600;
            font-size: 0.88rem;
            color: {text_primary};
            word-break: break-word;
        }}

        .dm-file-meta {{
            font-size: 0.76rem;
            color: #1ea861;
            font-weight: 500;
            margin-top: 0.1rem;
        }}

        /* Example questions card */
        .dm-examples-box {{
            background: {example_bg};
            border-radius: 14px;
            padding: 0.8rem 0.9rem 0.35rem 0.9rem;
            margin-top: 0.55rem;
        }}

        .dm-examples-title {{
            font-weight: 700;
            font-size: 0.9rem;
            color: {text_primary};
            margin-bottom: 0.45rem;
        }}

        /* Example question buttons inside left column */
        .dm-example-btn .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 9px !important;
            color: {text_primary} !important;
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            padding: 0.35rem 0.5rem !important;
            line-height: 1.3 !important;
        }}

        .dm-example-btn .stButton > button:hover {{
            background: rgba(95, 86, 236, 0.10) !important;
            border-color: rgba(95, 86, 236, 0.25) !important;
        }}

        /* Chat bubbles */
        .dm-chat-row-user {{
            display: flex;
            justify-content: flex-end;
            align-items: flex-start;
            gap: 0.6rem;
            margin: 0.65rem 0;
        }}

        .dm-chat-bubble-user {{
            background: {bubble_user};
            color: {text_primary};
            padding: 0.7rem 1.05rem;
            border-radius: 14px 14px 4px 14px;
            max-width: 78%;
            font-size: 0.93rem;
            line-height: 1.48;
            box-shadow: 0 2px 6px rgba(24, 28, 70, 0.04);
        }}

        .dm-chat-time {{
            font-size: 0.72rem;
            color: {text_muted};
            margin-top: 0.25rem;
            text-align: right;
        }}

        .dm-chat-row-bot {{
            display: flex;
            justify-content: flex-start;
            align-items: flex-start;
            gap: 0.65rem;
            margin: 0.75rem 0 0.25rem 0;
        }}

        .dm-bot-avatar {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            flex-shrink: 0;
            border: 1px solid {card_border};
            background: #23264c;
        }}

        .dm-chat-bubble-bot {{
            background: {bubble_bot};
            color: {text_primary};
            padding: 0.9rem 1.15rem;
            border-radius: 4px 16px 16px 16px;
            max-width: 86%;
            font-size: 0.93rem;
            line-height: 1.55;
            border: 1px solid {card_border};
        }}

        /* Bottom chat form */
        [data-testid="stForm"] {{
            border: 1px solid {card_border} !important;
            border-radius: 14px !important;
            background: {input_bg} !important;
            padding: 0.35rem 0.5rem !important;
            margin-top: 0.5rem;
        }}

        [data-testid="stForm"] input {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: {text_primary} !important;
        }}

        [data-testid="stFormSubmitButton"] > button {{
            background: linear-gradient(135deg, #5a50e5, #7266f7) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            min-height: 38px !important;
        }}

        .stButton > button[kind="secondary"] {{
            border-radius: 10px !important;
            border: 1px solid {card_border} !important;
            font-weight: 600 !important;
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #5a50e5 0%, #7266f7 100%) !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    with st.sidebar:
        st.markdown(
            f"""
            <div class="dm-brand">
                <img src="{SIDEBAR_BOT_URI}" alt="DocMind AI"/>
                <div class="dm-brand-title">DocMind <span>AI</span></div>
                <div class="dm-brand-sub">Chat with your<br/>Documents</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = [
            ("Home", "🏠  Home"),
            ("History", "🕒  History"),
            ("Settings", "⚙️  Settings"),
            ("About", "ℹ️  About"),
        ]
        for page_id, label in nav_items:
            is_active = st.session_state.nav_page == page_id
            if st.button(
                label,
                key=f"nav_{page_id}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.nav_page = page_id
                st.rerun()

        st.markdown(
            """
            <div class="dm-sidebar-footer">
                Turn your PDFs<br/>into instant answers!
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_bar_and_hero():
    spacer, theme_col, avatar_col = st.columns([10, 0.7, 0.6])
    with theme_col:
        icon = "🌙" if st.session_state.dark_mode else "☀️"
        if st.button(icon, key="toggle_theme", help="Toggle light / dark theme"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
    with avatar_col:
        st.markdown('<div style="text-align:right;padding-top:2px;"><span class="dm-avatar">J</span></div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="dm-hero">
            <div>
                <h1 class="dm-hero-title"><span>AI Powered</span> Document Chatbot</h1>
                <p class="dm-hero-sub">Upload your PDF and ask anything...! 🚀</p>
            </div>
            <img src="{HERO_BOT_URI}" alt="DocMind Mascot"/>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _process_uploaded_pdf(uploaded_file, active_api_key: str):
    current_file = (uploaded_file.name, uploaded_file.size)
    if st.session_state.processed_file == current_file:
        return

    with st.status(f"Processing **{uploaded_file.name}**...", expanded=True) as status:
        try:
            st.write("Extracting text from PDF...")
            text, page_count = extract_pdf_text(uploaded_file)

            st.write("Generating Gemini embeddings & building FAISS index...")
            vector_store, chunk_count = create_vector_store(text, api_key=active_api_key)

            st.session_state.vector_store = vector_store
            st.session_state.processed_file = current_file
            st.session_state.doc_text = text
            st.session_state.translated_text = ""
            st.session_state.translated_lang = ""
            st.session_state.doc_info = {
                "name": uploaded_file.name,
                "size": _format_size(uploaded_file.size),
                "pages": page_count,
                "chunks": chunk_count,
                "time": _now_str(),
            }
            st.session_state.messages = []
            _save_to_history()

            status.update(
                label=f"Ready: {uploaded_file.name} ({page_count} pages, {chunk_count} chunks)",
                state="complete",
                expanded=False,
            )
            st.rerun()
        except Exception as exc:
            status.update(label="Document processing failed", state="error", expanded=True)
            st.error(str(exc))


def render_documents_panel(active_api_key: str):
    with st.container(border=True):
        st.markdown(
            '<div class="dm-card-header"><span class="dm-icon-badge">📄</span> Your Documents</div>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload a PDF file",
            type=["pdf"],
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Drag & drop or click Browse files to upload a text-based PDF.",
        )

        if uploaded_file is not None:
            if not active_api_key:
                st.error("Add `GOOGLE_API_KEY` in `.env` or enter it in **Settings** first.")
            else:
                _process_uploaded_pdf(uploaded_file, active_api_key)

        if st.session_state.doc_info:
            st.markdown('<div class="dm-or-divider">OR</div>', unsafe_allow_html=True)
            doc = st.session_state.doc_info
            file_col, del_col = st.columns([5.2, 1])
            with file_col:
                st.markdown(
                    f"""
                    <div class="dm-file-pill">
                        <div class="dm-pdf-tag">PDF</div>
                        <div>
                            <div class="dm-file-name">{html.escape(doc['name'])}</div>
                            <div class="dm-file-meta">{html.escape(doc['size'])} • {doc['pages']} pages • Uploaded successfully</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with del_col:
                if st.button("🗑️", key="delete_doc_btn", help="Remove current PDF", use_container_width=True):
                    reset_document()
                    st.rerun()
        else:
            st.caption("No PDF uploaded yet. Choose a PDF file above to start chatting.")

        st.markdown(
            """
            <div class="dm-examples-box">
                <div class="dm-examples-title">💡 Example Questions:</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="dm-example-btn">', unsafe_allow_html=True)
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(f"✅  {example}", key=f"example_q_{idx}", use_container_width=True):
                if st.session_state.vector_store is None:
                    st.warning("Upload a PDF file first to ask this question.")
                else:
                    st.session_state.workspace_mode = "Chat"
                    st.session_state.pending_question = example
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def _submit_question(question_text: str, active_api_key: str):
    clean_q = question_text.strip()
    if not clean_q:
        return
    if not active_api_key:
        st.error("Gemini API key is missing. Set it in `.env` or **Settings**.")
        return
    if st.session_state.vector_store is None:
        st.warning("Please upload a PDF document first.")
        return

    st.session_state.messages.append(
        {"role": "user", "content": clean_q, "time": _now_str()}
    )
    with st.spinner("Searching document and generating answer..."):
        try:
            answer, sources = ask_document_question(
                st.session_state.vector_store,
                clean_q,
                api_key=active_api_key,
                target_language=st.session_state.answer_lang,
            )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "time": _now_str(),
                }
            )
            _save_to_history()
        except Exception as exc:
            st.error(f"Error generating answer: {exc}")


def _render_chat_messages():
    if not st.session_state.messages:
        if st.session_state.vector_store is None:
            welcome_html = "Hello! Upload a PDF on the left, then ask any question about it below."
        else:
            doc_name = html.escape(st.session_state.doc_info["name"])
            lang = html.escape(st.session_state.answer_lang)
            welcome_html = (
                f"<strong>{doc_name}</strong> is indexed and ready! "
                f"Ask anything below (Answer language: <strong>{lang}</strong>)."
            )
        st.markdown(
            f"""
            <div class="dm-chat-row-bot">
                <img class="dm-bot-avatar" src="{SIDEBAR_BOT_URI}" alt="Bot"/>
                <div class="dm-chat-bubble-bot">
                    {welcome_html}
                    <div class="dm-chat-time">{_now_str()}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for message in st.session_state.messages:
        ts = html.escape(message.get("time", ""))
        if message["role"] == "user":
            safe_text = html.escape(message["content"]).replace("\n", "<br/>")
            st.markdown(
                f"""
                <div class="dm-chat-row-user">
                    <div>
                        <div class="dm-chat-bubble-user">{safe_text}</div>
                        <div class="dm-chat-time">{ts} ✓✓</div>
                    </div>
                    <span class="dm-avatar" style="width:34px;height:34px;font-size:0.85rem;">J</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            bot_col_avatar, bot_col_msg = st.columns([0.6, 8.4])
            with bot_col_avatar:
                st.markdown(
                    f'<img class="dm-bot-avatar" src="{SIDEBAR_BOT_URI}" alt="Bot"/>',
                    unsafe_allow_html=True,
                )
            with bot_col_msg:
                with st.container(border=True):
                    st.markdown(message["content"])
                    if ts:
                        st.markdown(f'<div class="dm-chat-time">{ts}</div>', unsafe_allow_html=True)
                    if message.get("sources"):
                        with st.expander("View retrieved document excerpts"):
                            for idx, excerpt in enumerate(message["sources"], start=1):
                                st.markdown(f"**Excerpt {idx}:**")
                                st.caption(excerpt)


def _render_language_selector(key_prefix: str, compact: bool = False):
    """Render preferred answer-language selector and sync it to session state."""
    current = st.session_state.answer_lang
    presets = LANGUAGES[:-1]
    if current in presets:
        default_idx = presets.index(current)
    elif st.session_state.custom_answer_lang or current not in presets:
        default_idx = len(LANGUAGES) - 1
    else:
        default_idx = 0

    selected = st.selectbox(
        "Answer Language",
        LANGUAGES,
        index=default_idx,
        key=f"{key_prefix}_lang_select",
        label_visibility="collapsed" if compact else "visible",
        help="Select your preferred language. Chatbot answers will be displayed in this language.",
    )
    if selected == "Other (Custom)":
        custom_val = st.text_input(
            "Custom Answer Language",
            value=st.session_state.custom_answer_lang,
            placeholder="e.g., Tamil, Korean, Italian",
            key=f"{key_prefix}_custom_lang",
            label_visibility="collapsed" if compact else "visible",
        )
        st.session_state.custom_answer_lang = custom_val.strip()
        st.session_state.answer_lang = st.session_state.custom_answer_lang or "English"
    else:
        st.session_state.answer_lang = selected


def _render_translate_section(active_api_key: str):
    if not st.session_state.doc_text:
        st.info("Upload a PDF document on the left to translate its full text.")
        return

    preferred = st.session_state.answer_lang
    default_idx = LANGUAGES.index(preferred) if preferred in LANGUAGES and preferred != "English" else 1

    col1, col2 = st.columns([2, 2])
    with col1:
        selected_lang = st.selectbox("Target Language", LANGUAGES, index=default_idx, key="trans_lang_select")
    with col2:
        custom_lang = ""
        if selected_lang == "Other (Custom)":
            custom_lang = st.text_input(
                "Enter Target Language",
                value=st.session_state.custom_answer_lang,
                placeholder="e.g., Tamil, Korean, Italian",
            )

    target_lang = custom_lang.strip() if selected_lang == "Other (Custom)" else selected_lang

    if st.button("Translate Document", type="primary"):
        if not target_lang:
            st.warning("Please enter a target language.")
        elif not active_api_key:
            st.error("Gemini API key is missing. Add it in `.env` or **Settings**.")
        else:
            with st.spinner(f"Translating PDF to {target_lang}..."):
                try:
                    translated = translate_text(
                        st.session_state.doc_text,
                        target_lang,
                        api_key=active_api_key,
                    )
                    st.session_state.translated_text = translated
                    st.session_state.translated_lang = target_lang
                except Exception as exc:
                    st.error(f"Translation error: {exc}")

    if st.session_state.translated_text:
        st.success(f"Translated to **{st.session_state.translated_lang}**:")
        st.text_area(
            "Translated Output",
            value=st.session_state.translated_text,
            height=300,
        )
        base_name = st.session_state.doc_info["name"].rsplit(".", 1)[0]
        st.download_button(
            "Download Translated Text (.txt)",
            data=st.session_state.translated_text,
            file_name=f"{base_name}_{st.session_state.translated_lang.lower()}.txt",
            mime="text/plain",
        )


def render_chat_panel(active_api_key: str):
    with st.container(border=True):
        hdr_col, lang_col, mode_col, clear_col = st.columns([3.5, 2.1, 1.9, 1.5])
        with hdr_col:
            st.markdown(
                '<div class="dm-card-header"><span class="dm-icon-badge">💬</span> Chat with your Document</div>',
                unsafe_allow_html=True,
            )
        with lang_col:
            _render_language_selector("chat", compact=True)
        with mode_col:
            mode_label = "🌐 Translate PDF" if st.session_state.workspace_mode == "Chat" else "💬 Back to Chat"
            if st.button(mode_label, key="switch_mode_btn", use_container_width=True):
                st.session_state.workspace_mode = (
                    "Translate" if st.session_state.workspace_mode == "Chat" else "Chat"
                )
                st.rerun()
        with clear_col:
            if st.button("🗑️ Clear Chat", key="clear_chat_btn", use_container_width=True):
                clear_chat()
                st.rerun()

        if st.session_state.answer_lang.lower() != "english":
            st.caption(f"🌐 Chatbot responses will be answered in **{st.session_state.answer_lang}**.")

        st.divider()

        if st.session_state.workspace_mode == "Translate":
            _render_translate_section(active_api_key)
            return

        if st.session_state.pending_question:
            pending = st.session_state.pending_question
            st.session_state.pending_question = ""
            _submit_question(pending, active_api_key)

        _render_chat_messages()

        with st.form("chat_prompt_form", clear_on_submit=True):
            in_col, send_col = st.columns([9, 1.1])
            with in_col:
                placeholder = f"Ask anything about your document (Answer in {st.session_state.answer_lang})..."
                user_prompt = st.text_input(
                    "Ask a question",
                    placeholder=placeholder,
                    label_visibility="collapsed",
                )
            with send_col:
                submitted = st.form_submit_button("➤", use_container_width=True)

        if submitted and user_prompt.strip():
            _submit_question(user_prompt, active_api_key)
            st.rerun()


def render_history_page():
    with st.container(border=True):
        st.markdown(
            '<div class="dm-card-header"><span class="dm-icon-badge">🕒</span> Session History</div>',
            unsafe_allow_html=True,
        )
        if not st.session_state.session_history:
            st.info("No documents have been processed in this session yet. Upload a PDF in **Home** to begin.")
            return

        for idx, item in enumerate(st.session_state.session_history):
            with st.expander(f"📄 {item['name']} ({item['pages']} pages • {item['size']} • {item['time']})", expanded=(idx == 0)):
                if not item["messages"]:
                    st.caption("No questions asked for this document yet.")
                else:
                    for msg in item["messages"]:
                        prefix = "**You:**" if msg["role"] == "user" else "**DocMind AI:**"
                        st.markdown(f"{prefix} {msg['content']}")


def render_settings_page(env_api_key: str | None):
    with st.container(border=True):
        st.markdown(
            '<div class="dm-card-header"><span class="dm-icon-badge">⚙️</span> Settings</div>',
            unsafe_allow_html=True,
        )
        _render_language_selector("settings", compact=False)

        st.divider()
        if env_api_key:
            st.success("`GOOGLE_API_KEY` is loaded from `.env`.")
        override_key = st.text_input(
            "Override Gemini API Key (optional)",
            value=st.session_state.custom_api_key,
            type="password",
            help="Leave blank to use GOOGLE_API_KEY from .env.",
        )
        st.session_state.custom_api_key = override_key


def render_about_page():
    with st.container(border=True):
        st.markdown(
            '<div class="dm-card-header"><span class="dm-icon-badge">ℹ️</span> About DocMind AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            **DocMind AI** is an AI-powered PDF question-answering and translation chatbot built with Retrieval-Augmented Generation (RAG).

            **Technology Stack:**
            - **LLM:** Google Gemini 3.5 Flash-Lite
            - **Embeddings:** Gemini Embedding 001
            - **Vector Store:** FAISS
            - **PDF & Orchestration:** PyPDF, LangChain, and Streamlit
            """
        )


def main():
    _init_state()
    inject_styles(st.session_state.dark_mode)

    env_api_key = load_api_key()
    active_api_key = clean_api_key(st.session_state.custom_api_key) or env_api_key

    render_sidebar()
    render_top_bar_and_hero()

    page = st.session_state.nav_page
    if page == "Home":
        left_col, right_col = st.columns([1.05, 1.85], gap="medium")
        with left_col:
            render_documents_panel(active_api_key)
        with right_col:
            render_chat_panel(active_api_key)
    elif page == "History":
        render_history_page()
    elif page == "Settings":
        render_settings_page(env_api_key)
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
