"""ui.py - Streamlit RTL chat UI. Calls only the FastAPI /ask endpoint."""
import re

import requests
import streamlit as st

API = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="دستیار دانش سازمانی", page_icon="📄", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stChatInput textarea {
    font-family: 'Vazirmatn', Tahoma, sans-serif !important;
    direction: rtl;
    text-align: right;
}

/* hide Streamlit chrome */
header[data-testid="stHeader"], #MainMenu, footer,
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }

/* hide chat avatars */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] { display: none !important; }

.stApp { background: #f7f8fa; }
.block-container { max-width: 720px; padding-top: 3rem; padding-bottom: 6rem; }

.app-title {
    font-size: 1.6rem; font-weight: 600; line-height: 2.2;
    color: #111827; margin: 0;
}
.app-sub {
    color: #6b7280; font-size: .9rem; line-height: 2;
    margin: 0 0 1.5rem 0;
}

/* message bubbles */
[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: .7rem 1rem;
    margin-bottom: .6rem;
    border: none;
    max-width: 85%;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #dbeafe;
    margin-right: 0;
    margin-left: auto;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    margin-left: 0;
    margin-right: auto;
}

.src {
    color: #6b7280; font-size: .78rem; margin-top: .5rem;
    padding-top: .4rem; border-top: 1px dashed #e5e7eb;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="app-title">دستیار دانش سازمانی</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-sub">سؤال خود را درباره‌ی سند بپرسید؛ پاسخ همراه با شماره‌ی صفحه‌ی منبع می‌آید.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def clean_answer(text: str) -> str:
    """Remove citation markers like [1] or [1], [2] from the displayed text only."""
    text = re.sub(r"\s*\[\d+\](\s*[،,]\s*\[\d+\])*", "", text)
    return text.strip()


def pages_line(sources: list) -> str:
    pages = sorted({s["page"] for s in sources})
    return "منبع: صفحه " + "، ".join(str(p) for p in pages) if pages else ""


def render(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("src"):
            st.markdown(f'<div class="src">{msg["src"]}</div>', unsafe_allow_html=True)


for m in st.session_state.messages:
    render(m)

question = st.chat_input("سؤالت را بنویس...")
if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("در حال جستجو در سند..."):
            try:
                r = requests.post(API, json={"question": question}, timeout=90)
                r.raise_for_status()
                data = r.json()
                bot_msg = {
                    "role": "assistant",
                    "content": clean_answer(data["answer"]),
                    "src": pages_line(data["sources"]),
                }
            except Exception:
                bot_msg = {
                    "role": "assistant",
                    "content": "خطا در ارتباط با سرور. چند لحظه بعد دوباره امتحان کن.",
                    "src": "",
                }
        st.markdown(bot_msg["content"])
        if bot_msg["src"]:
            st.markdown(f'<div class="src">{bot_msg["src"]}</div>', unsafe_allow_html=True)
    st.session_state.messages.append(bot_msg)