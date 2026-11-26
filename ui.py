"""Streamlit chat UI that talks to the FastAPI service."""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chat", page_icon="💬")
st.markdown(
    "<style>.stApp {direction: rtl; text-align: right;}</style>",
    unsafe_allow_html=True,
)
st.title("دستیار دانش سازمانی")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render(msg):
    st.markdown(msg["content"])
    if msg.get("sources"):
        pages = sorted({s["page"] for s in msg["sources"]})
        st.caption("منبع: صفحه " + "، ".join(map(str, pages)))


# Show previous messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        render(m)

question = st.chat_input("سؤالت را بنویس...")
if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        render(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("در حال جست‌وجو..."):
            try:
                r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=60)
                r.raise_for_status()
                data = r.json()
                bot_msg = {
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data["sources"],
                }
            except Exception as e:
                bot_msg = {"role": "assistant", "content": f"خطا در اتصال به API: {e}"}
        render(bot_msg)
    st.session_state.messages.append(bot_msg)