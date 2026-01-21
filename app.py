import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from rag_pipeline import build_retrieval_chain
from Db_store import (
    ensure_db_dir,
    list_sessions,
    create_session,
    get_messages,
    append_message,
)


st.set_page_config(page_title="LARRY", page_icon="🏋️‍♂️")


load_dotenv()


RESPONSE_DELAY_SEC = float(os.getenv("RESPONSE_DELAY_SEC", "8.0"))
MAX_HISTORY_FOR_LLM = int(os.getenv("MAX_HISTORY_FOR_LLM", "8"))

VECTOR_DB_PATH = "faiss_index"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Please set it in your .env file.")
    st.stop()

ensure_db_dir()


@st.cache_resource
def load_retrieval_chain():
    """Build and cache the full RAG retrieval chain."""
    try:
        return build_retrieval_chain(
            vector_db_path=VECTOR_DB_PATH,
            k=5,
            embeddings_model_name="sentence-transformers/all-MiniLM-L6-v2",
            groq_api_key=GROQ_API_KEY,
            llm_model="llama-3.3-70b-versatile",
            temperature=0.0,
        )
    except FileNotFoundError:
        st.error(f"Vector database not found at {VECTOR_DB_PATH}.")
        st.warning("Please run `python vector_database.py` first to create the database.")
        st.stop()
    except Exception as e:
        st.error(f"Failed to initialize RAG pipeline: {e}")
        st.stop()


retrieval_chain = load_retrieval_chain()

st.sidebar.header("Chat history")

st.sidebar.markdown(
    """
    <style>
    /* Make the first button in the sidebar white */
    div[data-testid="stSidebar"] .stButton:nth-of-type(1) button {
      background-color: #ffffff !important;
      color: #000000 !important;
      border: 1px solid #dcdcdc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if st.sidebar.button("New chat", key="new_chat_btn", use_container_width=True):
    st.session_state.pop("current_session_id", None)
    st.session_state["chat_history"] = []
    st.rerun()

sessions = list_sessions(limit=50)


for s in sessions:
    row = st.sidebar.container()
    c1, c2 = row.columns([0.82, 0.18])
    label = (s.get("title") or "Untitled conversation")[:40]
    open_clicked = c1.button(label, key=f"open_{s['id']}")
    del_clicked = c2.button("🗑️", key=f"del_{s['id']}")

    if open_clicked:
        st.session_state["current_session_id"] = s["id"]
        msgs = get_messages(s["id"])
        st.session_state["chat_history"] = []
        for m in msgs:
            role = (m.get("role") or "").lower()
            content = m.get("content", "")
            if role == "user":
                st.session_state["chat_history"].append(HumanMessage(content=content))
            elif role == "assistant":
                st.session_state["chat_history"].append(AIMessage(content=content))
            else:
                st.session_state["chat_history"].append(AIMessage(content=content))
        st.rerun()

    if del_clicked:
        from Db_store import delete_session
        deleted = delete_session(s["id"])
        if st.session_state.get("current_session_id") == s["id"]:
            st.session_state.pop("current_session_id", None)
            st.session_state["chat_history"] = []
        st.rerun()

st.sidebar.markdown("---")
col_a, col_b = st.sidebar.columns([0.65, 0.35])
with col_a:
    clear_all_clicked = st.button("Delete all chats", key="clear_all_chats")
with col_b:
    confirm_clear = st.checkbox("Confirm", key="confirm_clear_all")

if clear_all_clicked and confirm_clear:
    from Db_store import delete_all_sessions
    _n = delete_all_sessions()
    st.session_state.pop("current_session_id", None)
    st.session_state["chat_history"] = []
    st.rerun()

st.title(" Larry")
st.markdown("""
Ask larry, Lift Smarter, Live Better.
""")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

current_session_id = st.session_state.get("current_session_id")

for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("Human"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("AI"):
            st.markdown(message.content)


user_query = st.chat_input("Ask Larry a fitness and dietary question...")

if user_query:
    with st.chat_message("Human"):
        st.markdown(user_query)

    if not current_session_id:
        title = user_query.strip().split("\n")[0][:80]
        sess = create_session(title)
        current_session_id = sess["id"]
        st.session_state["current_session_id"] = current_session_id

    append_message(current_session_id, role="user", content=user_query)

    st.session_state.chat_history.append(HumanMessage(content=user_query))

    with st.chat_message("AI"):
        with st.spinner("Larry is thinking..."):
            ai_response = None
            error_msg = None
            history_for_llm = st.session_state.chat_history[-MAX_HISTORY_FOR_LLM:]
            payload = {
                "input": user_query,
                "chat_history": history_for_llm,
            }
            try:
                response = retrieval_chain.invoke(payload)
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "rate" in error_msg.lower() or "timeout" in error_msg.lower():
                    try:
                        time.sleep(3)
                        response = retrieval_chain.invoke(payload)
                    except Exception as e2:
                        error_msg = str(e2)
                        response = None
                else:
                    response = None

            if response:
                context_val = response.get("context")
                ans = response.get("answer")
                if ans:
                    ai_response = ans
                else:
                    ai_response = "I don't know based on the provided context." if not context_val else ""
                    if ai_response == "":
                        ai_response = "I don't know based on the provided context."
            else:
                ai_response = "Sorry, I ran into a temporary issue generating a response. Please try again."
                if error_msg:
                    st.info(f"Model error: {error_msg}")

            time.sleep(RESPONSE_DELAY_SEC)
            st.markdown(ai_response)

    append_message(current_session_id, role="assistant", content=ai_response)

    st.session_state.chat_history.append(AIMessage(content=ai_response))
