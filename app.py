import os
import logging
from pathlib import Path
from collections import Counter
import streamlit as st

st.set_page_config(page_title="Knowledge AI", page_icon="📚", layout="wide")
st.markdown("""<style>
.block-container {max-width:1200px;padding-top:2rem}
[data-testid="stMetric"] {border:1px solid #9bb5a5;border-radius:12px;padding:18px}
.stChatMessage {border:1px solid #9bb5a555;border-radius:14px;padding:12px}
</style>""", unsafe_allow_html=True)
try:
    key = st.secrets.get("GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
except (FileNotFoundError, KeyError):
    key = os.getenv("GEMINI_API_KEY", "")
if key:
    os.environ["GEMINI_API_KEY"] = key

root = Path(__file__).parent / "knowledge-base"
docs = sorted(root.rglob("*.md"))
categories = Counter(p.parent.name for p in docs)
st.session_state.setdefault("messages", [])
with st.sidebar:
    st.title("Knowledge AI")
    st.caption("Insurellm · Enterprise RAG")
    page = st.radio("Workspace", ["Overview", "Insure LLM Assistant", "Knowledge Base", "RAG Pipeline"])
    st.divider()
    st.caption("Research demo · synthetic insurance knowledge")
    if st.button("Reset conversation"):
        st.session_state.messages = []
        st.rerun()

if page == "Overview":
    st.title("Enterprise knowledge intelligence")
    st.write("Explore insurance-related documents and ask grounded questions using retrieval-augmented generation.")
    a,b,c = st.columns(3)
    a.metric("Source documents", len(docs))
    b.metric("Categories", len(categories))
    c.metric("API key", "Configured" if os.getenv("GEMINI_API_KEY") else "Not set")
    st.subheader("Document distribution")
    if categories:
        st.bar_chart(dict(categories))
    else:
        st.info("No Markdown source files found in the deployed repository.")
    st.caption("Document counts reflect source files, not verified indexed passages. API configuration does not establish service health.")
elif page == "Knowledge Base":
    st.title("Knowledge base")
    q = st.text_input("Search document names or categories")
    for p in docs:
        if q.lower() in str(p.relative_to(root)).lower():
            with st.expander(str(p.relative_to(root))):
                st.text(p.read_text(encoding="utf-8", errors="replace")[:12000])
    if not docs:
        st.info("No source documents available.")
elif page == "RAG Pipeline":
    st.title("How the system works")
    st.markdown("**Source documents → Chunking → Local TF-IDF vectors → Similarity retrieval → Gemini response**")
    st.write("The existing backend retrieves relevant passages using local lexical similarity and generates answers from context. Greetings bypass retrieval.")
    st.write("Retrieval: local TF-IDF vectors (no embedding API)")
    st.write("Generation model: available Gemini text Flash model (auto-selected)")
    st.info("The local search index is cached in memory. This is a research demo, not insurance advice.")
else:
    st.title("Insure LLM Assistant")
    st.caption("Ask about the Insurellm knowledge base.")
    def show(m):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Retrieved passages"):
                    for s in m["sources"]:
                        st.text(s)
    for m in st.session_state.messages:
        show(m)
    if prompt := st.chat_input("Ask a question about the knowledge base"):
        history = [{k:m[k] for k in ("role","content")} for m in st.session_state.messages if not m.get("failed")]
        user = {"role":"user","content":prompt}
        st.session_state.messages.append(user)
        show(user)
        try:
            with st.spinner("Preparing answer..."):
                from answer import answer_question
                answer, sources = answer_question(prompt, history)
                msg = {"role":"assistant","content":answer or "No text returned.", "sources":[str(s.metadata.get("source","Unknown"))+" — "+s.page_content[:500] for s in sources]}
        except Exception as exc:
            logging.warning("Answer failed: %s; status=%s", type(exc).__name__, getattr(exc, "code", "unknown"))
            status = getattr(exc, "code", None)
            status = status if isinstance(status, int) else "unknown"
            detail = str(exc) if type(exc) is RuntimeError and str(exc).startswith(("Gemini generation failed:", "Gemini model discovery failed (HTTP")) else f"{type(exc).__name__}; status {status}"
            msg = {"role":"assistant","content":"Request failed: "+detail, "failed":True}
        st.session_state.messages.append(msg)
        show(msg)
