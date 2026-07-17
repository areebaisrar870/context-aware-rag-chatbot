"""
Streamlit deployment for the Context-Aware RAG Chatbot (Task 4).
Run with: streamlit run app.py
"""
import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_BASE = [
    "Our product, CloudSync, offers real-time file synchronization across Windows, macOS, and Linux devices.",
    "CloudSync's free tier includes 5GB of storage and syncing for up to 2 devices.",
    "The Pro plan costs $9.99 per month and includes 1TB of storage, unlimited devices, and version history.",
    "To reset your CloudSync password, go to Settings > Account > Reset Password and follow the emailed link.",
    "CloudSync uses AES-256 encryption for all files at rest and TLS 1.3 for files in transit.",
    "Two-factor authentication can be enabled under Settings > Security > Two-Factor Authentication.",
    "The CloudSync mobile app is available on both iOS and Android and supports offline access to starred files.",
    "If a sync conflict occurs, CloudSync keeps both versions and appends '(conflicted copy)' to the filename.",
    "Team plans start at $12.99 per user per month and include shared folders, admin controls, and audit logs.",
    "CloudSync retains deleted files in the Trash for 30 days before permanent deletion on the Pro plan.",
    "You can share a file or folder externally by right-clicking it and selecting 'Get shareable link'.",
    "CloudSync integrates with Slack, Microsoft Teams, and Google Workspace via the Integrations panel.",
]


class RAGChatbot:
    def __init__(self, documents, top_k=2):
        self.documents = documents
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
        self.doc_vectors = self.vectorizer.fit_transform(documents)

    def retrieve(self, query, history):
        qvec = self.vectorizer.transform([query]).toarray()[0]
        raw_sims = cosine_similarity(qvec.reshape(1, -1), self.doc_vectors)[0]

        last_user_turns = [t for r, t in history if r == 'user']
        if last_user_turns and len(query.split()) <= 6 and raw_sims.max() < 0.25:
            prev_vec = self.vectorizer.transform([last_user_turns[-1]]).toarray()[0]
            qvec = 0.6 * qvec + 0.4 * prev_vec
            sims = cosine_similarity(qvec.reshape(1, -1), self.doc_vectors)[0]
        else:
            sims = raw_sims

        top_idx = np.argsort(-sims)[:self.top_k]
        return [(self.documents[i], sims[i]) for i in top_idx]

    def answer(self, query, history):
        retrieved = self.retrieve(query, history)
        best_doc, best_score = retrieved[0]
        if best_score < 0.05:
            return "I couldn't find anything relevant in the knowledge base for that.", retrieved
        return f"Based on our docs: {best_doc}", retrieved


st.set_page_config(page_title="CloudSync Support Bot", page_icon="💬")
st.title("💬 CloudSync Support Bot (RAG Demo)")
st.caption("Context-aware chatbot grounded on a custom knowledge base — Task 4, DevelopersHub Internship")

if "bot" not in st.session_state:
    st.session_state.bot = RAGChatbot(KNOWLEDGE_BASE)
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.write(text)

query = st.chat_input("Ask about CloudSync (pricing, security, sync, etc.)")
if query:
    st.session_state.history.append(("user", query))
    with st.chat_message("user"):
        st.write(query)

    response, retrieved = st.session_state.bot.answer(query, st.session_state.history)
    st.session_state.history.append(("assistant", response))
    with st.chat_message("assistant"):
        st.write(response)
        with st.expander("Retrieved passages"):
            for doc, score in retrieved:
                st.write(f"`{score:.3f}` — {doc}")

with st.sidebar:
    st.subheader("Knowledge Base")
    for doc in KNOWLEDGE_BASE:
        st.markdown(f"- {doc}")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
