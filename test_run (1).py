import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- Custom knowledge base (internal docs corpus) ----
knowledge_base = [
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

class SimpleRAGChatbot:
    def __init__(self, documents, top_k=2):
        self.documents = documents
        self.top_k = top_k
        # Character n-gram TF-IDF: robust to word-form variations (e.g. "encrypted" vs
        # "encryption") without needing a stemmer/lemmatizer library.
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
        self.doc_vectors = self.vectorizer.fit_transform(documents)
        self.history = []  # list of (role, text)

    def retrieve(self, query):
        # Context-aware retrieval: only fall back to the previous turn's context when the
        # current query is ambiguous on its own (low similarity to any document) AND short,
        # e.g. "What does it include?". If the query is already specific enough
        # (e.g. "Is it encrypted?" clearly matches encryption docs), it is used as-is.
        qvec = self.vectorizer.transform([query]).toarray()[0]
        raw_sims = cosine_similarity(qvec.reshape(1, -1), self.doc_vectors)[0]

        last_user_turns = [t for r, t in self.history if r == 'user']
        if last_user_turns and len(query.split()) <= 6 and raw_sims.max() < 0.25:
            prev_vec = self.vectorizer.transform([last_user_turns[-1]]).toarray()[0]
            qvec = 0.6 * qvec + 0.4 * prev_vec
            sims = cosine_similarity(qvec.reshape(1, -1), self.doc_vectors)[0]
        else:
            sims = raw_sims

        top_idx = np.argsort(-sims)[:self.top_k]
        return [(self.documents[i], sims[i]) for i in top_idx]

    def answer(self, query):
        retrieved = self.retrieve(query)
        context = " ".join([doc for doc, score in retrieved if score > 0.05])
        if not context:
            response = "I couldn't find anything relevant in the knowledge base for that."
        else:
            response = f"Based on our docs: {retrieved[0][0]}"
        self.history.append(('user', query))
        self.history.append(('assistant', response))
        return response, retrieved


bot = SimpleRAGChatbot(knowledge_base)

turns = [
    "How much does the Pro plan cost?",
    "What does it include?",          # follow-up, context-aware
    "How do I reset my password?",
    "Is it encrypted?",               # follow-up about CloudSync security implicitly
]

for t in turns:
    resp, retrieved = bot.answer(t)
    print("USER:", t)
    print("BOT:", resp)
    print("  (top match score: %.3f)" % retrieved[0][1])
    print()

print("Conversation memory length:", len(bot.history))
