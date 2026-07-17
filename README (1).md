# Task 4 — Context-Aware Chatbot Using RAG
**DevelopersHub Corporation — AI/ML Engineering Internship**

## Objective
Build a conversational chatbot that remembers context across turns and retrieves answers from a
vectorized document store (Retrieval-Augmented Generation), deployed with Streamlit.

## Dataset
Custom knowledge-base corpus (12 documents) describing a fictional SaaS product, **CloudSync**
(pricing, security, sync behavior, integrations, support) — representative of internal product
documentation a real support chatbot would be grounded on.

## Methodology / Approach
1. **Vector store**: Documents embedded with character n-gram TF-IDF (robust to word-form
   variants like "encrypted"/"encryption" without needing an embedding API).
2. **Retriever**: Cosine similarity top-k lookup against the vector store.
3. **Conversational memory**: Full turn history is stored; short, ambiguous follow-up questions
   (low retrieval confidence on their own) are blended with the previous user turn before
   retrieval, so "What does it include?" after a pricing question still resolves correctly —
   while unambiguous follow-ups aren't wrongly dragged toward the previous topic.
4. **Deployment**: `app.py` — a Streamlit chat interface with retrieved-passage transparency.
5. **Production path**: The notebook's Section 6 shows the equivalent LangChain +
   FAISS + LLM pipeline (`ConversationalRetrievalChain`) for real embeddings and generative answers.

## Key Results / Observations
- Direct questions retrieve the correct passage with high confidence (~0.6–0.8 similarity).
- Both tested follow-up questions resolved correctly using the ambiguity-gated context blending,
  avoiding the common RAG bug where every short question blindly inherits the last topic.
- Fully offline and dependency-light — runs with just `scikit-learn`, no external API needed for
  the retrieval demo; swap in the LangChain block for real LLM-generated answers.

## Files
- `context_aware_rag_chatbot.ipynb` — full notebook (knowledge base -> vector store -> RAG chatbot
  class -> multi-turn test -> LangChain production reference)
- `test_run.py` — standalone verification script
- `app.py` — Streamlit deployment
- `retrieval_confidence.png` — visualization

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn streamlit
jupyter notebook context_aware_rag_chatbot.ipynb   # explore the notebook
streamlit run app.py                               # run the chatbot UI
```

## Skills Gained
Conversational AI development · Document embedding and vector search ·
Retrieval-Augmented Generation (RAG) · LLM integration and deployment
