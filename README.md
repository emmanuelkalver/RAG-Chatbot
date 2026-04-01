# 💬 RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions grounded in your own documents — no hallucinations, no generic responses.

## 🧠 How It Works
1. Documents are chunked and embedded into a vector database
2. User query is embedded and matched against stored vectors
3. Relevant chunks are retrieved and passed to the LLM as context
4. LLM generates a grounded, accurate response

## 🛠️ Tech Stack
`Python` `LangChain` `ChromaDB` `Ollama` `Streamlit` `Vector Embeddings`

## 🚀 Features
- Upload and query your own PDFs
- Context-aware multi-turn conversation
- Fully local — no data sent to external APIs
- Clean Streamlit interface

## 📦 Setup
```bash
git clone https://github.com/emmanuelkalver/RAG-Chatbot
cd RAG-Chatbot
pip install -r requirements.txt
streamlit run app.py
```

## 📬 Contact
[LinkedIn](https://linkedin.com/in/kalver-emmanuel-8a318a3a3) · emmanuelkalver@gmail.com
