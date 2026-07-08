# 📄 PDF Q&A Chatbot using Hybrid Retrieval-Augmented Generation (RAG)

A Streamlit-based AI chatbot that answers questions from uploaded PDF documents using **Hybrid Retrieval-Augmented Generation (RAG)**. The application combines **semantic search (FAISS + sentence-transformer embeddings)** with **keyword search (BM25)** to retrieve the most relevant document chunks before generating accurate responses using **Google Gemini 2.5 Flash**.

---

## 🚀 Features

- 📂 Upload one or multiple PDF documents
- 📖 Extract text from PDFs
- ✂️ Automatic document chunking
- 🧠 Generate embeddings using HuggingFace Sentence Transformers
- 🔍 Hybrid Retrieval
  - Semantic Search (FAISS)
  - Keyword Search (BM25)
  - Ensemble Retriever
- 🤖 Answer generation using Gemini 2.5 Flash
- 💬 Interactive chat interface
- 📝 Session-based chat history
- ⚡ Cached vector database for faster responses

---

## 🏗️ Architecture

```
                 +----------------------+
                 |     Upload PDFs      |
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |  Extract PDF Text    |
                 |    (pdfplumber)      |
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |   Document Chunking  |
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 | Generate Embeddings  |
                 |  (MiniLM-L6-v2)      |
                 +----------+-----------+
                            |
                            v
                    +---------------+
                    |     FAISS     |
                    +-------+-------+
                            |
           +----------------+----------------+
           |                                 |
           v                                 v
    Semantic Search                  BM25 Search
           |                                 |
           +---------------+-----------------+
                           |
                           v
                  Ensemble Retriever
                           |
                           v
                Google Gemini 2.5 Flash
                           |
                           v
                   Final Response
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Retrieval Strategy | Ensemble Retriever |
| Framework | LangChain |
| PDF Processing | pdfplumber |
| Language | Python |

---

## 📁 Project Structure

```
PDF-QNA-Hybrid-RAG/
│
├── App.py
├── RAG_Pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── assets/
│   ├── architecture.png
│   ├── demo.gif
│   ├── home.png
│   └── chatbot.png
│
└── sample_pdfs/
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/yourusername/PDF-QNA-Hybrid-RAG.git

cd PDF-QNA-Hybrid-RAG
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

## ▶️ Run the Application

```bash
streamlit run App.py
```


## 🧠 How It Works

1. User uploads one or more PDF documents.
2. Text is extracted using **pdfplumber**.
3. Documents are split into overlapping chunks.
4. Embeddings are generated using **all-MiniLM-L6-v2**.
5. Chunks are stored inside a **FAISS Vector Store**.
6. User asks a question.
7. Hybrid Retrieval combines:
   - FAISS Semantic Search
   - BM25 Keyword Search
8. Retrieved chunks are passed to **Gemini 2.5 Flash**.
9. Gemini generates the final answer based only on the retrieved context.

---

## ✨ Example Workflow

```
Upload PDF
      ↓
Extract Text
      ↓
Chunk Documents
      ↓
Generate Embeddings
      ↓
Store in FAISS
      ↓
User Question
      ↓
Hybrid Retrieval
      ↓
Gemini
      ↓
Answer
```

---

## 📌 Current Limitations

- Supports text-based PDFs only.
- Scanned PDFs require OCR.
- Images, tables, and diagrams are not interpreted.
- No page-number citations in responses.
- Chat history is session-based only.
- Vector database is recreated after every application restart.

---

## 🚀 Future Improvements

- OCR support for scanned PDFs
- Vision model integration for images and diagrams
- Source citations with page numbers
- Conversation-aware retrieval
- Query rewriting
- Persistent vector database
- Multi-user authentication
- Document summarization
- Export chat history
- Support for DOCX and TXT files

---

## 🎯 Skills Demonstrated

- Retrieval-Augmented Generation (RAG)
- Hybrid Search
- Semantic Search
- Vector Databases
- Information Retrieval
- Embeddings
- Prompt Engineering
- Large Language Models
- Streamlit Development
- LangChain
- FAISS
- BM25
- Python

---

## 📚 Libraries Used

- streamlit
- langchain
- langchain-community
- langchain-google-genai
- langchain-huggingface
- sentence-transformers
- faiss-cpu
- pdfplumber
- python-dotenv

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Durvank Dalvi**

If you found this project helpful, consider giving it a ⭐ on GitHub!

---

## 🌟 Acknowledgements

- LangChain
- HuggingFace
- Google Gemini API
- Streamlit
- FAISS
