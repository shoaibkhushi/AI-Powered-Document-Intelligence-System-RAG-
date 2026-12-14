# Project Name
## AI-Powered Document Intelligence System

# Doamin Lead
### Abdullah & Alina Irshad

# AI-Powered Document Intelligence System


A beginner-friendly Retrieval-Augmented Generation (RAG) project. Upload a PDF, extract its text, split it into chunks, create embeddings, store them in ChromaDB, retrieve relevant chunks, and answer questions.


## 1. Requirements

- Python 3.10 or 3.11 recommended
- Visual Studio Code
- Internet connection for installing packages and downloading the embedding model
- Optional Groq API key for LLM-generated answers

## 7. How the project works

1. **Document processing:** `PdfReader` extracts text from the uploaded PDF.
2. **Chunking:** `split_into_chunks()` divides long text into smaller overlapping pieces.
3. **Embeddings:** `SentenceTransformer` converts each chunk into a numerical vector.
4. **Vector database:** ChromaDB stores the vectors and text.
5. **Retrieval:** The question is converted into a vector; ChromaDB finds the most similar chunks.
6. **Generation:** If a Groq key is configured, the retrieved context and question are sent to the LLM. Otherwise, the app displays the retrieved context.

## 8. Test questions
 For example:
- What is the objective of this assignment?
- Which vector databases are recommended?
- What are the project deliverables?
- What is the submission deadline?
- What is the expected RAG workflow?

## 9. Important notes

- This starter project processes text-based PDFs. Scanned PDFs need OCR, which is not included.
- ChromaDB is currently in-memory; its index is recreated when the app restarts or a new document is processed.
- The no-key fallback is retrieval, not a generated LLM answer. Configure Groq to complete the generation part of RAG.
- Check answers against the uploaded document. The system should not invent unsupported information.

## 10. GitHub submission

Before pushing:
```bash
git init
git add .
git commit -m "Build AI document intelligence RAG app"
```