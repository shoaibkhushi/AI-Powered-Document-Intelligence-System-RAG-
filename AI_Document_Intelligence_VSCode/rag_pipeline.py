import io
import os
import uuid

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# A small, freely available sentence-transformer model.
# The first run downloads the model and may take a few minutes.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def extract_pdf_text(pdf_bytes):
    """Read text from every page of the uploaded PDF."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages_text.append(page_text)
    full_text = "\n".join(pages_text)
    if not full_text.strip():
        raise ValueError("No selectable text found. This may be a scanned/image-only PDF.")
    return full_text


def split_into_chunks(text, chunk_size=1000, overlap=150):
    """Split text into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index(pdf_bytes):
    """Extract, chunk, embed and store the PDF in ChromaDB."""
    text = extract_pdf_text(pdf_bytes)
    chunks = split_into_chunks(text)

    model = get_embedding_model()
    embeddings = model.encode(chunks).tolist()

    # In-memory database: it resets when the app/server restarts.
    client = chromadb.Client()
    collection_name = "documents_" + uuid.uuid4().hex[:12]
    collection = client.create_collection(name=collection_name)

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )
    return collection, len(chunks)


def answer_question(collection, question):
    """Retrieve relevant chunks and answer with Groq if an API key exists."""
    model = get_embedding_model()
    question_embedding = model.encode([question]).tolist()[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )
    sources = results["documents"][0] if results["documents"] else []
    if not sources:
        return "I could not find relevant information in the uploaded document.", []

    context = "\n\n".join(sources)

    # Optional LLM connection. Add GROQ_API_KEY to your .env file.
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer using only the supplied document context. "
                            "If the answer is not in the context, say you could not find it. "
                            "Do not make up facts."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"
                    }
                ],
                temperature=0.2
            )
            return response.choices[0].message.content, sources
        except Exception as exc:
            return (
                "The document search worked, but the LLM request failed. "
                f"Check your Groq API key/internet connection. Details: {exc}\n\n"
                "Retrieved context:\n" + context,
                sources
            )

    # Fallback when no API key is configured: show retrieved context.
    return (
        "No GROQ_API_KEY is configured, so the app is showing the most relevant "
        "text found in your document instead of an LLM-generated answer:\n\n" + context,
        sources
    )
