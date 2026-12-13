
import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client_gemini = genai.Client(api_key=api_key)

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection("college_docs")
except Exception:
    pass

collection = client.create_collection("college_docs")


# Load documents
def load_documents(folder):
    documents = []

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        if filename.endswith((".txt", ".md")):
            with open(path, "r", encoding="utf-8") as file:
                documents.append((file.read(), filename))

        elif filename.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
            documents.append((text, filename))

    return documents


# Split text into chunks
def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Generate Gemini embeddings
def generate_embedding(text):
    response = client_gemini.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    return response.embeddings[0].values


# Process and store documents
def ingest_documents():
    documents = load_documents("documents")

    ids = []
    texts = []
    metadatas = []
    embeddings = []

    for text, filename in documents:
        chunks = split_text(text)

        for index, chunk in enumerate(chunks):
            ids.append(f"{filename}_{index}")
            texts.append(chunk)
            metadatas.append({"source": filename})

            embeddings.append(generate_embedding(chunk))

    if not texts:
        print("No documents found!")
        return

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully processed {len(texts)} chunks!")


if __name__ == "__main__":
    ingest_documents()
