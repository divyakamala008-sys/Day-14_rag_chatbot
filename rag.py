
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini
genai_client = genai.Client(api_key=api_key)

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("college_docs")


# Generate question embedding
def generate_embedding(text):
    response = genai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


# Ask question
def ask_question(question):

    question_embedding = generate_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    documents = results["documents"][0]
    sources = results["metadatas"][0]

    if not documents:
        return {
            "answer": "Not found",
            "sources": []
        }

    context = "\n".join(documents)

    prompt = f"""
    Answer using only the context below.
    If the answer is unavailable, reply exactly: Not found.

    Context:
    {context}

    Question: {question}
    """

    response = genai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": list(set(item["source"] for item in sources))
    }
