
from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask_question

app = FastAPI(title="RAG Chatbot API")


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG Chatbot is running!"}


@app.post("/ask")
def ask(request: QuestionRequest):
    return ask_question(request.question)
