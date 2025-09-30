from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import retrieve_context, build_prompt, generate_answer

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask(req: QueryRequest):
    query = req.query
    retrieved = retrieve_context(query)
    prompt = build_prompt(query, retrieved)
    answer = generate_answer(prompt)
    return {"answer": answer}
