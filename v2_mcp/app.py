from fastapi import FastAPI
from pydantic import BaseModel
import os

from mcp.orchestrator import MCPOrchestrator

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

# 加载示例文档
with open("docs/example_documents.txt", "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

# GPT-4 API Key 从环境变量读取，避免硬编码
gpt4_api_key = os.getenv("OPENAI_API_KEY", None)

mcp = MCPOrchestrator(documents, gpt4_api_key)

@app.post("/ask")
def ask(req: QueryRequest):
    answer = mcp.answer(req.query)
    return {"answer": answer}
