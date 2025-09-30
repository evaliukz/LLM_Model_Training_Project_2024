from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

# 模型初始化（运行一次）
model_path = "./mistral-lora-finetune"  # my model path

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True)
model.eval()

documents = [
    "How to configure a Docker container in Azure DevOps?",
    "Steps to set up CI/CD pipeline with GitHub Actions.",
    "How to fine-tune a transformer model using LoRA?",
    "Introduction to FAISS vector search and retrieval.",
    "Azure App Service auto-scaling configuration."
]

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embed_model.encode(documents, convert_to_numpy=True)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

def retrieve_context(query, k=3):
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, k)
    return [documents[i] for i in indices[0]]

def build_prompt(query, retrieved_docs):
    context = "\n".join(retrieved_docs)
    return f"""You are an expert assistant for internal engineering Q&A.

Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer:"""

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            top_p=0.9,
            temperature=0.7
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)
