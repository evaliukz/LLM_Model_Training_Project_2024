#我的 retriever 微服务，收到请求后重新 embedding + 写入 FAISS
from fastapi import FastAPI
import retriever_utils  # 你自己写的代码

app = FastAPI()

@app.post("/rebuild-index")
def rebuild_index():
    retriever_utils.update_vector_store_from_blob()
    return {"status": "ok"}
