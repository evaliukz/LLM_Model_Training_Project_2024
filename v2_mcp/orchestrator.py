from .retriever import Retriever
from .generator import Generator
from .fallback import GPT4Fallback

class MCPOrchestrator:
    def __init__(self, documents, gpt4_api_key=None):
        self.retriever = Retriever(documents)
        self.generator = Generator()
        self.fallback = GPT4Fallback(gpt4_api_key) if gpt4_api_key else None

    def build_prompt(self, query, retrieved_docs):
        context = "\n".join(retrieved_docs)
        return f"""You are an expert assistant for internal engineering Q&A.

Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer:"""

    def answer(self, query):
        retrieved_docs = self.retriever.retrieve(query)
        prompt = self.build_prompt(query, retrieved_docs)
        try:
            answer = self.generator.generate_answer(prompt)
            # 你可以加逻辑判断answer质量，不行就用fallback
            if len(answer.strip()) == 0 and self.fallback:
                raise Exception("Empty answer, fallback to GPT-4")
            return answer
        except Exception as e:
            if self.fallback:
                fallback_prompt = f"Use your expert knowledge to answer this engineering question:\n\n{query}"
                return self.fallback.generate(fallback_prompt)
            else:
                return "Sorry, failed to generate an answer."
