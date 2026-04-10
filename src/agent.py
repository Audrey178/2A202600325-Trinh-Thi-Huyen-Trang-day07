from __future__ import annotations

from typing import Callable

from .store import EmbeddingStore
from openai import OpenAI


class OpenAILLM:
    """
    OpenAI LLM wrapper for generating answers.
    Requires OPENAI_API_KEY environment variable to be set.
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.7) -> None:
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def __call__(self, prompt: str) -> str:
        """Generate a response using OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        return response.choices[0].message.content.strip()


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str] | None = None) -> None:
        # TODO: store references to store and llm_fn
        self.store = store
        self.llm_fn = llm_fn or OpenAILLM(model="gpt-4o-mini", temperature=0.0)

    def answer(self, question: str, top_k: int = 3) -> str:
        # TODO: retrieve chunks, build prompt, call llm_fn
        results = self.store.search(question, top_k=top_k)
        
        if not results: 
            return "I don't know based on the provided knowledge."
        
        context = "\n\n".join(f" - {record['content']}" for record in results)
        
        prompt = f"""
            You are a helpful assistant. Use ONLY the context below to answer the question.
            Context:
            {context}
            Question: {question}
            Answer:
        """
        
        response = self.llm_fn(prompt.strip()
  
)
        return response.strip()
