from __future__ import annotations

import math
import re

from .models import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        # TODO: split into sentences, group into chunks
        if not text:
            return []
        
        sentences = re.split(r'(?<=[.!?])\s+|\n', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            chunk=" ".join(sentences[i: i + self.max_sentences_per_chunk])
            if chunk:
                chunks.append(chunk)
        return chunks



class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

     [
        "\nChương [IVXLCDM]+\n",
        "\nĐiều \d+\.",
        "\n\n",
        "\n",
        " ",
        ""
    ]

    Default separator priority:
        
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        # TODO: implement recursive splitting strategy
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        # TODO: recursive helper used by RecursiveChunker.chunk
        if len(current_text) <= self.chunk_size:
            return [current_text]
        
        if not remaining_separators:
            return [current_text[i:i+self.chunk_size] for i in range(0, len(current_text), self.chunk_size)]
        
        sep = remaining_separators[0]
        if sep == "":
            return [current_text[i:i+self.chunk_size] for i in range(0, len(current_text), self.chunk_size)]
        
        parts = current_text.split(sep)

        chunks: list[str] = []
        current_chunk = ""

        for part in parts:
            if current_chunk: 
                candidate = current_chunk + sep + part
            else:
                candidate = part
            
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.extend(self._split(current_chunk, remaining_separators[1:]))
                current_chunk = part    
        
        if current_chunk:
            chunks.extend(self._split(current_chunk, remaining_separators[1:]))
        
        return chunks
                
class SemanticChunker:
    def __init__(self):
        self.text_splitter = SemanticChunker(OpenAIEmbeddings())
    
    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        return self.text_splitter.split_text(text)
          

def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    # TODO: implement cosine similarity formula
    dot = _dot(vec_a, vec_b)
    
    norm_a = math.sqrt(_dot(vec_a, vec_a))
    norm_b = math.sqrt(_dot(vec_b, vec_b))
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return dot / (norm_a * norm_b)


class ChunkingStrategyComparator:
    """Compare different chunking strategies on a set of documents."""

    def __init__(self) -> None:
        self.documents: list[Document] = []
        self.fixed_chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        self.sentence_chunker = SentenceChunker()
        self.recursive_chunker = RecursiveChunker()

    def add_document(self, doc: Document) -> None:
        """Add a document to compare."""
        self.documents.append(doc)

    def compare(self, text: str, chunk_size: int = 500) -> dict:
        """
        Compare all three chunking strategies on provided text.
        
        Args:
            text: Text to chunk and compare
            chunk_size: Target size for chunking strategies
        
        Returns:
            dict with keys for each strategy containing 'count', 'avg_length', and 'chunks'
        """
        if not text or not text.strip():
            return {
                'fixed_size': {'count': 0, 'avg_length': 0, 'chunks': []},
                'by_sentences': {'count': 0, 'avg_length': 0, 'chunks': []},
                'recursive': {'count': 0, 'avg_length': 0, 'chunks': []}
            }
        
        results = {}
        
        # Fixed-size chunker
        fixed_chunker = FixedSizeChunker(chunk_size=chunk_size, overlap=50)
        fixed_chunks = fixed_chunker.chunk(text)
        fixed_avg = sum(len(c) for c in fixed_chunks) / len(fixed_chunks) if fixed_chunks else 0
        results['fixed_size'] = {
            'count': len(fixed_chunks),
            'avg_length': fixed_avg,
            'chunks': fixed_chunks
        }
        
        # Sentence-based chunker
        sentence_chunker = SentenceChunker(max_sentences_per_chunk=3)
        sentence_chunks = sentence_chunker.chunk(text)
        sentence_avg = sum(len(c) for c in sentence_chunks) / len(sentence_chunks) if sentence_chunks else 0
        results['by_sentences'] = {
            'count': len(sentence_chunks),
            'avg_length': sentence_avg,
            'chunks': sentence_chunks
        }
        
        # Recursive chunker
        recursive_chunker = RecursiveChunker(chunk_size=chunk_size)
        recursive_chunks = recursive_chunker.chunk(text)
        recursive_avg = sum(len(c) for c in recursive_chunks) / len(recursive_chunks) if recursive_chunks else 0
        results['recursive'] = {
            'count': len(recursive_chunks),
            'avg_length': recursive_avg,
            'chunks': recursive_chunks
        }
        
        return results
    

import re

class CustomChunker:
    """
    Chunk by legal structure (Điều, Khoản).

    Design rationale:
    - Legal documents are structured hierarchically
    - Each "Điều" is a self-contained semantic unit
    - Improves retrieval accuracy and coherence
    """
    
    def __init__(self, max_chars: int = 4000):
        self.max_chars = max_chars

    def chunk(self, text: str) -> list[str]:
        # Split by "Điều X"

        chunks = RecursiveChunker(chunk_size=self.max_chars).chunk(text)

        return chunks

