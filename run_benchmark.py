import os
from pathlib import Path
from dotenv import load_dotenv

from src.models import Document
from src.chunking import CustomChunker, RecursiveChunker
from src.store import EmbeddingStore
from src.agent import KnowledgeBaseAgent
from src.embeddings import _mock_embed, OpenAIEmbedder

SAMPLE_FILES = [
    "data/luat_dat_dai.md",
    "data/luat_doanh_nghiep_2020.md",
    "data/thue_tncn.md",
]

QUERIES = [
    "Người đại diện theo pháp luật của công ty cổ phần có thể là ai?",
    "Nhà nước thu hồi đất vì mục đích quốc phòng trong trường hợp nào?",
    "Những khoản thu nhập nào được miễn thuế TNCN?",
    "Cổ đông nhỏ cần sở hữu bao nhiêu phần trăm để đề cử vào HĐQT?",
    "Các hình thức giao đất của Nhà nước là gì?"
]

def load_documents_from_files(file_paths: list[str]) -> list[Document]:
    allowed_extensions = {".md", ".txt"}
    documents: list[Document] = []
    for raw_path in file_paths:
        path = Path(raw_path)
        if path.suffix.lower() not in allowed_extensions or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        documents.append(
            Document(id=path.stem, content=content, metadata={"source": str(path)})
        )
    return documents

def run_benchmark():
    docs = load_documents_from_files(SAMPLE_FILES)
    print(f"Loaded {len(docs)} documents.")

    # Sử dụng CustomChunker hoặc RecursiveChunker tùy thuộc chiến lược của bạn
    chunker = CustomChunker() 
    chunks = []
    
    for doc in docs:
        doc_chunks = chunker.chunk(doc.content)
        for i, text_chunk in enumerate(doc_chunks):
            chunks.append(Document(
                id=f"{doc.id}_chunk_{i}",
                content=text_chunk,
                metadata=doc.metadata
            ))
            
    print(f"Created {len(chunks)} chunks using {chunker.__class__.__name__}")
    
    load_dotenv(override=False)
    provider = os.getenv("EMBEDDING_PROVIDER_ENV", "mock").strip().lower()
    
    print("Using OpenAIEmbedder...")
    embedder = OpenAIEmbedder(model_name="text-embedding-3-small")
  
        
    store = EmbeddingStore(collection_name="benchmark_store", embedding_fn=embedder)
    store.add_documents(chunks)
    
    agent = KnowledgeBaseAgent(store)
    
    print("\n" + "="*80)
    print(" BENCHMARK QUERIES TEST ".center(80, "="))
    print("="*80)
    
    for i, query in enumerate(QUERIES, 1):
        print(f"\n[Query {i}]: {query}")
        print("-" * 40)
        
        # Lấy top 1 chunk để đo score
        results = store.search(query, top_k=3)
        if results:
            top_chunk = results[0]
            print(f"  -> Top-1 Score : {top_chunk['score']:.4f}")
            print(f"  -> Top-1 Chunk : {top_chunk['content'][:150].replace(chr(10), ' ')}...")
            print(f"  -> Nguồn tài liệu: {top_chunk['metadata'].get('source', 'Unknown')}")
        else:
            print("  -> Top-1 Score : None")
        
        # Sinh câu trả lời từ Agent
        try:
            answer = agent.answer(query, top_k=3)
            print(f"  -> Agent Answer: {answer}")
        except Exception as e:
            print(f"  -> Agent Error : {e}")

if __name__ == "__main__":
    run_benchmark()
