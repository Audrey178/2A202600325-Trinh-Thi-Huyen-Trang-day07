from typing import List
from pathlib import Path
import re
import os
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from src.models import Document



def load_and_split_pdf(pdf_path: str, parent_retriver=True) -> List[Document]:
    chunk_size = int(os.getenv("chunk_size", "500"))
    chunk_overlap = int(os.getenv("chunk_overlap", "50"))

    try:
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        # ✅ tránh NoneType crash
        if pages is None or len(pages) == 0:
            print(f"[WARNING] Empty or unreadable PDF: {pdf_path}")
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            separators=[
                "\nChương [IVXLCDM]+\n",
                "\nĐiều \d+\.",
                "\n\n",
                "\n",
                " ",
                ""
            ],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=True
        )

        chunks = text_splitter.split_documents(pages)

        total_chunks = []

        for idx, chunk in enumerate(chunks):
            content = chunk.page_content.strip()

            # Skip chunk rỗng
            if len(content) < 30:
                continue

            # Skip chunk nối giữa 2 page
            if (
                idx < len(chunks) - 1
                and len(content) < chunk_overlap
            ):
                next_page = chunks[idx + 1].metadata.get("page", 0)
                current_page = chunk.metadata.get("page", 0)

                if current_page + 1 == next_page:
                    continue

            source = chunk.metadata.get("source", str(pdf_path))
            page = chunk.metadata.get("page", 0)

            chunk_id = f"{source}:{page}:{idx}"

            total_chunks.append(
                Document(
                    id=chunk_id,
                    content=content,
                    metadata={**chunk.metadata, "id": chunk_id}
                )
            )

        print(f"{pdf_path}: {len(chunks)} → {len(total_chunks)} chunks")

        return total_chunks

    except Exception as e:
        print(f"[ERROR] {pdf_path}: {e}")
        return []