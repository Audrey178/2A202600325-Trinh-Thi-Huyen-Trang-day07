from src.chunking import CustomChunker
from pathlib import Path
chunker = CustomChunker()
for d in ["data/luat_dat_dai.md", "data/luat_doanh_nghiep_2020.md", "data/thue_tncn.md"]:
    text = Path(d).read_text()
    chunks = chunker.chunk(text)
    if chunks:
        print(f"{d}: max chunk = {max(len(c) for c in chunks)} chars")
