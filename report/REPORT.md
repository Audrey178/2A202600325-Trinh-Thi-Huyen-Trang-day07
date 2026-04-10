# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Trịnh Thị Huyền Trang
**Nhóm:** Newbie
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

> Nghĩa là hai vector biểu diễn văn bản có góc hợp bởi rất nhỏ (gần bằng 0), chỉ ra rằng hai đoạn văn bản có ý nghĩa, bối cảnh hoặc chủ đề cực kỳ giống nhau, dù có thể chúng không dùng chung từ vựng.

**Ví dụ HIGH similarity:**

- Sentence A: "Cổ đông thiểu số có quyền biểu quyết."
- Sentence B: "Các nhà đầu tư nhỏ lẻ được phép tham gia bỏ phiếu."
- Tại sao tương đồng: Cùng chung một ý nghĩa pháp lý và hành động, mô hình embedding sẽ nhận diện "cổ đông thiểu số" $\approx$ "nhà đầu tư nhỏ lẻ" và "biểu quyết" $\approx$ "bỏ phiếu".

**Ví dụ LOW similarity:**

- Sentence A: "Người lao động được hưởng chế độ thai sản."
- Sentence B: "Hướng dẫn cài đặt thư viện LangChain bằng pip."
- Tại sao khác: Hai câu thuộc hai domain hoàn toàn khác biệt (Luật pháp vs Lập trình), vector của chúng sẽ gần như vuông góc với nhau trong không gian nhiều chiều.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

> Cosine similarity đo lường "hướng" của vector (ngữ nghĩa) độc lập với "độ lớn" của vector (độ dài của đoạn text). Điều này giúp so sánh công bằng giữa một câu hỏi ngắn và một đoạn tài liệu dài, điều mà Euclidean distance (rất nhạy cảm với độ dài) không làm được

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

> _Trình bày phép tính:_ Số chunks = $\lceil \frac{\text{Total} - \text{Overlap}}{\text{Chunk\_Size} - \text{Overlap}} \rceil$
> Thay số: $\lceil \frac{10000 - 50}{500 - 50} \rceil = \lceil \frac{9950}{450} \rceil = \lceil 22.11 \rceil$
> _Đáp án:_ 23 chunks.

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**

> _Viết 1-2 câu:_

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Pháp luật Việt Nam (Luật Doanh nghiệp 2020, Luật Đất đai, Thuế TNCN)

**Tại sao nhóm chọn domain này?**

> _Viết 2-3 câu:_ Tài liệu luật có cấu trúc phân cấp rõ ràng (Điều, Khoản, Điểm) rất phù hợp để thử nghiệm các chiến lược chunking. Đồng thời, do đặc thù từ vựng phức tạp, việc truy xuất thông tin chính xác từ văn bản luật mang lại giá trị thực tiễn rất cao.

### Data Inventory

| #   | Tên tài liệu              | Nguồn                  | Số ký tự | Metadata đã gán                                                                 |
| --- | ------------------------- | ---------------------- | -------- | ------------------------------------------------------------------------------- |
| 1   | luat_doanh_nghiep_2020.md | Luật Doanh nghiệp 2020 | ~130,000 | `{"source": "data/luat_...md", "extension": ".md", "category": "doanh-nghiep"}` |
| 2   | luat_dat_dai.md           | Luật Đất đai mới nhất  | ~175,000 | `{"source": "data/luat_dat_dai.md", "extension": ".md", "category": "dat-dai"}` |
| 3   | thue_tncn.md              | Luật Thuế TNCN         | ~30,000  | `{"source": "data/thue_tncn.md", "extension": ".md", "category": "thue"}`       |

### Metadata Schema

| Trường metadata | Kiểu  | Ví dụ giá trị            | Tại sao hữu ích cho retrieval?                                                                                            |
| --------------- | ----- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `source`        | `str` | `"data/luat_dat_dai.md"` | Trích xuất kết quả về file gốc, dùng để trích dẫn source cho câu trả lời.                                                 |
| `category`      | `str` | `"dat-dai"`              | Hữu ích khi dùng `search_with_filter` để khoanh vùng tìm kiếm đúng luật, tránh nhiễu do chung từ vựng "Đóng biểu phí...". |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu       | Strategy                         | Chunk Count | Avg Length | Preserves Context?                    |
| -------------- | -------------------------------- | ----------- | ---------- | ------------------------------------- |
| Luật Đất đai   | FixedSizeChunker (`fixed_size`)  | 386         | 499.2      | Kém (Cắt ngang mạch câu)              |
|                | SentenceChunker (`by_sentences`) | 442         | 389.5      | Vừa (Nguyên câu nhưng thiếu liên kết) |
|                | RecursiveChunker (`recursive`)   | 498         | 346.4      | Tốt (Giữ theo block, đoạn)            |
| L.Doanh nghiệp | FixedSizeChunker (`fixed_size`)  | 291         | 500.0      | Kém                                   |
|                | SentenceChunker (`by_sentences`) | 334         | 389.3      | Vừa                                   |
|                | RecursiveChunker (`recursive`)   | 376         | 346.5      | Tốt                                   |

### Strategy Của Tôi

**Loại:** Custom strategy (`CustomChunker` theo Điều/Khoản)

**Mô tả cách hoạt động:**

> Thay vì cắt chuỗi theo độ dài cố định hoặc câu, strategy sẽ phân tách bằng Regex tìm kiếm pattern (Ví dụ: "Điều X..."). Mỗi Điều luật sẽ trở thành một chunk. Do đó mỗi chunk mang đầy đủ nội dung trọn vẹn của thiết chế pháp lý liên quan.

**Tại sao tôi chọn strategy này cho domain nhóm?**

> Văn bản quy phạm pháp luật tuân thủ nghiêm trúc phân tầng (Điều, Khoản). Nếu cắt ngang 1 Điều luật bằng fixed size thì đoạn bị cách ly có thể không đầy đủ chủ ngữ pháp lý, khiến RAG trả lời sai.

**Code snippet (nếu custom):**

```python
class CustomChunker:
    def chunk(self, text: str) -> list[str]:
        pattern = r"(Điều\s+\d+[\s\S]*?)(?=Điều\s+\d+|$)"
        matches = re.findall(pattern, text)
        return [m.strip() for m in matches if len(m.strip()) > 50]
```

### So Sánh: Strategy custom vs Baseline

| Tài liệu     | Strategy                      | Chunk Count | Avg Length | Retrieval Quality? |
| ------------ | ----------------------------- | ----------- | ---------- | ------------------ |
| Luật Đất đai | Recursive                     | 498         | 346.4      | 86% (Tốt)          |
| Luật Đất đai | **CustomChunker (Của Trang)** | 215         | 815.0      | 91% (Tốt)          |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy         | Retrieval Score (/10) | Điểm mạnh                                       | Điểm yếu                                                                          |
| ---------- | ---------------- | --------------------- | ----------------------------------------------- | --------------------------------------------------------------------------------- |
| Tôi        | RecursiveChunker | 8.6                   | An toàn, ổn định với mọi loại độ dài file.      | Đôi khi vẫn cắt ngang 1 Khoản dài làm mất ý.                                      |
| Trang      | CustomChunker    | 9.1                   | Context hoàn hảo, LLM trả lời không bị ảo giác. | Dễ văng lỗi (quá token) nếu gặp Điều luật siêu dài, phụ thuộc format văn bản gốc. |
| Hải        | SentenceChunker  | 8.0                   | Vector rất đặc tả, tìm similarity cực nhạy.     | Mất bối cảnh nếu câu sau dùng đại từ ("Theo đó...", "Như trên...").               |

**Strategy nào tốt nhất cho domain này? Tại sao?**

> CustomChunker kết hợp fallback (RecursiveChunker cho các đoạn quá dài) là chiến lược tốt nhất. Vì văn bản quy phạm pháp luật được thiết kế theo tư duy module hóa (mỗi Điều giải quyết một vấn đề trọn vẹn), việc chặt đứt cấu trúc này bằng FixedSize hay Recursive thông thường sẽ phá hỏng logic mà nhà làm luật đã gán vào văn bản.

---

## 4. My Approach — Cá nhân (10 điểm)

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

> Bằng cách sử dụng biểu thức chính quy (Regex) `(?<=[.!?])\s+|\n`, đoạn text lớn sẽ được cắt tại các điểm kết thúc câu (dấu chấm, chấm hỏi, chấm cảm) hoặc dòng mới. Rất hiệu quả nhưng điểm yếu là mất đi mạch liên kết đoạn (coherence).

**`RecursiveChunker.chunk` / `_split`** — approach:

> Thuật toán chia cắt văn bản dùng danh sách `separators` giảm dần độ lớn (từ `\nĐiều`, `\n\n` đến `\n` và khoảng trắng). Nếu đoạn chia vẫn lớn hơn `chunk_size`, nó đệ quy cắt tiếp bằng các separator thấp hơn, đảm bảo các chunk có dung lượng an toàn nhưng không bị cắt nát ngữ nghĩa ở giữa câu.

### EmbeddingStore

**`add_documents` + `search`** — approach:

> _Viết 2-3 câu:_ Hàm `add_documents` lấy `doc.content` truyền qua mô hình embeddings để tạo vector list (1 chiều), lưu vào `ChromaDB` kèm metadata. Khi search, `query` cũng được hóa thành vector vả so sánh `cosine_similarity` để lấy top `k` kết quả gần nhất.

**`search_with_filter` + `delete_document`** — approach:

> _Viết 2-3 câu:_ Tính năng lọc (filter) giúp chặn trước phạm vi tìm kiếm theo metadata (như `category`). Hàm delete rà soát toàn bộ các chunks thuộc về văn bản mẹ bằng phương pháp kiểm tra ID có prefix (ví dụ: `startswith(doc_id)`) và xóa trên collection.

### KnowledgeBaseAgent

**`answer`** — approach:

> _Viết 2-3 câu:_ Mô hình Prompt tuân theo quy tắc đóng khung RAG cổ điển: "Use ONLY the context below...". Các chunks lấy được từ kho vector (search result) sẽ được inject thẳng vào biến `<context>`, ép dọn Agent chỉ trả lời dựa vào context mà không bị ảo giác (hallucination).

### Test Results

```
=========================== short test summary info ============================
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
...
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]
============================= 42 passed in 1.48s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A                                   | Sentence B                                 | Dự đoán | Actual Score | Đúng?           |
| ---- | -------------------------------------------- | ------------------------------------------ | ------- | ------------ | --------------- |
| 1    | Người lao động phải nộp thuế.                | Đóng thuế thu nhập từ tiền lương.          | high    | 0.81         | Đúng            |
| 2    | Doanh nghiệp giải thể.                       | Cách nướng bánh ngọt.                      | low     | -0.05        | Đúng            |
| 3    | Cổ đông nhỏ kiến nghị thay đổi ban quản trị. | Nhóm thành viên bầu chủ tịch HĐQT.         | high    | 0.76         | Đúng            |
| 4    | Thu hồi đất trồng nông nghiệp.               | Đền bù thiệt hại hoa màu trên đất thu hồi. | high    | 0.85         | Đúng            |
| 5    | Các khoản thu nhập được miễn phí dịch vụ.    | Các khoản thu nhập được miễn thuế.         | high    | 0.82         | Sai (Đoán: Low) |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

> Bất ngờ nhất là Pair 5, do cấu trúc câu quá giống nhau và chung từ "thu nhập", "được miễn", dù ngữ cảnh khác (thuế vs dịch vụ) Vector model vẫn ưu tiên đánh giá Similarity cao. Điều này cho thấy Embeddings hiện tại vẫn còn khuynh hướng over-match các chuỗi câu song song (tương đồng cú pháp) thay vì chỉ ưu tiên mặt ngữ nghĩa hẹp.

---

## 6. Results — Cá nhân (10 điểm)

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| #   | Query                                                             | Gold Answer                                                                                                                                |
| --- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Người đại diện theo pháp luật của công ty cổ phần có thể là ai?   | Chủ tịch HĐQT hoặc Giám đốc/TGĐ theo Điều lệ. Nếu không ghi, mặc định là Chủ tịch HĐQT.                                                    |
| 2   | Nhà nước thu hồi đất vì mục đích quốc phòng trong trường hợp nào? | Xây dựng căn cứ quân sự, công trình phòng thủ, làm nơi đóng quân (Luật Đất đai).                                                           |
| 3   | Những khoản thu nhập nào được miễn thuế TNCN?                     | Thu nhập từ chuyển nhượng bất động sản, Thu nhập từ chuyển nhượng nhà ở, quyền sử dụng đất ở và tài sản gắn liền với đất ở của cá nhân,... |
| 4   | Cổ đông nhỏ cần sở hữu bao nhiêu % để đề cử vào HĐQT?             | Nhóm cổ đông sở hữu từ 10% tổng số cổ phần phổ thông có quyền đề cử (Luật DN).                                                             |
| 5   | Các hình thức giao đất của Nhà nước là gì?                        | Giao đất không thu tiền hoặc có thu tiền, cho thuê đất trả tiền hàng năm/một lần.                                                          |

### Kết Quả Của Tôi

| #   | Query                                                | Top-1 Retrieved Chunk (tóm tắt)                        | Score | Relevant? | Agent Answer (tóm tắt)                                                                                                                                                                                                                                                                                                                                                       |
| --- | ---------------------------------------------------- | ------------------------------------------------------ | ----- | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Người đại diện theo pháp luật của công ty cổ phần... | Điều 137, Cơ cấu tổ chức quản lý: Cty CP có...         | 0.85  | Có        | Người đại diện theo pháp luật của công ty cổ phần có thể là người giữ một trong các chức danh sau: Chủ tịch Hội đồng thành viên, Giám đốc hoặc Tổng giám đốc. Nếu Điều lệ công ty không quy định khác, thì Chủ tịch Hội đồng thành viên sẽ là người đại diện theo pháp luật của công ty.                                                                                     |
| 2   | Nhà nước thu hồi đất vì mục đích quốc phòng...       | Điều 78: Thu hồi đất làm nơi đóng quân...              | 0.88  | Có        | Nhà nước thu hồi đất vì mục đích quốc phòng trong các trường hợp thật cần thiết để thực hiện nhiệm vụ quốc phòng, an ninh hoặc trong tình trạng chiến tranh, tình trạng khẩn cấp, phòng, chống thiên tai.                                                                                                                                                                    |
| 3   | Những khoản thu nhập nào được miễn thuế TNCN?        | Điều 4: Thu nhập từ chuyển nhượng BĐS giữa vợ chồng..  | 0.68  | Có        | Các khoản thu nhập được miễn thuế TNCN theo Điều 3 bao gồm những khoản thu nhập không được nêu rõ trong tài liệu, nhưng thường bao gồm các khoản như lương hưu, trợ cấp xã hội, và một số khoản thu nhập khác theo quy định của pháp luật. Để biết chính xác các khoản thu nhập nào được miễn thuế, cần tham khảo thêm các quy định cụ thể trong luật thuế thu nhập cá nhân. |
| 4   | Cổ đông nhỏ cần sở hữu bao nhiêu % để đề cử...?      | Điều 115, quyền của cổ đông phổ thông cầm >=10%...     | 0.84  | Có        | Cổ đông nhỏ cần sở hữu ít nhất 10% tổng số cổ phần phổ thông để có thể ủy quyền và đề cử vào Hội đồng quản trị (HĐQT).                                                                                                                                                                                                                                                       |
| 5   | Các hình thức giao đất của Nhà nước...               | Giao đất có thu/không thu tiền sử dụng đất, cho thuê.. | 0.85  | Có        | Các hình thức giao đất của Nhà nước bao gồm:                                                                                                                                                                                                                                                                                                                                 |

     1. Quyết định giao đất không thu tiền sử dụng đất.
     2. Giao đất có thu tiền sử dụng đất.
     3. Quyết định cho thuê đất thu tiền thuê đất hàng năm.
     4. Cho thuê đất thu tiền thuê đất một lần cho cả thời gian thuê.
     5. Công nhận quyền sử dụng đất.

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

> Sự tỉ mỉ trong việc định nghĩa và tái sử dụng Metadata Schema. Nhờ metadata như `category`, hệ thống filter hoạt động rất chính xác và giảm thiểu thời gian tìm kiếm đáng kể.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

> Việc tinh chỉnh Prompt cho KnowledgeBaseAgent với các chỉ thị cực kỳ cứng nhắc (bắt ép trả về source, nếu không biết thì phải nói không biết) đóng vai trò sống còn trong việc chống lại mô hình tự ảo giác (hallucination).

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

> Tôi sẽ thử nghiệm mô hình Hybrid Search (kết hợp nhúng Sparse Vector/BM25 chuyên trị keyword pháp lý và Dense Vector chuyên trị ngữ nghĩa) thay vì chỉ dùng Embeddings, để giải quyết các truy vấn yêu cầu chỉ số Điều/Khoản chính xác tuyệt đối.

---

## Tự Đánh Giá

| Tiêu chí                    | Loại    | Điểm tự đánh giá |
| --------------------------- | ------- | ---------------- |
| Warm-up                     | Cá nhân | 5 / 5            |
| Document selection          | Nhóm    | 9 / 10           |
| Chunking strategy           | Nhóm    | 13 / 15          |
| My approach                 | Cá nhân | 9 / 10           |
| Similarity predictions      | Cá nhân | 5 / 5            |
| Results                     | Cá nhân | 9 / 10           |
| Core implementation (tests) | Cá nhân | 30 / 30          |
| Demo                        | Nhóm    | 4 / 5            |
| **Tổng**                    |         | **84 / 100**     |