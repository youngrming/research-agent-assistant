
import chromadb
from sentence_transformers import SentenceTransformer

from app.rag.pdf_parser import parse_pdf
from app.rag.chunker import split_documents


MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# 1. 读取并切分论文
documents = parse_pdf("data/papers/paper.pdf")
chunks = split_documents(
    documents,
    chunk_size=500,
    overlap=100,
)

print(f"生成 Chunk 数量: {len(chunks)}")

if not chunks:
    raise RuntimeError("没有可用于索引的文本")

# 2. 加载向量模型
print("正在加载 Embedding 模型...")
model = SentenceTransformer(MODEL_NAME, device="cpu")

# 3. 创建持久化向量数据库
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="research_papers_demo",
    embedding_function=None,
)

# 4. 分批生成向量并入库
batch_size = 16

for start in range(0, len(chunks), batch_size):
    batch = chunks[start:start + batch_size]
    texts = [c["text"] for c in batch]

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False,
    ).tolist()

    collection.upsert(
        ids=[c["chunk_id"] for c in batch],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {
                "source": c["source"],
                "page": c["page"],
                "start_char": c["start_char"],
            }
            for c in batch
        ],
    )

print(f"数据库向量数量: {collection.count()}")

# 5. 输入科研问题
question = "What are the temperature and strain sensitivities of the proposed sensor?"

query_vector = model.encode(
    question,
    normalize_embeddings=True,
).tolist()

# 6. 搜索最相关的三个 Chunk
results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(8, collection.count()),
    include=["documents", "metadatas", "distances"],
)

# 7. 输出检索结果
for i, (text, meta, distance) in enumerate(
    zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ),
    start=1,
):
    print(f"\n===== Top {i} =====")
    print(f"来源: {meta['source']}")
    print(f"页码: {meta['page']}")
    print(f"距离: {distance:.4f}")
    print(f"内容: \n{text}")
