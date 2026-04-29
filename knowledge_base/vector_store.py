"""
向量数据库模块
支持 ChromaDB 向量存储
"""

from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
from config import CHROMA_DB_PATH, EMBEDDING_MODEL


class VectorStore:
    """向量数据库封装"""

    def __init__(self, collection_name: str = "knowledge_base"):
        self.client = chromadb.Client(Settings(
            persist_directory=CHROMA_DB_PATH,
            anonymized_telemetry=False
        ))
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    async def add_documents(
        self, documents: List[Dict], embeddings: Optional[List[List[float]]] = None
    ):
        """
        添加文档到知识库

        Args:
            documents: 文档列表，每个文档包含 id, content, metadata
            embeddings: 文档对应的向量（如果不提供则使用默认 embedding）
        """
        ids = [doc["id"] for doc in documents]
        contents = [doc["content"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]

        self.collection.add(
            ids=ids,
            documents=contents,
            metadatas=metadatas,
            embeddings=embeddings
        )

    async def similarity_search(
        self, query: str, top_k: int = 5, threshold: float = 0.7
    ) -> List[Dict]:
        """
        语义相似度检索

        Args:
            query: 查询文本
            top_k: 返回数量
            threshold: 相似度阈值

        Returns:
            检索结果列表
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )

        docs = []
        for i in range(len(results["documents"][0])):
            doc = {
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]  # 转换为相似度
            }
            docs.append(doc)

        return [d for d in docs if d["score"] >= threshold]

    async def keyword_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        关键词检索（基于 Where 过滤）

        实际应用中可结合 BM25 或 ElasticSearch 实现
        """
        # 简单的关键词匹配（示例）
        all_docs = self.collection.get()

        keyword_results = []
        query_keywords = query.split()

        for i, doc in enumerate(all_docs["documents"]):
            score = sum(1 for kw in query_keywords if kw in doc)
            if score > 0:
                keyword_results.append({
                    "id": all_docs["ids"][i],
                    "content": doc,
                    "metadata": all_docs["metadatas"][i] if all_docs["metadatas"] else {},
                    "score": score / len(query_keywords)
                })

        # 按分数排序
        keyword_results.sort(key=lambda x: x["score"], reverse=True)

        return keyword_results[:top_k]

    async def delete_document(self, doc_id: str):
        """删除文档"""
        self.collection.delete(ids=[doc_id])

    async def update_document(self, doc_id: str, content: str, metadata: Dict = None):
        """更新文档"""
        self.collection.update(
            ids=[doc_id],
            documents=[content],
            metadatas=[metadata] if metadata else None
        )

    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()