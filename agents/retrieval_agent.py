"""
知识检索 Agent
负责从知识库中检索相关内容
"""

from typing import List, Dict, Optional
from pydantic import BaseModel
from config import SYSTEM_PROMPTS, AGENT_CONFIG


class RetrievalResult(BaseModel):
    """检索结果"""
    docs: List[Dict[str, any]]
    scores: List[float]
    reasoning: str


class RetrievalAgent:
    """知识检索 Agent - 支持语义检索与关键词混合检索"""

    def __init__(self, vector_store, llm_client):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.prompt = SYSTEM_PROMPTS["retrieval"]
        self.config = AGENT_CONFIG["retrieval_agent"]

    async def retrieve(self, query: str, intent: Optional[str] = None) -> RetrievalResult:
        """
        检索相关知识

        Args:
            query: 用户查询
            intent: 意图类型（用于过滤）

        Returns:
            RetrievalResult: 检索结果
        """
        top_k = self.config["top_k"]
        threshold = self.config["similarity_threshold"]

        # 1. 语义检索
        semantic_results = await self.vector_store.similarity_search(
            query, top_k=top_k * 2
        )

        # 2. 关键词检索（补充）
        keyword_results = await self.vector_store.keyword_search(query, top_k=top_k)

        # 3. 合并结果并重排序
        merged = self._merge_results(semantic_results, keyword_results)
        filtered = [r for r in merged if r["score"] >= threshold][:top_k]

        return RetrievalResult(
            docs=[r["doc"] for r in filtered],
            scores=[r["score"] for r in filtered],
            reasoning=f"检索到 {len(filtered)} 条相关知识"
        )

    def _merge_results(
        self, semantic: List[Dict], keyword: List[Dict]
    ) -> List[Dict]:
        """合并语义检索和关键词检索结果"""
        doc_ids = set()
        merged = []

        for r in semantic + keyword:
            doc_id = r.get("id", id(r["doc"]))
            if doc_id not in doc_ids:
                doc_ids.add(doc_id)
                merged.append(r)
            else:
                # 已存在，更新分数
                for m in merged:
                    if m.get("id") == doc_id:
                        m["score"] = max(m["score"], r["score"])
                        break

        return sorted(merged, key=lambda x: x["score"], reverse=True)

    async def retrieve_with_rerank(
        self, query: str, intent: Optional[str] = None
    ) -> RetrievalResult:
        """使用 LLM 重排序的检索"""
        results = await self.retrieve(query, intent)

        # 使用 LLM 对结果进行重排序
        docs_text = "\n".join([f"[{i}] {d['content']}" for i, d in enumerate(results.docs)])

        rerank_prompt = f"""根据用户问题，对以下文档进行相关性排序：

用户问题：{query}

文档列表：
{docs_text}

请返回排序后的文档索引（如 [2,0,1]），只返回索引列表。
"""
        response = await self.llm_client.chat(rerank_prompt)
        indices = self._parse_indices(response)

        reranked_docs = [results.docs[i] for i in indices if i < len(results.docs)]
        reranked_scores = [results.scores[i] for i in indices if i < len(results.scores)]

        return RetrievalResult(
            docs=reranked_docs,
            scores=reranked_scores,
            reasoning="经过 LLM 重排序"
        )