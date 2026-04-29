"""
答案生成 Agent
负责根据检索到的知识生成符合企业风格的回复
"""

from typing import Dict, List, Optional
from pydantic import BaseModel
from config import SYSTEM_PROMPTS, AGENT_CONFIG


class GenerationResult(BaseModel):
    """生成结果"""
    answer: str
    source_docs: List[int]
    confidence: float
    needs_human_review: bool


class GenerationAgent:
    """答案生成 Agent"""

    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.prompt = SYSTEM_PROMPTS["generation"]
        self.config = AGENT_CONFIG["generation_agent"]

    async def generate(
        self,
        user_input: str,
        retrieval_result,
        intent: Optional[str] = None
    ) -> GenerationResult:
        """
        生成回答

        Args:
            user_input: 用户原始问题
            retrieval_result: 检索结果
            intent: 意图类型

        Returns:
            GenerationResult: 生成的回答
        """
        # 构建上下文
        context = self._build_context(retrieval_result)

        prompt = f"""{self.prompt}

用户问题：{user_input}
{'意图类型：' + intent if intent else ''}

参考知识：
{context}

请根据参考知识生成回答。如果知识库中没有相关信息，请明确告知用户，并建议转人工服务。

请以 JSON 格式返回，包含：
- answer: 回答内容
- source_docs: 参考的文档索引列表
- confidence: 回答置信度 (0-1)
- needs_human_review: 是否需要人工审核
"""
        response = await self.llm_client.chat(prompt)

        return GenerationResult(
            answer=response.get("answer", "抱歉，我暂时无法回答这个问题。"),
            source_docs=response.get("source_docs", []),
            confidence=response.get("confidence", 0.5),
            needs_human_review=response.get("needs_human_review", False)
        )

    def _build_context(self, retrieval_result) -> str:
        """构建检索上下文"""
        docs = retrieval_result.docs
        scores = retrieval_result.scores

        context_parts = []
        for i, (doc, score) in enumerate(zip(docs, scores)):
            context_parts.append(
                f"[文档{i+1}](相关性: {score:.2f}):\n{doc.get('content', '')}"
            )

        return "\n\n".join(context_parts)

    async def generate_with_cot(
        self, user_input: str, retrieval_result, intent: Optional[str] = None
    ) -> GenerationResult:
        """使用思维链（Chain of Thought）生成回答"""
        # 1. 分析问题
        analysis = await self._analyze_question(user_input, intent)

        # 2. 规划回答结构
        plan = await self._plan_answer(analysis, retrieval_result)

        # 3. 生成回答
        answer = await self._execute_generation(plan, retrieval_result)

        # 4. 检查是否需要人工
        needs_review = answer.confidence < 0.7 or plan.requires_human_intervention

        return GenerationResult(
            answer=answer.answer,
            source_docs=answer.source_docs,
            confidence=answer.confidence,
            needs_human_review=needs_review
        )

    async def _analyze_question(self, user_input: str, intent: Optional[str]) -> Dict:
        """分析问题"""
        prompt = f"分析以下问题，提取关键信息和可能的复杂性：\n{user_input}"
        return await self.llm_client.chat(prompt)

    async def _plan_answer(self, analysis: Dict, retrieval_result) -> Dict:
        """规划回答结构"""
        prompt = f"基于问题分析，制定回答策略：\n{analysis}"
        return await self.llm_client.chat(prompt)

    async def _execute_generation(self, plan: Dict, retrieval_result) -> GenerationResult:
        """执行生成"""
        return await self.generate(
            plan.get("original_question", ""),
            retrieval_result,
            plan.get("intent")
        )