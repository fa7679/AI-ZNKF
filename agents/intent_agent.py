"""
意图识别 Agent
负责判断用户咨询类型并提取关键实体
"""

from typing import Dict, List, Optional
from pydantic import BaseModel
from config import INTENT_LABELS, SYSTEM_PROMPTS, AGENT_CONFIG


class IntentResult(BaseModel):
    """意图识别结果"""
    intent: str
    confidence: float
    entities: Dict[str, str]
    reasoning: str


class IntentAgent:
    """意图识别 Agent"""

    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.prompt = SYSTEM_PROMPTS["intent"]
        self.config = AGENT_CONFIG["intent_agent"]
        self.labels = INTENT_LABELS

    async def recognize(self, user_input: str) -> IntentResult:
        """
        识别用户意图

        Args:
            user_input: 用户输入文本

        Returns:
            IntentResult: 意图识别结果
        """
        prompt = f"""{self.prompt}

请分析以下用户问题，判断其咨询类型：

用户问题：{user_input}

可选类型：{', '.join(self.labels)}

请以 JSON 格式返回结果，包含：
- intent: 咨询类型
- confidence: 置信度 (0-1)
- entities: 提取的关键实体（如订单号、产品名等）
- reasoning: 推理过程简述
"""
        response = await self.llm_client.chat(prompt)
        # 解析响应并返回 IntentResult
        # 这里简化处理，实际应该解析 JSON
        return IntentResult(
            intent=response.get("intent", "其他"),
            confidence=response.get("confidence", 0.5),
            entities=response.get("entities", {}),
            reasoning=response.get("reasoning", "")
        )

    async def batch_recognize(self, inputs: List[str]) -> List[IntentResult]:
        """批量识别意图"""
        return [await self.recognize(inp) for inp in inputs]