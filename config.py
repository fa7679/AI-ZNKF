"""
AI-ZNKF 智能问答系统配置文件
"""

import os
from typing import Dict, List

# OpenAI API 配置
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# 向量数据库配置
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./knowledge_base/chroma_db")
EMBEDDING_MODEL = "text-embedding-3-small"

# Agent 配置
AGENT_CONFIG: Dict[str, any] = {
    "intent_agent": {
        "max_retries": 3,
        "timeout": 30,
    },
    "retrieval_agent": {
        "top_k": 5,
        "similarity_threshold": 0.7,
    },
    "generation_agent": {
        "temperature": 0.7,
        "max_tokens": 1000,
    },
    "quality_agent": {
        "enable_review": True,
        "strict_mode": False,
    },
}

# 意图分类标签
INTENT_LABELS: List[str] = [
    "售前咨询",
    "售后服务",
    "投诉建议",
    "技术支持",
    "账单咨询",
    "退货退款",
    "其他",
]

# 敏感词过滤
SENSITIVE_WORDS: List[str] = [
    "政治敏感词1",
    "政治敏感词2",
    # 根据实际需求添加
]

# 系统提示词
SYSTEM_PROMPTS: Dict[str, str] = {
    "intent": "你是一个专业的客服意图识别助手，请根据用户的问题判断其咨询类型。",
    "retrieval": "你是一个知识库检索助手，请根据用户问题从知识库中检索相关内容。",
    "generation": "你是一个专业的客服回答生成助手，请根据检索到的知识生成准确、友好的回答。",
    "quality": "你是一个质量审核助手，请检查回答是否符合安全、合规要求。",
}