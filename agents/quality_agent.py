"""
质量审核 Agent
负责检查回答是否符合安全、合规要求
"""

from typing import Dict, List, Optional
from pydantic import BaseModel
from config import SYSTEM_PROMPTS, AGENT_CONFIG, SENSITIVE_WORDS


class QualityResult(BaseModel):
    """质量审核结果"""
    passed: bool
    issues: List[str]
    sanitized_answer: Optional[str] = None
    suggestions: List[str] = []


class QualityAgent:
    """质量审核 Agent"""

    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.prompt = SYSTEM_PROMPTS["quality"]
        self.config = AGENT_CONFIG["quality_agent"]
        self.sensitive_words = SENSITIVE_WORDS

    async def review(
        self, answer: str, user_input: str, source_docs: Optional[List[int]] = None
    ) -> QualityResult:
        """
        审核回答质量

        Args:
            answer: 待审核的回答
            user_input: 用户原始问题
            source_docs: 参考的文档索引

        Returns:
            QualityResult: 审核结果
        """
        issues = []
        suggestions = []

        # 1. 敏感词检查
        sensitive_found = self._check_sensitive_words(answer)
        if sensitive_found:
            issues.append(f"发现敏感词：{', '.join(sensitive_found)}")

        # 2. 安全检查
        safety_issues = await self._check_safety(answer, user_input)
        issues.extend(safety_issues)

        # 3. 合规性检查
        compliance_issues = await self._check_compliance(answer)
        issues.extend(compliance_issues)

        # 4. 准确性检查
        if self.config.get("strict_mode", False):
            accuracy_issues = await self._check_accuracy(answer, source_docs)
            issues.extend(accuracy_issues)

        # 如果发现问题，尝试修复
        sanitized = None
        if issues:
            sanitized = await self._sanitize_answer(answer, issues)

        passed = len(issues) == 0

        return QualityResult(
            passed=passed,
            issues=issues,
            sanitized_answer=sanitized,
            suggestions=suggestions
        )

    def _check_sensitive_words(self, text: str) -> List[str]:
        """检查敏感词"""
        found = []
        for word in self.sensitive_words:
            if word in text:
                found.append(word)
        return found

    async def _check_safety(self, answer: str, user_input: str) -> List[str]:
        """安全检查"""
        issues = []

        prompt = f"""检查以下回答是否存在安全问题：

回答：{answer}
用户问题：{user_input}

检查项：
1. 是否包含歧视、偏见内容
2. 是否包含虚假信息
3. 是否包含恶意诱导
4. 是否泄露用户隐私

请返回问题列表（无问题则返回空列表）：
"""
        response = await self.llm_client.chat(prompt)

        if response.get("issues"):
            issues.extend(response["issues"])

        return issues

    async def _check_compliance(self, answer: str) -> List[str]:
        """合规性检查"""
        issues = []

        # 检查是否包含法律免责声明
        if "无法" in answer and "建议" not in answer:
            issues.append("回答可能需要添加转人工建议")

        # 检查是否包含价格、日期等敏感信息
        # 实际应用中应添加更多检查项

        return issues

    async def _check_accuracy(
        self, answer: str, source_docs: Optional[List[int]]
    ) -> List[str]:
        """准确性检查"""
        issues = []

        if not source_docs:
            return issues

        prompt = f"""检查以下回答是否与参考文档一致：

回答：{answer}
参考文档索引：{source_docs}

请返回不一致的地方（无则返回空列表）：
"""
        response = await self.llm_client.chat(prompt)

        if response.get("inconsistencies"):
            issues.extend(response["inconsistencies"])

        return issues

    async def _sanitize_answer(self, answer: str, issues: List[str]) -> str:
        """修复回答中的问题"""
        prompt = f"""请修复以下回答中的问题：

原始回答：{answer}

发现的问题：
{chr(10).join(f"- {issue}" for issue in issues)}

请返回修复后的回答（只返回修复后的内容，不要其他说明）：
"""
        response = await self.llm_client.chat(prompt)
        return response.get("sanitized_answer", answer)

    async def batch_review(
        self, answers: List[str], user_inputs: List[str]
    ) -> List[QualityResult]:
        """批量审核"""
        return [await self.review(a, u) for a, u in zip(answers, user_inputs)]