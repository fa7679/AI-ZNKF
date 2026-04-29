"""
AI-ZNKF 智能问答系统主程序
支持多 Agent 协作、长链推理和知识库检索
"""

import asyncio
import sys
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from config import OPENAI_API_KEY
from agents import IntentAgent, RetrievalAgent, GenerationAgent, QualityAgent
from knowledge_base.vector_store import VectorStore


console = Console()


class LLMClient:
    """LLM 客户端封装（示例 OpenAI 接口）"""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.model = model
        self.client = None  # 实际应用中初始化 OpenAI 客户端

    async def chat(self, prompt: str, **kwargs) -> dict:
        """
        调用 LLM 生成响应

        实际应用中需要接入真实的 LLM API
        这里返回模拟数据用于演示
        """
        # 示例：根据 prompt 内容返回模拟结果
        if "intent" in prompt.lower():
            return {
                "intent": "售后服务",
                "confidence": 0.92,
                "entities": {"产品名": "无线耳机", "订单号": "ORD20240115"},
                "reasoning": "用户询问产品使用问题，属于售后服务类别"
            }
        elif "retrieval" in prompt.lower() or "文档" in prompt:
            return ["2", "0", "1"]  # 返回文档索引
        elif "sanitize" in prompt.lower() or "修复" in prompt:
            return {"sanitized_answer": ""}
        else:
            return {
                "answer": "您好，关于您咨询的产品问题，我们建议您：\n1. 检查设备是否正常开机\n2. 确认蓝牙连接是否稳定\n3. 如仍有问题，可联系客服热线：400-xxx-xxxx",
                "source_docs": [0, 2],
                "confidence": 0.85,
                "needs_human_review": False
            }


class QA_system:
    """智能问答系统"""

    def __init__(self, llm_client: LLMClient, vector_store: VectorStore):
        self.llm_client = llm_client
        self.vector_store = vector_store

        # 初始化各 Agent
        self.intent_agent = IntentAgent(llm_client)
        self.retrieval_agent = RetrievalAgent(vector_store, llm_client)
        self.generation_agent = GenerationAgent(llm_client)
        self.quality_agent = QualityAgent(llm_client)

    async def process(self, user_input: str) -> dict:
        """
        处理用户问题

        流程：意图识别 → 知识检索 → 答案生成 → 质量审核
        """
        steps = {}

        console.print("\n[bold cyan]🔄 开始处理问题...[/bold cyan]\n")

        # 1. 意图识别
        console.print("[yellow]📌 步骤 1/4：意图识别[/yellow]")
        intent_result = await self.intent_agent.recognize(user_input)
        steps["intent"] = intent_result
        console.print(f"   识别结果：{intent_result.intent} (置信度: {intent_result.confidence:.2f})")

        # 2. 知识检索
        console.print("\n[yellow]📌 步骤 2/4：知识检索[/yellow]")
        retrieval_result = await self.retrieval_agent.retrieve(user_input, intent_result.intent)
        steps["retrieval"] = retrieval_result
        console.print(f"   检索到 {len(retrieval_result.docs)} 条相关知识")

        # 3. 答案生成
        console.print("\n[yellow]📌 步骤 3/4：答案生成[/yellow]")
        generation_result = await self.generation_agent.generate(
            user_input, retrieval_result, intent_result.intent
        )
        steps["generation"] = generation_result
        console.print(f"   生成回答 (置信度: {generation_result.confidence:.2f})")

        # 4. 质量审核
        console.print("\n[yellow]📌 步骤 4/4：质量审核[/yellow]")
        quality_result = await self.quality_agent.review(
            generation_result.answer, user_input, generation_result.source_docs
        )
        steps["quality"] = quality_result

        if quality_result.passed:
            console.print("[green]   ✅ 审核通过[/green]")
        else:
            console.print(f"[red]   ⚠️ 发现 {len(quality_result.issues)} 个问题[/red]")
            if quality_result.sanitized_answer:
                console.print("[yellow]   已自动修复问题[/yellow]")

        # 返回最终结果
        final_answer = quality_result.sanitized_answer or generation_result.answer

        return {
            "answer": final_answer,
            "intent": intent_result.intent,
            "confidence": generation_result.confidence,
            "needs_human_review": generation_result.needs_human_review or not quality_result.passed,
            "steps": steps
        }

    async def batch_process(self, user_inputs: list[str]) -> list[dict]:
        """批量处理问题"""
        return [await self.process(inp) for inp in user_inputs]


async def demo():
    """演示模式"""
    console.print(Panel.fit(
        "[bold magenta]AI-ZNKF 智能问答系统[/bold magenta]\n"
        "基于大语言模型的多 Agent 协作问答系统",
        border_style="cyan"
    ))

    # 初始化（实际应用中接入真实 API）
    llm_client = LLMClient(api_key=OPENAI_API_KEY)
    vector_store = VectorStore()

    # 创建问答系统
    qa_system = QA_system(llm_client, vector_store)

    # 示例问题
    sample_questions = [
        "我购买的无线耳机有杂音怎么办？",
        "你们的退货政策是怎样的？",
        "如何重置密码？"
    ]

    console.print("\n[bold]📝 演示问题：[/bold]\n")
    for i, q in enumerate(sample_questions, 1):
        console.print(f"  {i}. {q}")

    console.print("\n[bold cyan]🚀 开始演示...[/bold cyan]\n")

    for question in sample_questions:
        console.print(Panel(f"[bold]问题：[/bold] {question}", border_style="blue"))
        result = await qa_system.process(question)

        console.print(Panel(
            Markdown(f"**回答：**\n{result['answer']}"),
            title="✅ 结果",
            border_style="green"
        ))
        console.print()


async def interactive():
    """交互模式"""
    console.print(Panel.fit(
        "[bold magenta]AI-ZNKF 智能问答系统 - 交互模式[/bold magenta]",
        border_style="cyan"
    ))

    llm_client = LLMClient(api_key=OPENAI_API_KEY)
    vector_store = VectorStore()
    qa_system = QA_system(llm_client, vector_store)

    console.print("\n[dim]输入 'quit' 或 'exit' 退出程序[/dim]\n")

    while True:
        try:
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, lambda: console.input("[bold green]>[/bold green] ")
            )

            if user_input.lower() in ["quit", "exit", "q"]:
                console.print("[yellow]感谢使用，再见！[/yellow]")
                break

            if not user_input.strip():
                continue

            result = await qa_system.process(user_input)

            console.print(Panel(
                Markdown(f"**回答：**\n{result['answer']}"),
                title="✅ 结果",
                border_style="green"
            ))

            if result["needs_human_review"]:
                console.print("[yellow]⚠️ 此问题可能需要人工客服介入[/yellow]")

        except KeyboardInterrupt:
            console.print("\n[yellow]已退出交互模式[/yellow]")
            break
        except Exception as e:
            console.print(f"[red]错误：{e}[/red]")


def main():
    """主入口"""
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        asyncio.run(demo())
    else:
        asyncio.run(interactive())


if __name__ == "__main__":
    main()