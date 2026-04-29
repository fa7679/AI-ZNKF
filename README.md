# AI-ZNKF - 智能问答 Agent 系统

基于大语言模型的智能客服系统，支持多 Agent 协作、长链推理和知识库检索。

## 功能特性

- 🤖 **意图识别**：精准判断用户咨询类型（售前/售后/投诉等）
- 📚 **知识检索**：语义检索 + 关键词混合检索
- ✍️ **答案生成**：基于知识库生成符合企业风格的回复
- ✅ **质量审核**：安全、合规性检查，敏感信息过滤

## 项目结构

```
AI-ZNKF/
├── agents/               # Agent 模块
│   ├── __init__.py
│   ├── intent_agent.py   # 意图识别 Agent
│   ├── retrieval_agent.py # 知识检索 Agent
│   ├── generation_agent.py # 答案生成 Agent
│   └── quality_agent.py  # 质量审核 Agent
├── knowledge_base/        # 知识库
├── config.py             # 配置
├── main.py               # 主程序
└── requirements.txt      # 依赖
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python main.py
```

## Agent 协作流程

```
用户输入 → 意图识别 → 知识检索 → 答案生成 → 质量审核 → 用户响应
```

## MIT License