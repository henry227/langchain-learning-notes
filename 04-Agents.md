# 04-Agents

> 更新日期：2026-03-26

## 什么是 Agent？

**Agent = 能自主决策的 LLM**，它会根据用户输入决定：
1. 是否需要调用工具
2. 调用哪个工具
3. 如何处理工具返回的结果

---

## Agent 工作流程

```
用户输入 → LLM 思考 → [需要工具?] → 是 → 调用工具 → 返回结果 → LLM 再思考 → 最终回答
                                    ↓ 否
                               直接回答
```

---

## Tool（工具）

Agent 可以调用的外部能力：

```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"{city} 晴，20°C"

@tool  
def search_web(query: str) -> str:
    """搜索网页"""
    return "搜索结果..."
```

---

## create_react_agent（推荐写法）

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(model="gpt-4")
tools = [get_weather, search_web]

agent = create_react_agent(llm, tools)
result = agent.invoke({
    "messages": [("user", "北京天气怎么样?")]
})
```

---

## Agent 类型

| 类型 | 特点 |
|------|------|
| **ReAct** | 推理 + 行动（推荐） |
| **OpenAI Functions** | 函数调用 |
| **Plan-and-Execute** | 先计划再执行 |

---

## 面试考点

1. **Agent 和 Chain 的区别？**
   - Chain：固定流程
   - Agent：动态决策

2. **ReAct 模式是什么？**
   - Reasoning + Acting
   - 思考 → 行动 → 观察 → 再思考...

---

## 下一步

- [05-RAG](./05-RAG.md) - 检索增强

---

### 补充：Tool Calling 的更多细节

LangChain v0.3+ 推荐写法：

```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# 定义工具
@tool
def calculate(expression: str) -> str:
    """数学计算"""
    return str(eval(expression))

# 创建 Agent
agent = create_react_agent(llm, [calculate])
result = agent.invoke({"messages": [("user", "123*456是多少")]})
```

**关键点：**
- 工具函数必须带 @tool 装饰器
- docstring 就是工具描述（LLM 会看到）
- create_react_agent 是官方推荐写法

---

## 📚 资料来源

- [LangChain 官方文档](https://python.langchain.com/docs/introduction/)