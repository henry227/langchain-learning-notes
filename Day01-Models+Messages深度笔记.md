# Day 1: Models + Messages（深度学习）

> 更新日期：2026-03-30
> 学习时长：2-3小时

---

## 📌 学习目标

1. 理解 LangChain 中 Models 的核心概念
2. 掌握消息角色（System/Human/AI/Tool）的使用
3. 熟练使用 `init_chat_model` 初始化模型
4. 理解 invoke/batch/stream 三种调用方式

---

## 1. Models 核心概念

### 1.1 什么是 Models？

Models 是 LangChain 的**推理引擎**，它们负责：
- 解释和生成文本
- 理解对话历史
- 做出决策（对于 Agent）
- 调用外部工具

> **Models are the reasoning engine of agents. They drive the agent's decision-making process, determining which tools to call, how to interpret results, and when to provide a final answer.**

### 1.2 LangChain 支持的模型类型

| 类型 | 说明 | 示例 |
|------|------|------|
| **Chat Models** | 对话模型，输入输出都是消息 | GPT-4、Claude、Gemini |
| **LLMs** | 文本补全模型，输入字符串输出字符串 | text-davinci-003 |
| **Embedding Models** | 文本向量化 | text-embedding-3-large |
| **Multimodal** | 多模态模型 | 处理图像、音频、视频 |

### 1.3 模型能力

现代模型不仅能做文本生成，还支持：

- 🔧 **Tool Calling** - 调用外部工具（数据库查询、API调用）
- 📋 **Structured Output** - 返回结构化数据（Pydantic、JSON）
- 🖼️ **Multimodality** - 处理图像、音频、视频
- 🧠 **Reasoning** - 多步推理能力

---

## 2. 模型初始化详解

### 2.1 init_chat_model（推荐方式）

LangChain 官方推荐的初始化方式，一行代码切换不同 provider：

```python
from langchain.chat_models import init_chat_model

# OpenAI
model = init_chat_model("gpt-5.2")

# Anthropic
model = init_chat_model("claude-sonnet-4-6")

# Google Gemini
model = init_chat_model("google_genai:gemini-2.5-flash-lite")

# Azure OpenAI
model = init_chat_model(
    "azure_openai:gpt-5.2",
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"]
)
```

### 2.2 环境变量配置

```python
import os

# OpenAI
os.environ["OPENAI_API_KEY"] = "sk-..."

# Anthropic
os.environ["ANTHROPIC_API_KEY"] = "sk-..."

# Google
os.environ["GOOGLE_API_KEY"] = "..."

# HuggingFace
os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_..."
```

### 2.3 模型参数详解

```python
model = init_chat_model(
    "claude-sonnet-4-6",
    temperature=0.7,      # 控制随机性：0=确定，1=创意
    timeout=30,           # 超时时间（秒）
    max_tokens=1000,     # 最大输出 token 数
    max_retries=6,        # 失败重试次数（网络不稳定时可设为10-15）
)
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `temperature` | 随机性控制，0=确定性，1=创意 | 0.7 |
| `timeout` | 请求超时（秒） | 30 |
| `max_tokens` | 最大输出 token 数 | 1000 |
| `max_retries` | 失败重试次数 | 6 |

### 2.4 直接使用 Chat Model 类

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# OpenAI
model = ChatOpenAI(model="gpt-5.2")

# Anthropic
model = ChatAnthropic(model="claude-sonnet-4-6")
```

---

## 3. Messages（消息系统）

### 3.1 消息角色详解

LangChain 定义了 5 种消息类型：

| 角色 | 说明 | 使用场景 |
|------|------|----------|
| `SystemMessage` | 系统指令 | 设置 AI 行为角色 |
| `HumanMessage` | 用户消息 | 用户输入 |
| `AIMessage` | AI 回复 | 模型输出 |
| `ToolMessage` | 工具返回 | Agent 调用工具后的结果 |
| `AIMessageChunk` | 流式输出块 | stream 模式下的增量输出 |

### 3.2 消息使用示例

```python
from langchain.messages import HumanMessage, AIMessage, SystemMessage

# 单消息调用
response = model.invoke("你好，介绍一下自己")

# 多消息对话（带历史）
conversation = [
    SystemMessage("你是一个Python老师，擅长用通俗易懂的语言教学"),
    HumanMessage("什么是变量？"),
    AIMessage("变量就像一个盒子，你可以给它起名字，然后在里面放东西。"),
    HumanMessage("那列表呢？")
]

response = model.invoke(conversation)
```

### 3.3 字典格式的消息

```python
conversation = [
    {"role": "system", "content": "你是一个helpful助手"},
    {"role": "user", "content": "今天天气怎么样？"},
    {"role": "assistant", "content": "抱歉，我不清楚你所在的位置。"},
    {"role": "user", "content": "我在北京"}
]

response = model.invoke(conversation)
```

---

## 4. 模型调用方式

### 4.1 Invoke（基本调用）

最常用的调用方式：

```python
# 单消息
response = model.invoke("为什么鹦鹉会说话？")

# 多消息（对话历史）
conversation = [
    HumanMessage("Translate: I love programming"),
    AIMessage("J'adore la programmation"),
    HumanMessage("Translate: I love building applications")
]
response = model.invoke(conversation)

# 查看响应
print(response.content)  # 获取文本内容
```

### 4.2 Stream（流式输出）

实时显示输出，边生成边打印：

```python
for chunk in model.stream("写一首关于春天的诗"):
    print(chunk.content, end="|", flush=True)
```

**流式输出块累加：**

```python
full = None
for chunk in model.stream("解释量子计算"):
    full = chunk if full is None else full + chunk
    print(chunk.content, end="", flush=True)

# 最终合并
print(full.content_blocks)
```

### 4.3 Batch（批量调用）

并行处理多个请求：

```python
responses = model.batch([
    "解释什么是机器学习",
    "解释什么是深度学习",
    "解释什么是强化学习"
])

for response in responses:
    print(response.content)
```

---

## 5. 结构化输出（重要！）

### 5.1 为什么需要结构化输出？

普通输出是文本，需要额外解析。结构化输出直接返回 JSON/Pydantic 对象：

```python
from pydantic import BaseModel, Field
from typing import Literal

class ProductReview(BaseModel):
    rating: int | None = Field(description="产品评分 1-5", ge=1, le=5)
    sentiment: Literal["positive", "negative"] = Field(description="情感倾向")
    key_points: list[str] = Field(description="关键点，1-3个词")
```

### 5.2 自动选择策略

```python
# 当模型支持原生结构化输出时，使用 ProviderStrategy
# 当模型不支持时，使用 ToolStrategy（通过工具调用实现）

agent = create_agent(
    model="gpt-5",
    response_format=ProductReview  # 自动选择最佳策略
)
```

### 5.3 响应格式

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "分析这个评价：'很好的产品，5星！发货快但有点贵'"}]
})

# 获取结构化响应
structured = result["structured_response"]
print(structured.rating)        # 5
print(structured.sentiment)     # positive
print(structured.key_points)    # ['fast shipping', 'expensive']
```

---

## 6. 对话历史管理

### 6.1 简单对话

```python
# 模拟对话
messages = [
    SystemMessage("你是一个友好的AI助手"),
]

while True:
    user_input = input("你: ")
    if user_input.lower() == "exit":
        break
    
    messages.append(HumanMessage(user_input))
    response = model.invoke(messages)
    messages.append(response)
    
    print(f"AI: {response.content}")
```

### 6.2 带记忆的对话（后续 Day 11 会详细讲）

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.chat_memory.add_user_message("我叫小明")
memory.chat_memory.add_ai_message("你好小明！")

# 获取所有消息
history = memory.load_memory_variables({})
print(history['history'])
```

---

## 7. 实战练习

### 练习1：初始化多种模型

```python
from langchain.chat_models import init_chat_model
import os

os.environ["OPENAI_API_KEY"] = "sk-..."
os.environ["ANTHROPIC_API_KEY"] = "sk-..."

# 尝试初始化不同模型
openai_model = init_chat_model("gpt-5.2")
claude_model = init_chat_model("claude-sonnet-4-6")

# 对比输出
print("OpenAI:", openai_model.invoke("1+1等于几").content)
print("Claude:", claude_model.invoke("1+1等于几").content)
```

### 练习2：构建多轮对话

```python
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage

model = init_chat_model("gpt-5.2")

messages = [
    SystemMessage("你是一个Python编程老师，用简单的话解释概念"),
    HumanMessage("什么是函数？"),
]

response = model.invoke(messages)
print("AI:", response.content)
messages.append(response)

# 继续追问
messages.append(HumanMessage("能举个具体的例子吗？"))
response = model.invoke(messages)
print("AI:", response.content)
```

### 练习3：流式输出体验

```python
model = init_chat_model("gpt-5.2")

print("流式输出：")
for chunk in model.stream("写一个关于AI的小故事"):
    print(chunk.content, end="", flush=True)
print()
```

---

## 8. 常见问题

### Q1: invoke 和 stream 的区别？

| 方法 | 返回 | 适用场景 |
|------|------|----------|
| `invoke` | 完整响应（`AIMessage`） | 短回复、批量处理 |
| `stream` | 流式块（`AIMessageChunk`） | 长回复、实时显示 |

### Q2: 如何选择 temperature？

| 值 | 效果 | 适用场景 |
|-----|------|----------|
| 0.0 | 确定性输出 | 精确任务、代码生成 |
| 0.3 | 低随机性 | 事实问答 |
| 0.7 | 中等随机性 | 通用对话（默认） |
| 1.0 | 高随机性 | 创意写作、头脑风暴 |

### Q3: max_tokens 设置多少合适？

- 短回复：100-500
- 中等回复：500-2000
- 长回复：2000-4000
- 详细分析：4000+

---

## 9. 今日复习检查清单

- [ ] 理解 Models 是 LangChain 的推理引擎
- [ ] 掌握 `init_chat_model` 初始化方式
- [ ] 记住 5 种消息角色：System/Human/AI/Tool/AIMessageChunk
- [ ] 理解 invoke/batch/stream 三种调用方式
- [ ] 理解结构化输出的意义和用法
- [ ] 完成 3 个实战练习

---

## 📚 学习资料

1. [LangChain Models 官方文档](https://python.langchain.com/docs/concepts/chat_models/)
2. [LangChain Messages](https://python.langchain.com/docs/concepts/messages/)
3. [Structured Output Guide](https://python.langchain.com/docs/how_to/structured_output/)
4. [LangSmith Documentation](https://docs.smith.langchain.com/)

---

## 🧠 遗忘曲线复习提醒

| 时间节点 | 复习内容 |
|----------|----------|
| 20分钟后 | 快速回顾消息角色类型 |
| 1小时后 | 动手敲代码：初始化模型、invoke调用 |
| 当天晚上 | 整理笔记、完成练习1-3 |
| 次日 | 回答常见问题，检验理解 |
| 3天后 | 串联：结合 Prompt Templates 学习 |

---

## 📝 面试题重点补充（2026-03-30）

### 补充知识点：AIMessage 的真正作用

**Q: 为什么不直接问，要传历史消息？**

**A:** 让 AI 回顾对话历史，保持上下文连贯。

**关键理解：**
- `AIMessage` 不是"预设回答"
- 而是"告诉模型之前发生了什么对话"
- 模型会根据历史生成新回复，不是硬编码

```python
messages = [
    HumanMessage("你好"),
    AIMessage("你好！"),        # 模拟历史：AI之前回答过
    HumanMessage("你叫什么名字？"),
    # AI回顾后理解：用户已经打过招呼，现在是追问
]
```

**应用场景：**
| 场景 | 用途 |
|------|------|
| 聊天机器人 | 记得之前的对话 |
| 多轮问答 | 理解追问、补充 |
| 客服系统 | 记得用户问过什么 |
| 代码助手 | 记得之前改了什么 |

**一句话：** 把对话历史传进去，让 AI 知道自己"说过什么"。

---

## ⚠️ 学习弱点提醒（2026-03-30）

**问题：** 看懂代码但自己写不出来

**原因：**
- 看懂 = 被动输入（容易）
- 写代码 = 主动检索（困难）
- 信息没进入长期记忆

**解决：主动回忆法**

```
1. 看3遍代码（理解）
2. 盖住代码
3. 自己试着写
4. 打开对照
5. 写不出来的地方 = 弱点 → 重点记忆
```

**核心原则：输入10遍不如输出1遍**

---

**下一步：Day 2 - Prompt Templates**
---

## 📝 完整代码案例（必须亲手敲！）

### 案例1：模型初始化（最常用）

```python
from langchain.chat_models import init_chat_model
import os

# 设置 API Key
os.environ["OPENAI_API_KEY"] = "sk-your-key-here"

# 方式1：推荐（init_chat_model）
model = init_chat_model("gpt-5.2", temperature=0.7)

# 方式2：直接用类
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-5.2")

# 调用
response = model.invoke("你好")
print(response.content)
```

### 案例2：多消息对话

```python
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage

model = init_chat_model("gpt-5.2")

messages = [
    SystemMessage("你是一个Python老师，用简单的话解释概念"),
    HumanMessage("什么是变量？"),
    AIMessage("变量就像一个盒子，给它起个名字，里面可以放东西。"),
    HumanMessage("那列表呢？"),
]

response = model.invoke(messages)
print(response.content)
```

### 案例3：流式输出

```python
model = init_chat_model("gpt-5.2")

for chunk in model.stream("写一首关于春天的诗"):
    print(chunk.content, end="", flush=True)
print()
```

### 案例4：批量调用

```python
model = init_chat_model("gpt-5.2")

responses = model.batch([
    "解释机器学习",
    "解释深度学习",
    "解释强化学习"
])

for r in responses:
    print(f"- {r.content[:50]}...")
```

### 案例5：对话历史管理

```python
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage

model = init_chat_model("gpt-5.2")

# 简单对话循环
messages = []

while True:
    user_input = input("你: ")
    if user_input.lower() == "exit":
        break
    
    messages.append(HumanMessage(user_input))
    response = model.invoke(messages)
    messages.append(response)
    
    print(f"AI: {response.content}")
```

---

## 🎯 练习题（合上笔记做！）

**练习1：** 初始化 Claude 模型并问好
```python
# 目标：输出 "你好，我是 Claude"

# 1. 设置环境变量
os.environ["ANTHROPIC_API_KEY"] = "sk-..."

# 2. 初始化模型
model = init_chat_model("claude-sonnet-4-6")

# 3. 调用
response = model.invoke("你好")
print(response.content)
```

**练习2：** 构建多轮对话
```python
# 目标：让 AI 记住之前的对话

messages = [
    # 1. 系统消息：设定角色
    # 2. 用户问名字
    # 3. AI回答
    # 4. 用户追问年龄
    # 5. 调用并查看回复
]
```

**练习3：** 用 stream 打印长回答
```python
# 目标：边生成边打印，不等完整响应
for chunk in model.stream("介绍一下AI的历史"):
    # 打印每个chunk
```

---

## 🧠 遗忘曲线复习提醒

| 时间节点 | 复习内容 |
|----------|----------|
| **当天晚上** | 合上笔记，敲练习1-3 |
| **次日早上** | 重新敲一遍，不看书 |
| **3天后** | 敲完整案例1-5 |
| **7天后** | 综合：自己设计一个对话系统 |
| **14天后** | 面试题检验 |

---

**下一步：Day 2 - Prompt Templates**
