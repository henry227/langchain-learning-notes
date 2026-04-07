# Day 2: Prompt Templates 深度笔记

> 学习日期：2026-04-01 | 主题：提示词模板
> 复习节点：1小时后、当天晚上、3天后

---

## 📚 本章学习目标

1. 理解Prompt Templates的核心概念
2. 掌握4种模板创建方式
3. 学会Few-shot提示和变量注入
4. 掌握聊天模板和输出解析器
5. 完成3个代码案例和2道练习题

---

## 一、Prompt Templates 核心概念

### 1.1 什么是Prompt Templates？

**Prompt Templates**是LangChain中用于管理和复用提示词的核心组件。它允许你：
- 将提示词与变量分离
- 复用相同的提示结构
- 动态注入上下文
- 标准化提示格式

### 1.2 为什么需要Prompt Templates？

```python
# ❌ 不好的做法：硬编码提示词
prompt = "请总结这篇文章：" + article

# ✅ 好的做法：使用模板
from langchain_core.prompts import PromptTemplate

template = "请总结这篇文章：{article}"
prompt_template = PromptTemplate.from_template(template)
prompt = prompt_template.invoke({"article": article})
```

---

## 二、4种模板创建方式

### 2.1 方式1：from_template（最常用）

```python
from langchain_core.prompts import PromptTemplate

# 基础模板
template = "请将以下文本翻译成{target_language}：{text}"
prompt_template = PromptTemplate.from_template(template)

# 使用模板
result = prompt_template.invoke({
    "target_language": "英语",
    "text": "今天天气很好"
})
print(result.text)
# 输出：请将以下文本翻译成英语：今天天气很好
```

### 2.2 方式2：构造函数创建

```python
# 明确指定输入变量
prompt_template = PromptTemplate(
    template="请将以下文本翻译成{target_language}：{text}",
    input_variables=["target_language", "text"]
)
```

### 2.3 方式3：FewShotPromptTemplate（少样本提示）

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

# 定义示例
examples = [
    {
        "input": "我喜欢吃苹果",
        "output": "I like eating apples"
    },
    {
        "input": "今天天气很好",
        "output": "The weather is nice today"
    }
]

# 定义示例模板
example_template = """
输入：{input}
输出：{output}
"""

example_prompt = PromptTemplate.from_template(example_template)

# 创建Few-shot模板
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="请将以下中文翻译成英文：",
    suffix="输入：{user_input}\n输出：",
    input_variables=["user_input"]
)

# 使用
result = few_shot_prompt.invoke({"user_input": "你好吗"})
print(result.text)
```

### 2.4 方式4：ChatPromptTemplate（聊天模板）

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# 创建聊天模板
chat_template = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个专业的翻译助手"),
    HumanMessage(content="请将以下文本翻译成{target_language}：{text}")
])

# 使用
messages = chat_template.invoke({
    "target_language": "英语",
    "text": "今天天气很好"
})

print(messages)
# 输出：[SystemMessage, HumanMessage]
```

---

## 三、高级功能

### 3.1 变量注入和格式化

```python
# 多个变量
template = """
用户：{user_name}
问题：{question}
上下文：{context}

请根据以上信息回答问题。
"""

prompt_template = PromptTemplate.from_template(template)

# 格式化输出
formatted = prompt_template.format(
    user_name="张三",
    question="LangChain是什么？",
    context="LangChain是一个用于构建大语言模型应用的框架"
)
```

### 3.2 部分变量（Partial）

```python
from langchain_core.prompts import PromptTemplate

# 创建基础模板
template = "请将以下{source_lang}翻译成{target_language}：{text}"
prompt_template = PromptTemplate.from_template(template)

# 部分填充变量
partial_prompt = prompt_template.partial(source_lang="中文")

# 使用时只需提供剩余变量
result = partial_prompt.invoke({
    "target_language": "英语",
    "text": "你好世界"
})
```

### 3.3 模板组合

```python
from langchain_core.prompts import PromptTemplate

# 创建多个模板
intro_template = PromptTemplate.from_template("主题：{topic}")
content_template = PromptTemplate.from_template("内容：{content}")
conclusion_template = PromptTemplate.from_template("总结：{summary}")

# 组合使用
def create_article(topic, content, summary):
    intro = intro_template.invoke({"topic": topic})
    content_part = content_template.invoke({"content": content})
    conclusion = conclusion_template.invoke({"summary": summary})
    
    return f"{intro.text}\n\n{content_part.text}\n\n{conclusion.text}"
```

---

## 四、输出解析器集成

### 4.1 基础解析器

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 创建模板
template = "请用一句话总结：{text}"
prompt_template = PromptTemplate.from_template(template)

# 创建解析器
output_parser = StrOutputParser()

# 组合成链
chain = prompt_template | output_parser

# 执行
result = chain.invoke({"text": "LangChain是一个用于构建大语言模型应用的框架..."})
print(result)  # 输出：LangChain是构建LLM应用的框架
```

### 4.2 JSON输出解析

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

# 定义数据结构
class Summary(BaseModel):
    main_idea: str = Field(description="主要观点")
    key_points: list[str] = Field(description="关键点列表")
    conclusion: str = Field(description="结论")

# 创建模板
template = """
请分析以下文章：
{article}

请以JSON格式返回分析结果，包含：
1. main_idea: 主要观点
2. key_points: 关键点列表（至少3个）
3. conclusion: 结论
"""

prompt_template = PromptTemplate.from_template(template)
parser = JsonOutputParser(pydantic_object=Summary)

# 组合
chain = prompt_template | parser

# 使用
article = "LangChain是一个开源框架，用于构建基于大语言模型的应用程序..."
result = chain.invoke({"article": article})
print(result)
```

---

## 五、实战代码案例

### 案例1：智能客服模板

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 1. 创建聊天模板
customer_service_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的客服助手，公司是{company_name}，产品是{product}。"),
    ("human", "用户问题：{user_question}"),
    ("ai", "让我先了解一下情况..."),
    ("human", "具体情况：{context}"),
    ("ai", "基于以上信息，我的回答是：")
])

# 2. 创建LLM和解析器
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
parser = StrOutputParser()

# 3. 创建链
chain = customer_service_template | llm | parser

# 4. 使用
response = chain.invoke({
    "company_name": "AI科技公司",
    "product": "智能聊天机器人",
    "user_question": "我的机器人无法响应",
    "context": "机器人昨天还能正常工作，今天突然不响应了"
})

print(f"客服回答：{response}")
```

### 案例2：代码审查模板

```python
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# 创建代码审查模板
code_review_template = PromptTemplate.from_template("""
请审查以下{language}代码：

```{language}
{code}
```

审查要求：
1. 代码风格检查
2. 潜在bug识别
3. 性能优化建议
4. 安全漏洞检查

请按以下格式返回：
- 代码风格：[评分]/10，[问题列表]
- 潜在bug：[列表]
- 性能建议：[列表]
- 安全漏洞：[列表]
- 总体评价：[评价]
""")

# 创建链
llm = ChatOpenAI(temperature=0.3)
chain = code_review_template | llm

# 审查Python代码
python_code = """
def calculate_average(numbers):
    total = 0
    for num in numbers:
        total += num
    return total / len(numbers)
"""

result = chain.invoke({
    "language": "Python",
    "code": python_code
})

print(result.content)
```

### 案例3：学习笔记生成器

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

# 学习笔记示例
note_examples = [
    {
        "topic": "Python装饰器",
        "key_points": "1. 函数装饰器语法 @decorator\n2. 类装饰器\n3. 带参数的装饰器\n4. 装饰器应用场景",
        "examples": "@timer装饰器示例",
        "summary": "装饰器是Python的高级特性，用于修改函数或类的行为"
    },
    {
        "topic": "异步编程",
        "key_points": "1. async/await语法\n2. 事件循环\n3. 协程\n4. 异步IO操作",
        "examples": "异步下载文件示例",
        "summary": "异步编程提高IO密集型应用性能"
    }
]

# 示例模板
example_template = """
主题：{topic}
关键点：
{key_points}
示例：
{examples}
总结：{summary}
"""

example_prompt = PromptTemplate.from_template(example_template)

# 创建Few-shot模板
note_template = FewShotPromptTemplate(
    examples=note_examples,
    example_prompt=example_prompt,
    prefix="请根据以下学习内容生成结构化笔记：",
    suffix="学习内容：{content}\n\n请生成笔记：",
    input_variables=["content"]
)

# 使用
learning_content = "今天学习了LangChain的Prompt Templates，包括4种创建方式、变量注入、Few-shot提示等"
notes = note_template.invoke({"content": learning_content})
print(notes.text)
```

---

## 六、练习题

### 练习题1：创建天气查询模板

**任务：**
创建一个天气查询的Prompt Template，要求：
1. 包含城市名称变量
2. 包含查询日期变量（可选，默认今天）
3. 包含温度单位变量（摄氏度/华氏度）
4. 使用部分变量设置默认温度单位为"摄氏度"

**参考答案：**
```python
from langchain_core.prompts import PromptTemplate

# 你的代码写在这里
```

### 练习题2：多轮对话模板

**任务：**
创建一个支持多轮对话的ChatPromptTemplate，要求：
1. 包含系统消息（角色设定）
2. 支持对话历史（最多3轮）
3. 包含当前用户问题
4. 使用from_messages方法创建

**参考答案：**
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 你的代码写在这里
```

---

## 七、面试题重点

### Q1：Prompt Template的主要作用是什么？
**答：** 提示词模板的主要作用是：
1. **变量分离**：将静态提示文本与动态变量分离
2. **复用性**：相同的提示结构可以多次使用
3. **标准化**：确保提示格式的一致性
4. **可维护性**：集中管理提示词，便于修改

### Q2：Few-shot提示和Zero-shot提示的区别？
**答：**
- **Zero-shot**：不给示例，直接让模型完成任务
- **Few-shot**：提供少量示例，让模型学习模式后再完成任务
- **Few-shot优势**：对于复杂任务效果更好，能提供上下文和格式示例

### Q3：ChatPromptTemplate和普通PromptTemplate的区别？
**答：**
- **PromptTemplate**：生成单个字符串提示
- **ChatPromptTemplate**：生成消息列表（System/Human/AI消息），适合对话场景
- **ChatPromptTemplate优势**：更好地支持多轮对话、角色设定、消息历史

### Q4：什么是输出解析器？为什么要用？
**答：** 输出解析器用于：
1. **结构化输出**：将模型输出解析为特定格式（JSON、Pydantic模型等）
2. **数据清洗**：提取有用信息，去除无关内容
3. **错误处理**：处理模型输出不符合预期的情况
4. **下游集成**：便于将输出传递给其他组件

---

## 八、学习弱点提醒

### 🎯 针对"看懂但写不出来"的解决方案：

1. **主动回忆练习**：盖住答案，尝试自己写代码
2. **增量练习**：先写基础版本，逐步添加功能
3. **代码对比**：写完对比参考答案，分析差异
4. **解释代码**：给自己或他人解释每行代码的作用

### 📝 今日代码练习任务：
1. 完成两个练习题（先自己尝试，再看答案）
2. 修改案例代码，添加新功能
3. 创建一个自己的Prompt Template应用场景

---

## 九、复习检查清单

### 今日学习内容检查：
- [ ] 理解Prompt Templates的4种创建方式
- [ ] 掌握Few-shot提示的实现
- [ ] 学会变量注入和部分变量
- [ ] 理解输出解析器的作用
- [ ] 完成3个代码案例
- [ ] 尝试2道练习题

### 遗忘曲线复习计划：
- ✅ **1小时后**：快速回顾核心概念
- ⏳ **今晚睡前**：重新阅读笔记，尝试默写关键代码
- ⏳ **3天后**：完成练习题，检查掌握程度
- ⏳ **1周后**：综合复习Day 1-2内容

---

## 十、扩展学习资源

1. **官方文档**：
   - [Prompt Templates](https://python.langchain.com/docs/concepts/prompts/)
   - [Chat Prompt Templates](https://python.langchain.com/docs/concepts/prompts/chat_prompt_template/)

2. **优质博客**：
   - "Mastering LangChain Prompt Engineering"
   - "Advanced Prompt Templates Patterns"

3. **实战项目**：
   - 创建自己的提示词库
   - 构建模板管理系统
   - 实现动态模板生成

---

> **龙虾老师提醒**：学习Prompt Templates的关键是多实践！不要只看不写，每个例子都要亲手敲一遍。遇到问题先自己思考，再查看答案。记住：**不懂就说不知道**，诚实面对自己的知识盲区。

**下一步学习**：Day 3 - LCEL表达式（LangChain Expression Language）