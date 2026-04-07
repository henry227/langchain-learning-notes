# 03-Chains

> 更新日期：2026-03-26

## 什么是 Chain？

Chain = 把多个组件**串起来**工作。像流水线一样，前一个输出作为后一个输入。

---

## LLMChain（最基础）

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

llm = ChatOpenAI(model="gpt-4")
prompt = PromptTemplate.from_template("{product}的优点是什么？")

chain = LLMChain(llm=llm, prompt=prompt)
result = chain.invoke({"product": "iPhone"})
print(result["text"])
```

---

## SequentialChain（顺序执行）

```python
from langchain.chains import SequentialChain

# 第一个chain输出作为第二个的输入
chain = SequentialChain(
    chains=[chain1, chain2],
    input_variables=["input"],
    output_variables=["final_output"]
)
```

---

## RouterChain（路由选择）

根据输入内容，动态选择不同的处理路径：

```python
from langchain.chains import RouterChain
from langchain.prompts import PromptTemplate

# 定义多个子chain
router = RouterChain(
    from_chains=sub_chains,
    default_chain=default_chain
)
```

---

## 面试考点

1. **Chain 的本质是什么？**
   - Runnable 对象的组合
   - 数据沿着链流动，每一步处理后传递给下一步

2. **什么时候用 SequentialChain？**
   - 任务有明确顺序，每步依赖前一步输出

---

## 下一步

- [04-Agents](./04-Agents.md) - 智能体