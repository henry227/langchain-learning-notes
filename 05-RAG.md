# 05-RAG

> 更新日期：2026-03-26

## 什么是 RAG？

**RAG = 检索增强生成 (Retrieval Augmented Generation)**

让 LLM 能够回答"私域知识"（你的文档、公司资料等）

---

## RAG 工作流程

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  文档加载   │ →  │  向量存储   │ →  │   检索     │
└─────────────┘    └─────────────┘    └─────────────┘
                                            ↓
                    ┌─────────────┐    ┌─────────────┐
                    │  合并上下文 │ →  │  LLM 生成   │
                    └─────────────┘    └─────────────┘
```

---

## 1. 文档加载

```python
from langchain_community.document_loaders import TextLoader, PyPDFLoader

# 文本
loader = TextLoader("file.txt")
docs = loader.load()

# PDF
loader = PyPDFLoader("file.pdf")
docs = loader.load()
```

---

## 2. 文本分块

```python
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)
```

---

## 3. 向量存储

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
```

---

## 4. 检索

```python
retriever = vectorstore.as_retriever()
relevant_docs = retriever.invoke("问题是什么？")
```

---

## 5. 生成答案

```python
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

prompt = PromptTemplate.from_template(
    "根据以下资料回答问题：\n{context}\n问题：{question}"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

result = qa_chain.invoke({"query": "问题是什么？"})
```

---

## 面试考点

1. **RAG 解决了什么问题？**
   - LLM 不知道私有知识
   - 无需微调模型就能让 LLM 读私域文档

2. **为什么要分块 (Chunk)？**
   - 控制上下文长度
   - 提高检索精度

3. **向量数据库有哪些？**
   - Chroma、FAISS、Milvus、Pinecone、Weaviate

---

## 下一步

- [06-面试题汇总](./06-面试题汇总.md) - 面试准备