# RAG 深度补充笔记（Datawhale All-in-RAG）

> 更新日期：2026-03-30
> 来源：Datawhale All-in-RAG 教程

---

## 一、RAG 核心概念（深入理解）

### 1.1 什么是 RAG？

**RAG = Retrieval-Augmented Generation（检索增强生成）**

核心思想：**解决 LLM "知其然不知其所以然" 的问题**

```
LLM 的"参数化知识"（训练时学到的）  +  外部知识库的"非参数化知识"（实时更新）
                    ↓
              RAG = 开卷考试
```

### 1.2 RAG 的双阶段架构

```
┌─────────────────────────────────────────────────────────────┐
│                      RAG 工作流程                            │
└─────────────────────────────────────────────────────────────┘

【离线阶段：索引构建】
文档 → 加载 → 切块 → 向量化 → 存入向量数据库

【在线阶段：查询】
用户问题 → 向量化 → 相似度搜索 → 获取相关文档 → 
→ 构建提示词 → LLM 生成 → 返回答案
```

---

## 二、RAG 技术演进分类

### 2.1 三个阶段

| 阶段 | 说明 | 关键特性 |
|------|------|----------|
| **Naive RAG（初级）** | 基础的线性流程 | 索引 → 检索 → 生成 |
| **Advanced RAG（高级）** | 增加检索前后优化 | 查询重写 + 结果重排 |
| **Modular RAG（模块化）** | 积木式可编排 | 动态路由 + 多路融合 |

### 2.2 技术选型路径

```
提示词工程（最简单） → RAG（中等） → 微调（最复杂）
```

| 技术 | 适用场景 |
|------|----------|
| **提示词工程** | 任务简单，模型已有相关知识 |
| **RAG** | 模型缺乏特定或实时知识 |
| **微调** | 改变模型"如何做"（行为/风格），而非"知道什么" |

### 2.3 RAG 解决的 LLM 局限

| LLM 问题 | RAG 解决方案 |
|----------|--------------|
| 静态知识局限 | 实时检索外部知识库 |
| 幻觉（Hallucination） | 基于检索内容生成，错误率降低 |
| 领域专业性不足 | 引入领域特定知识库（医疗/法律） |
| 知识过时 | 支持动态更新外部数据 |

---

## 三、稀疏向量 vs 密集向量（重要！）

### 3.1 稀疏向量（Sparse Vector）

**核心**：基于词频统计的"词袋模型"，关键词精确匹配

**代表算法**：BM25、TF-IDF

**特点**：
- 高维但绝大多数为0
- 每个维度对应一个具体词
- 可解释性强
- 关键词精确匹配好

**缺点**：无法理解语义，不认识"番茄"="西红柿"

### 3.2 密集向量（Dense Vector）

**核心**：深度学习模型学习的低维、稠密浮点数表示

**代表算法**：Word2Vec、BERT、GPT Embeddings

**特点**：
- 所有维度都有值
- 捕捉语义/概念
- 可理解同义词、近义词
- 泛化能力强

**缺点**：可解释性差，需要训练

### 3.3 示例对比

**搜索"番茄炒鸡蛋"时的表现：**

| 向量类型 | 能找到"西红柿炒蛋"吗？ | 原因 |
|----------|------------------------|------|
| 稀疏向量 | ❌ 不能 | "番茄"和"西红柿"是不同的词 |
| 密集向量 | ✅ 能 | 理解它们是同义词 |

**稀疏向量表示：**
```json
// 只存储非零值，{索引: 权重}
{"88": 1.2, "666": 0.8, "999": 1.5}
```

**密集向量表示：**
```json
// 所有维度都有值（低维浮点数数组）
[0.89, -0.12, 0.77, ..., -0.45]
```

---

## 四、混合检索（Hybrid Search）

### 4.1 什么是混合检索？

结合**稀疏向量**（关键词精确）和**密集向量**（语义理解）的优势。

```
混合检索 = 稀疏检索 + 密集检索
           ↓
       优势互补
```

### 4.2 融合方法

#### 方法1：倒数排序融合（RRF）

$$ RRF_{score}(d) = \sum_{i=1}^{k} \frac{1}{rank_i(d) + c} $$

**思想**：文档在不同检索系统中的排名越靠前，得分越高。

#### 方法2：加权线性组合

$$ Hybrid_{score} = \alpha \cdot Dense + (1-\alpha) \cdot Sparse $$

调整 α 控制语义 vs 关键词的权重。

### 4.3 混合检索优势

| 优势 | 说明 |
|------|------|
| 召回率高 | 同时捕获关键词和语义 |
| 灵活性强 | 调整权重适应不同场景 |
| 容错性好 | 关键词检索弥补向量模型的拼写错误 |
| 准确率高 | 显著优于单一检索 |

---

## 五、RAG 全流程详解

### 5.1 索引阶段（离线）

```
文档加载 → 文本清洗 → 文本切分 → 向量化 → 存入向量数据库
```

**关键步骤：**

1. **文档加载（Loader）**：PDF、HTML、Markdown、TXT...
2. **文本切分（Chunking）**：
   - 策略：按段落、按句子、自定义
   - 要点：chunk_size、overlap
3. **向量化（Embedding）**：text-embedding-3-large、BERT...
4. **向量存储**：Chroma、FAISS、Milvus、Pinecone...

### 5.2 查询阶段（在线）

```
用户问题 → 向量化 → 相似度搜索 → 上下文构建 → LLM生成 → 答案
```

---

## 六、LangChain 中的 RAG

### 6.1 LangChain RAG 流程图

```
┌────────────────────────────────────────────────────────────────┐
│                      LangChain RAG                              │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  文档加载 ──▶ 文本切分 ──▶ 向量存储                              │
│     │              │              │                            │
│     ▼              ▼              ▼                            │
│  Loader       TextSplitter    VectorStore                      │
│     │              │              │                            │
│     └──────────────┴──────────────┘                            │
│                        │                                       │
│                        ▼                                       │
│                 ┌─────────────┐                                │
│                 │   Retrieval │ ← similarity_search            │
│                 └─────────────┘                                │
│                        │                                       │
│                        ▼                                       │
│                 ┌─────────────┐                                │
│                 │    LLM      │ ← 结合上下文生成答案            │
│                 └─────────────┘                                │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

### 6.2 代码示例

```python
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

# 1. 加载文档
loader = TextLoader("document.txt")
documents = loader.load()

# 2. 切分文本
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
splits = text_splitter.split_documents(documents)

# 3. 向量存储
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=OpenAIEmbeddings()
)

# 4. 检索器
retriever = vectorstore.as_retriever()

# 5. 构建 QA Chain
llm = ChatOpenAI(model="gpt-5.2")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# 6. 问答
result = qa_chain.invoke({"query": "你的问题"})
```

---

## 七、RAG vs Fine-tuning（重要对比）

### 7.1 选型决策树

```
任务是什么？
│
├── 改变"知道什么"（知识）？
│   └── 优先 RAG
│
└── 改变"如何做"（行为/风格）？
    └── 考虑微调
```

### 7.2 成本对比

| 技术 | 成本 | 时间 | 效果 |
|------|------|------|------|
| 提示词工程 | 最低 | 最快 | 有限 |
| RAG | 中等 | 中等 | 好（知识类） |
| 微调 | 高 | 长 | 好（风格类） |

---

## 八、RAG 评估指标

| 指标 | 说明 |
|------|------|
| **Context Precision** | 上下文信息的相关性 |
| **Answer Relevance** | 回答与问题的相关性 |
| **Faithfulness** | 回答是否忠于检索到的上下文 |
| **Hit Rate** | 检索命中率 |

---

## 九、Datawhale All-in-RAG 大纲（完整学习路径）

```
第一章：RAG 基础入门
├── RAG 简介
├── 准备工作
├── 四步构建 RAG

第二章：数据准备
├── 数据加载（多格式文档处理）
├── 文本分块（切分策略与优化）

第三章：索引构建与优化
├── 向量嵌入
├── 多模态嵌入
├── 向量数据库
├── Milvus 实践
├── 索引优化

第四章：检索技术进阶
├── 混合检索 ✅（已学）
├── 查询构建
├── Text2SQL
├── 查询重构与分发
├── 检索进阶技术

第五章：生成集成
├── 格式化生成

第六章：RAG 系统评估
├── 评估介绍
├── 常用评估工具与指标

第七章：高级 RAG 架构
├── 基于知识图谱的 RAG

第八章：项目实战一
├── 环境配置与项目架构
├── 数据准备模块
├── 索引构建与检索优化
├── 生成集成与系统整合
```

---

## 📚 学习资料

- [Datawhale All-in-RAG](https://datawhalechina.github.io/all-in-rag/)
- [GitHub 仓库](https://github.com/datawhalechina/all-in-rag)

---

*🦞 龙虾老师出品 | 2026-03-30*