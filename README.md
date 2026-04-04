# AI-RAG-System

基于 FastAPI、Ollama 与本地知识库检索的 RAG 问答系统。

本项目支持上传 txt / pdf 文档、构建本地知识库、检索相关片段，并结合本地大模型生成最终回答。前端提供聊天式交互界面，同时展示参考片段，提升回答的可解释性。

---

## 项目功能

- 支持上传 `txt` / `pdf` 文档
- 支持本地知识库构建
- 支持问题检索与相关片段召回
- 支持接入本地 `Ollama` 模型生成最终回答
- 支持前端聊天式交互
- 支持展示参考片段，方便查看回答依据

---

## 项目效果

用户流程如下：

1. 上传文档
2. 点击“构建知识库”
3. 在聊天框中输入问题
4. 系统先检索相关文本片段
5. 再将“问题 + 检索结果”发送给本地大模型
6. 返回最终回答，并展示参考片段

---

## 技术栈

### 后端
- FastAPI
- Uvicorn
- PyPDF2
- NumPy
- Requests

### 检索
- 本地文本切分
- TF-IDF 向量化
- 本地相似度检索

### 大模型
- Ollama
- 本地模型（如 `gemma3:1b` / `qwen2.5:3b`）

### 前端
- HTML
- CSS
- JavaScript

---

## 项目结构

```text
AI-RAG-System/
├── app/
│   ├── api/
│   │   └── chat.py                 # 路由接口：上传、建库、检索、问答
│   ├── core/
│   │   └── config.py               # 项目配置
│   ├── schemas/
│   │   └── chat_schema.py          # 请求/响应数据结构
│   ├── services/
│   │   ├── document_service.py     # 文档读取与切分
│   │   ├── embedding_service.py    # 向量化处理
│   │   ├── vector_store.py         # 本地向量存储与检索
│   │   └── rag_service.py          # RAG主流程：检索 + 大模型回答
│   ├── static/
│   │   └── index.html              # 前端页面
│   └── main.py                     # FastAPI 应用入口
├── data/
│   ├── docs/                       # 上传文档目录
│   └── vector_db/                  # 本地知识库索引目录
├── requirements                    # 依赖说明文件
├── run.py                          # 启动文件
└── README.md
