# Open-Source Models Used in LLM System

This document lists all open-source machine learning models used across the three microservices.

## 📦 Overview

The system uses **Sentence Transformers** library which provides pre-trained models for:
- **Text Embeddings** (Semantic Search)
- **Reranking** (Cross-Encoder for relevance scoring)

---

## 🔍 1. Embedding Model: `all-MiniLM-L6-v2`

### **Purpose**
Generates vector embeddings for semantic search and document similarity matching.

### **Model Details**
- **Full Name**: `sentence-transformers/all-MiniLM-L6-v2`
- **Type**: Bi-encoder (Dense embedding model)
- **Dimensions**: 384-dimensional vectors
- **Size**: ~80 MB
- **License**: Apache 2.0
- **Source**: [Hugging Face Model Hub](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

### **Usage Locations**

#### **User Service** (`llm-user-service-main`)
- **File**: `app/routes/chat.py`
- **Line**: 26
- **Code**:
  ```python
  embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
  ```
- **Purpose**: 
  - Converts user queries into embeddings for semantic search
  - Used in RAG pipeline for retrieving relevant document chunks

#### **Ingestion Service** (`llm-ingestion-service-main`)
- **File**: `app/main.py` (Line 30)
- **File**: `app/routes/upload.py` (Line 110)
- **File**: `app/routes/admin.py` (Line 119)
- **Code**:
  ```python
  embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
  ```
- **Purpose**:
  - Generates embeddings for CSV content during ingestion
  - Stores embeddings in PostgreSQL with pgvector for later retrieval

### **Model Characteristics**
- ✅ **Fast**: Optimized for speed (L6 = 6 layers)
- ✅ **Lightweight**: Small model size suitable for CPU inference
- ✅ **Multilingual**: Works well with English and other languages
- ✅ **Production-Ready**: Widely used in production systems

---

## 🎯 2. Reranking Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

### **Purpose**
Re-ranks retrieved document chunks by relevance to the query using cross-attention.

### **Model Details**
- **Full Name**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Type**: Cross-encoder (Interaction-based ranking)
- **Input**: Query-document pairs
- **Output**: Relevance scores (0-1)
- **Size**: ~80 MB
- **License**: Apache 2.0
- **Source**: [Hugging Face Model Hub](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
- **Training Data**: MS MARCO dataset (Microsoft Machine Reading Comprehension)

### **Usage Location**

#### **User Service** (`llm-user-service-main`)
- **File**: `app/routes/chat.py`
- **Line**: 33
- **Code**:
  ```python
  from sentence_transformers import CrossEncoder
  reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')
  ```
- **Purpose**:
  - Re-ranks top-k retrieved chunks by relevance
  - Improves retrieval accuracy by scoring query-chunk pairs
  - Used when `reranking_enabled=True` in RAG pipeline

### **How It Works**
1. Takes query and document chunk as input pair
2. Uses cross-attention to compute interaction between query and document
3. Outputs relevance score (higher = more relevant)
4. Chunks are sorted by score in descending order

### **Model Characteristics**
- ✅ **Accurate**: Trained on MS MARCO for ranking tasks
- ✅ **Efficient**: Optimized for CPU inference
- ✅ **Pairwise Scoring**: Better than embedding-based ranking for relevance

---

## 📚 Library: Sentence Transformers

### **Package**
- **Name**: `sentence-transformers`
- **Version**: `>=2.2.0`
- **License**: Apache 2.0
- **Source**: [GitHub](https://github.com/UKPLab/sentence-transformers)
- **Documentation**: [sbert.net](https://www.sbert.net/)

### **What It Provides**
- Pre-trained transformer models for embeddings
- Easy-to-use API for encoding text
- Support for various embedding and reranking models
- CPU and GPU inference support

---

## 🔄 Model Loading & Usage Flow

### **User Service Flow**
```
1. User Query → all-MiniLM-L6-v2 → Query Embedding
2. Query Embedding → pgvector Search → Top-K Chunks
3. Query + Chunks → cross-encoder/ms-marco-MiniLM-L-6-v2 → Re-ranked Chunks
4. Re-ranked Chunks → LLM (OpenRouter) → Final Answer
```

### **Ingestion Service Flow**
```
1. CSV Content → all-MiniLM-L6-v2 → Document Embeddings
2. Embeddings → PostgreSQL (pgvector) → Stored for Retrieval
```

---

## 💾 Model Storage

### **Automatic Download**
- Models are automatically downloaded from Hugging Face on first use
- Stored in: `~/.cache/huggingface/hub/` (default location)
- Cached locally for subsequent runs

### **Model Files**
- `all-MiniLM-L6-v2`: ~80 MB
- `cross-encoder/ms-marco-MiniLM-L-6-v2`: ~80 MB
- **Total**: ~160 MB (one-time download)

---

## ⚙️ Configuration

### **Device Selection**
- **Current**: `device='cpu'` (CPU inference)
- **Can be changed to**: `device='cuda'` for GPU acceleration

### **Model Initialization**
- **User Service**: Models loaded once at startup (shared across requests)
- **Ingestion Service**: Models loaded per request or at startup (depending on route)

---

## 🔗 Related Technologies

### **Vector Database**
- **pgvector**: PostgreSQL extension for vector similarity search
- Uses cosine similarity (`<=>`) operator for embedding matching

### **LLM Provider** (Not Open-Source)
- **OpenRouter**: API gateway for accessing various LLM models
- Default model: `mistralai/mistral-7b-instruct` (via OpenRouter)
- Note: LLM models are accessed via API, not open-source models

---

## 📊 Model Performance

### **all-MiniLM-L6-v2**
- **Speed**: ~1000 sentences/second (CPU)
- **Accuracy**: Good balance between speed and quality
- **Best For**: General-purpose semantic search

### **cross-encoder/ms-marco-MiniLM-L-6-v2**
- **Speed**: ~100 pairs/second (CPU)
- **Accuracy**: Higher precision than bi-encoder for ranking
- **Best For**: Re-ranking top-k results for better relevance

---

## 🆓 License Information

All models used are **Apache 2.0** licensed:
- ✅ Commercial use allowed
- ✅ Modification allowed
- ✅ Distribution allowed
- ✅ Private use allowed
- ✅ Patent use allowed

---

## 📝 Summary

| Model | Purpose | Service | Location |
|-------|---------|---------|----------|
| `all-MiniLM-L6-v2` | Text Embeddings | User Service, Ingestion Service | `app/routes/chat.py`, `app/main.py` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranking | User Service | `app/routes/chat.py` |

---

## 🔍 Additional Notes

1. **No Fine-tuning**: Models are used as-is (no custom training)
2. **CPU-Optimized**: All models configured for CPU inference
3. **Lightweight**: Small model sizes suitable for production
4. **Open-Source**: All models are freely available and open-source
5. **Hugging Face**: Models hosted on Hugging Face Model Hub

---

**Last Updated**: Based on current codebase analysis
**Models Version**: Latest from Hugging Face (as of installation date)

