# LLM User Service

<div align="center">

**Production-Grade RAG System with Hybrid Retrieval**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-12+-blue.svg)](https://www.postgresql.org/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Development](#development)
- [Testing](#testing)
- [Deployment](#deployment)
- [Contributing](#contributing)

---

## 🎯 Overview

The **LLM User Service** is a production-grade **Retrieval-Augmented Generation (RAG)** system built as a **Modular Monolith**. It provides intelligent question-answering capabilities by combining:

- **Vector Search** (pgvector) for semantic similarity
- **Hybrid Retrieval** (Dense + Sparse BM25) for optimal accuracy
- **Query Expansion** with multiple strategies
- **Reranking** for improved relevance
- **Multi-LLM Support** (OpenRouter, OpenAI, Google AI)

### Key Capabilities

✅ **Semantic Search** - Find relevant information using vector embeddings  
✅ **Hybrid Retrieval** - Combine vector and keyword search for best results  
✅ **Query Enhancement** - Expand queries for better retrieval  
✅ **Smart Reranking** - Improve result relevance with cross-encoders  
✅ **Multi-LLM** - Support for multiple LLM providers  
✅ **Session Management** - Persistent chat history  
✅ **Document Ingestion** - Automated document processing

---

## ✨ Features

### RAG Pipeline
- **Dense Search** - Vector similarity using pgvector
- **Sparse Search** - BM25 keyword matching
- **Hybrid Search** - Reciprocal Rank Fusion (RRF)
- **Query Expansion** - Static, LLM, Hybrid, Module-wise, Token-optimized
- **Reranking** - Cross-Encoder, Cohere, BGE, LLM-based

### LLM Integration
- **OpenRouter** - Access to 100+ models
- **OpenAI** - GPT-3.5, GPT-4
- **Google AI** - Gemini models
- **Retry Logic** - Automatic retry with exponential backoff
- **Streaming** - Real-time response streaming (planned)

### Document Management
- **Multi-Format** - PDF, TXT, DOCX, MD
- **Smart Chunking** - Semantic-aware text splitting
- **Batch Processing** - Efficient bulk uploads
- **Metadata** - Rich document metadata

### User Management
- **Authentication** - JWT-based auth
- **Profiles** - User profiles and preferences
- **History** - Query and session history
- **Analytics** - Usage statistics

---

## 🏗️ Architecture

### System Architecture

```mermaid
graph TB
    UI[Web UI] --> API[FastAPI Gateway]
    API --> CHAT[Chat Service]
    API --> AUTH[Auth Service]
    API --> ADMIN[Admin Service]
    
    CHAT --> RAG[RAG Service]
    CHAT --> VECTOR[Vector Service]
    CHAT --> DB[DB Service]
    
    RAG --> LLM[LLM Service]
    RAG --> RERANK[Reranking]
    VECTOR --> SEARCH[BM25 Search]
    
    DB --> POSTGRES[(PostgreSQL<br/>+ pgvector)]
    
    style API fill:#4CAF50,color:#fff
    style CHAT fill:#2196F3,color:#fff
    style POSTGRES fill:#FF9800,color:#fff
```

### Service Modules

| Service | Purpose | Documentation |
|---------|---------|---------------|
| **Admin Service** | System monitoring and management | [README](src/admin_service/README.md) |
| **Auth Service** | Authentication and authorization | [README](src/auth_service/README.md) |
| **Chat Service** | RAG pipeline orchestration | [README](src/chat_service/README.md) |
| **DB Service** | Database access and models | [README](src/db_service/README.md) |
| **Ingestion Service** | Document processing | [README](src/ingestion_service/README.md) |
| **RAG Service** | Query enhancement and LLM | [README](src/rag_service/README.md) |
| **User Service** | User management | [README](src/user_service/README.md) |
| **Vector Service** | Vector and hybrid search | [README](src/vector_service/README.md) |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- PostgreSQL 12+ with pgvector extension
- 8GB+ RAM (for ML models)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd llm-user-service-main
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up PostgreSQL with pgvector**
```sql
CREATE DATABASE llm_service;
\c llm_service
CREATE EXTENSION vector;
```

5. **Configure environment variables**
```bash
cp .env.example .env
# Edit .env with your configuration
```

6. **Run the application**
```bash
uvicorn src.main:app --reload
```

7. **Access the application**
- Web UI: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

---

## 📚 Documentation

### Core Documentation
- **[Architecture Overview](docs/ARCHITECTURE.md)** - System design, diagrams, data flows
- **[Tech Stack](docs/tech_stack.md)** - Complete technology stack
- **[API Documentation](http://localhost:8000/docs)** - Interactive API docs (Swagger)

### Service Documentation
Each service has detailed documentation:
- [Admin Service](src/admin_service/README.md)
- [Auth Service](src/auth_service/README.md)
- [Chat Service](src/chat_service/README.md)
- [DB Service](src/db_service/README.md)
- [Ingestion Service](src/ingestion_service/README.md)
- [RAG Service](src/rag_service/README.md)
- [User Service](src/user_service/README.md)
- [Vector Service](src/vector_service/README.md)

---

## 🔌 API Endpoints

### Core Endpoints

#### Health & Status
```
GET  /health              - System health check
GET  /api/diagnostics     - Detailed diagnostics
```

#### Chat & Query
```
POST /api/chat            - Simple chat endpoint
POST /api/query           - Full RAG pipeline
GET  /api/history         - Query history
```

#### Document Management
```
POST /api/ingest          - Upload document
GET  /api/documents       - List documents
DELETE /api/documents/:id - Delete document
```

#### Authentication
```
POST /api/auth/login      - User login
POST /api/auth/register   - User registration
GET  /api/auth/me         - Current user
```

#### User Management
```
GET  /api/user/profile    - Get profile
PUT  /api/user/profile    - Update profile
GET  /api/user/activity   - User activity
```

For complete API documentation, visit http://localhost:8000/docs

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file with the following configuration:

```env
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/llm_service
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10

# LLM Configuration
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=mistralai/mistral-7b-instruct
COHERE_API_KEY=your_cohere_api_key

# Authentication
SECRET_KEY=your_secret_key_here
ACCESS_TOKEN_EXPIRE_MINUTES=11520  # 8 days

# Feature Flags
ENABLE_HYBRID_SEARCH=true
ENABLE_RERANKING=true
ENABLE_QUERY_EXPANSION=true

# Embedding
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
EXPECTED_EMBEDDING_DIM=384

# Application
PROJECT_NAME=LLM RAG Enterprise
APP_ENV=development
DEBUG=false
```

### Configuration Details

See [Configuration Guide](docs/ARCHITECTURE.md#configuration-settings) for detailed configuration options.

---

## 💻 Development

### Project Structure

```
llm-user-service-main/
├── src/
│   ├── main.py                 # FastAPI application
│   ├── admin_service/          # Admin and monitoring
│   ├── auth_service/           # Authentication
│   ├── chat_service/           # Chat and RAG orchestration
│   ├── db_service/             # Database access
│   ├── ingestion_service/      # Document processing
│   ├── rag_service/            # Query enhancement, LLM
│   ├── user_service/           # User management
│   ├── vector_service/         # Vector search
│   └── shared/                 # Shared utilities
├── docs/                       # Documentation
├── tests/                      # Test suite
├── static/                     # Static files
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

### Development Workflow

1. **Create feature branch**
```bash
git checkout -b feature/your-feature
```

2. **Make changes and test**
```bash
pytest tests/
```

3. **Run linting**
```bash
flake8 src/
black src/
```

4. **Commit and push**
```bash
git add .
git commit -m "feat: your feature description"
git push origin feature/your-feature
```

---

## 🧪 Testing

### Run All Tests
```bash
pytest
```

### Run Specific Test Suite
```bash
pytest tests/chat_service/
pytest tests/integration/
```

### Run with Coverage
```bash
pytest --cov=src tests/
```

### Test Categories
- **Unit Tests** - Test individual components
- **Integration Tests** - Test service interactions
- **End-to-End Tests** - Test complete workflows

---

## 🚢 Deployment

### Production Checklist

- [ ] Set `APP_ENV=production`
- [ ] Configure secure `SECRET_KEY`
- [ ] Set up HTTPS/TLS
- [ ] Configure database connection pooling
- [ ] Set up monitoring and logging
- [ ] Configure CORS origins
- [ ] Set up backup strategies
- [ ] Implement rate limiting
- [ ] Configure health checks

### Docker Deployment (Planned)

```bash
docker-compose up -d
```

### Cloud Deployment

See [Deployment Guide](docs/ARCHITECTURE.md#deployment-architecture) for cloud deployment options.

---

## 🤝 Contributing

We welcome contributions! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run linting and tests
6. Submit a pull request

### Code Style
- Follow PEP 8
- Use type hints
- Write docstrings
- Add tests for new features

---

## 📊 Performance

### Benchmarks

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Dense Search | ~50ms | 200 req/s |
| Hybrid Search | ~100ms | 100 req/s |
| RAG Pipeline | ~1.5s | 20 req/s |
| Document Ingestion | ~5s/doc | - |

*Benchmarks on: 4-core CPU, 16GB RAM, PostgreSQL 14*

---

## 🔒 Security

- **JWT Authentication** - Secure token-based auth
- **Password Hashing** - bcrypt with salt
- **SQL Injection Protection** - SQLAlchemy ORM
- **Input Validation** - Pydantic schemas
- **CORS Configuration** - Configurable origins

See [Security Best Practices](src/auth_service/README.md#security-best-practices)

---

## 📈 Monitoring

### Health Checks
- `GET /health` - System health status
- `GET /api/diagnostics` - Detailed diagnostics
- `GET /api/metrics/performance` - Performance metrics

### Metrics
- Request count and latency
- LLM token usage
- Cache hit rates
- Database query performance

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **FastAPI** - Modern Python web framework
- **pgvector** - PostgreSQL vector extension
- **Sentence Transformers** - Embedding models
- **OpenRouter** - LLM API gateway

---

## 📞 Support

For issues or questions:
- Open an issue on GitHub
- Check the [documentation](docs/ARCHITECTURE.md)
- Review [service READMEs](src/)

---

**Version**: 0.2.0  
**Last Updated**: February 2026  
**Maintained By**: Development Team
