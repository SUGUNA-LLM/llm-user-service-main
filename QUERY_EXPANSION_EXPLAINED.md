# Query Expansion - How It Works

## 📋 Overview

Query expansion is an **optional** step in the RAG (Retrieval-Augmented Generation) pipeline that enhances user queries before semantic search to improve retrieval accuracy.

---

## 🔄 Current Implementation Status

### **Current State: STUB IMPLEMENTATION**

The current implementation is a **minimal stub** that returns the query unchanged:

**File**: `app/query_expansion/tax_vocabulary.py`

```python
def expand_query(query: str) -> str:
    """Return an expanded query string.
    
    This minimal stub returns the original query unchanged. Replace
    with a real implementation to enable actual expansion.
    """
    return query
```

**Status**: ✅ Module exists and is importable, but **does not perform actual expansion**

---

## 🎯 What Query Expansion Should Do

### **Purpose**
Enhance user queries by adding:
- **Synonyms**: Related terms (e.g., "GST" → "GST, Goods and Services Tax, tax")
- **Section Numbers**: Relevant tax section references
- **Domain-Specific Terms**: Tax vocabulary and terminology
- **Contextual Information**: Additional keywords that improve search

### **Example Transformation**

**Original Query:**
```
"What is GST?"
```

**Expanded Query (Expected):**
```
"What is GST Goods and Services Tax section 9 CGST Act 2017"
```

---

## 🔧 How It's Integrated in the RAG Pipeline

### **Location in Pipeline**

```
1. User Query
   ↓
2. 🔍 QUERY EXPANSION (Optional - if enabled)
   ↓
3. Embedding Generation (using expanded query)
   ↓
4. Semantic Search (pgvector)
   ↓
5. Reranking (optional)
   ↓
6. LLM Generation
```

### **Code Flow**

**File**: `app/routes/chat.py` (Lines 163-173)

```python
# 2️⃣ Query expansion (optional - requires query_expansion module)
expanded_query = question
if query_expansion_enabled:
    try:
        from app.query_expansion.tax_vocabulary import expand_query
        expanded_query = expand_query(question)
        logger.info(f"Query expanded: {question} -> {expanded_query}")
    except ImportError:
        logger.warning("Query expansion module not available")
    except Exception as e:
        logger.warning(f"Query expansion failed: {e}")

# 3️⃣ Embed question (uses expanded_query)
query_embedding = await asyncio.to_thread(
    embedding_model.encode, expanded_query
)
```

---

## ⚙️ Configuration & Control

### **1. Service Availability Check**

**File**: `app/main.py` (Lines 40-47)

```python
# Query expansion availability
app.state.QUERY_EXPANSION_AVAILABLE = False
try:
    from app.query_expansion.tax_vocabulary import expand_query
    expand_query("test")
    app.state.QUERY_EXPANSION_AVAILABLE = True
except:
    app.state.QUERY_EXPANSION_AVAILABLE = False
```

**Purpose**: Checks if the query expansion module can be imported and called.

### **2. API Parameter Control**

**Endpoint**: `POST /query`

**Parameter**: `query_expansion_enabled` (Query parameter, default: `False`)

```python
@router.post("/query")
async def query_rag(
    payload: schemas.QueryCreate,
    db: Session = Depends(get_db),
    query_expansion_enabled: bool = Query(False),  # ← Control flag
    reranking_enabled: bool = Query(True),
    limit: int = Query(5)
):
```

**Usage Examples**:
- Enable: `POST /query?query_expansion_enabled=true`
- Disable: `POST /query?query_expansion_enabled=false` (default)

### **3. Dashboard UI Control**

**File**: `app/templates/monitor.html`

- **RAG Settings Panel**: Toggle switch for "QUERY EXPANSION"
- **Description**: "Add section numbers, synonyms"
- **API Endpoint**: `POST /api/monitoring/rag-settings`
- **Updates**: `query_expansion_enabled` setting in monitoring service

---

## 📊 Monitoring & Tracking

### **Metrics Tracked**

**File**: `app/services/monitoring.py`

1. **Query Expansion Count**
   ```python
   if expanded_query and expanded_query != query_text:
       self.query_expansions += 1
   ```

2. **Query Expansion History**
   ```python
   self.query_expansion_history.append({
       "timestamp": datetime.utcnow().isoformat(),
       "original": query_text[:100],
       "expanded": expanded_query[:100]
   })
   ```

3. **RAG Settings**
   ```python
   self.rag_settings = {
       "query_expansion_enabled": True,  # Default
       ...
   }
   ```

### **Dashboard Display**

- **Metrics Panel**: Shows query expansion count
- **RAG Settings Panel**: Toggle to enable/disable
- **History**: Tracks original vs expanded queries

---

## 🚀 How to Implement Real Query Expansion

### **Step 1: Create Tax Vocabulary Dictionary**

Create a dictionary/mapping of:
- Tax terms and synonyms
- Section numbers and their contexts
- Common tax abbreviations

**Example Structure**:
```python
TAX_VOCABULARY = {
    "GST": ["Goods and Services Tax", "CGST", "SGST", "IGST", "section 9"],
    "income tax": ["IT Act", "section 80C", "deduction"],
    "PAN": ["Permanent Account Number", "tax identification"],
    ...
}
```

### **Step 2: Implement Expansion Logic**

**Example Implementation**:
```python
def expand_query(query: str) -> str:
    """Expand query with tax vocabulary and synonyms."""
    expanded_terms = [query]
    
    # Add synonyms for tax terms
    query_lower = query.lower()
    for term, synonyms in TAX_VOCABULARY.items():
        if term.lower() in query_lower:
            expanded_terms.extend(synonyms)
    
    # Add section numbers if tax-related
    if any(tax_term in query_lower for tax_term in ["tax", "gst", "income"]):
        expanded_terms.append("section")
        expanded_terms.append("act")
    
    return " ".join(expanded_terms)
```

### **Step 3: Test the Implementation**

1. Enable query expansion: `query_expansion_enabled=True`
2. Test with sample queries
3. Check logs for expansion results
4. Verify improved retrieval accuracy

---

## 📈 Benefits of Query Expansion

### **1. Improved Retrieval**
- **Problem**: User query might not match document terminology
- **Solution**: Expanded query includes synonyms and related terms
- **Result**: More relevant documents retrieved

### **2. Better Coverage**
- **Problem**: Short queries may miss relevant context
- **Solution**: Expansion adds domain-specific terms
- **Result**: Broader search coverage

### **3. Domain-Specific Enhancement**
- **Problem**: Generic queries don't leverage tax domain knowledge
- **Solution**: Tax vocabulary adds relevant terms
- **Result**: More accurate tax-related results

---

## ⚠️ Current Limitations

### **1. Stub Implementation**
- ❌ **No actual expansion** - returns query unchanged
- ✅ **Module structure exists** - ready for implementation

### **2. Default Disabled**
- Query expansion is **disabled by default** (`query_expansion_enabled=False`)
- Must be explicitly enabled via API parameter or dashboard

### **3. No Vocabulary Database**
- No tax vocabulary dictionary implemented
- No synonym mapping
- No section number references

---

## 🔍 Where Query Expansion is Used

### **1. `/query` Endpoint**
- **Default**: Disabled (`query_expansion_enabled=False`)
- **Can be enabled**: Via query parameter

### **2. `/chat` Endpoint**
- **Always disabled**: Hardcoded to `False`
- **Code**: `query_expansion_enabled=False` (Line 91)

### **3. Dashboard Toggle**
- **UI Control**: RAG Settings panel
- **Persists**: Settings stored in monitoring service
- **Effect**: Controls future queries (if implemented)

---

## 📝 Summary

| Aspect | Details |
|--------|---------|
| **Status** | Stub implementation (returns query unchanged) |
| **Location** | `app/query_expansion/tax_vocabulary.py` |
| **Default** | Disabled (`query_expansion_enabled=False`) |
| **Purpose** | Enhance queries with synonyms, section numbers, tax terms |
| **Pipeline Step** | Step 2 (before embedding generation) |
| **Monitoring** | Tracks expansion count and history |
| **UI Control** | Toggle in RAG Settings panel |

---

## 🎯 Next Steps to Enable Real Expansion

1. **Create Tax Vocabulary**: Build dictionary of tax terms, synonyms, sections
2. **Implement `expand_query()`**: Add logic to enhance queries
3. **Test & Validate**: Verify improved retrieval accuracy
4. **Enable by Default**: Set `query_expansion_enabled=True` if beneficial

---

**Last Updated**: Based on current codebase analysis
**Implementation Status**: Stub (ready for real implementation)

