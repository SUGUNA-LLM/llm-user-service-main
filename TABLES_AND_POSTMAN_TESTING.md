# Tables Deep Details & Postman Testing Guide

This document describes the four migration tables (chat_sessions, chat_messages, subscriptions, file_uploads), the API endpoints that use them, and step-by-step Postman test cases with explanations.

**Base URL:** `http://localhost:8001`  
**API prefix:** `/api/user`

---

## Part 1: Table Deep Details

These tables are created at startup and reported in the terminal as:

- ✅ Table ready: chat_sessions  
- ✅ Table ready: chat_messages  
- ✅ Table ready: subscriptions  
- ✅ Table ready: file_uploads  

---

### 1.1 `chat_sessions`

**Purpose:** Stores chat sessions per user. Each session can be temporary or persistent and is identified by a unique `session_id`.

| Column        | Type      | Nullable | Description |
|---------------|-----------|----------|-------------|
| id            | Integer   | No       | Primary key, auto-generated. |
| user_id       | String    | No       | User identifier. Indexed. |
| session_id    | String    | No       | Unique session ID (e.g. date-uuid or tmp-...). Indexed. |
| is_temporary  | Boolean   | No       | True = temporary session, false = persistent. |
| created_at    | DateTime  | No       | Set on insert. |
| updated_at    | DateTime  | No       | Set on insert and update. |
| is_deleted    | Boolean   | No       | Soft-delete flag (default false). Indexed. |

**Relationships:**  
- `user_queries.session_id` → chat_sessions.session_id  
- `chat_messages.session_id` → chat_sessions.session_id  
- `file_uploads.session_id` → chat_sessions.session_id (optional)

**APIs that use this table:** Create/retrieve session, list sessions, create temporary session, chat (creates/uses session), messages, file uploads.

---

### 1.2 `chat_messages`

**Purpose:** Links a single user query and its response within a session. Used for favourites and thumbs up/down feedback.

| Column      | Type    | Nullable | Description |
|-------------|---------|----------|-------------|
| id          | Integer | No       | Primary key, auto-generated. |
| session_id  | String  | No       | FK to chat_sessions.session_id. Indexed. |
| query_id    | Integer | No       | FK to user_queries.id. Indexed. |
| response_id | Integer | No       | FK to query_responses.id. Indexed. |
| is_favourite| Boolean | No       | Default false. Indexed. |
| tags        | JSON    | Yes      | Array of tags (e.g. GST, IT). |
| feedback    | String  | Yes      | `"up"`, `"down"`, or null. |
| created_at  | TIMESTAMP | No     | Set on insert. |

**Relationships:**  
- session_id → chat_sessions.session_id  
- query_id → user_queries.id  
- response_id → query_responses.id  

**APIs that use this table:** POST /chat and POST /query create a row and return `message_id`; favourite and feedback endpoints update by `message_id`; list messages, get/update/delete message.

---

### 1.3 `subscriptions`

**Purpose:** Stores a user’s subscription plan (Free/Pro/Enterprise), features, usage limits, and expiry.

| Column       | Type      | Nullable | Description |
|--------------|-----------|----------|-------------|
| id           | Integer   | No       | Primary key. |
| user_id      | String(100) | No     | User identifier. Indexed. |
| plan_type    | String(20)| No       | "Free", "Pro", or "Enterprise". |
| features     | JSON      | Yes      | Plan features (e.g. export, SSO). |
| usage_limits | JSON     | Yes      | e.g. queries_per_day. |
| created_at   | TIMESTAMP | No       | Set on insert. |
| expires_at   | TIMESTAMP | Yes      | Null = no expiry. |

**APIs that use this table:** Create/get/update/delete subscription by user_id; GET subscription/plans is static (does not read this table).

---

### 1.4 `file_uploads`

**Purpose:** Records uploaded files with user, optional session, folder (GST/IT/ETC), and tags.

| Column           | Type        | Nullable | Description |
|------------------|-------------|----------|-------------|
| id               | Integer     | No       | Primary key. |
| user_id          | String(100) | No       | User identifier. Indexed. |
| session_id       | String(100) | Yes      | FK to chat_sessions.session_id. Indexed. |
| file_path        | String(1000)| No       | Path to the file. |
| file_type        | String(50)  | Yes      | e.g. pdf, csv. |
| folder_assignment| String(50)  | Yes      | GST, IT, or ETC. |
| tags             | JSON        | Yes      | Array of tags. |
| uploaded_at      | TIMESTAMP   | No       | Set on insert. |

**APIs that use this table:** Upload (multipart), upload/metadata, chat/upload-notice, files CRUD (POST/GET/PATCH/DELETE).

---

## Part 2: API Endpoints Overview (Tables & Related)

Endpoints that read or write the four tables (and related chat/upload flows):

| # | Method | Endpoint | Table(s) | Purpose |
|---|--------|---------|----------|---------|
| 1 | POST   | /api/user/chat | user_queries, query_responses, chat_sessions, chat_messages | RAG chat; creates session/message, returns message_id. |
| 2 | POST   | /api/user/query | user_queries, query_responses, chat_sessions, chat_messages | Full RAG pipeline; same as above. |
| 3 | POST   | /api/user/chat/temporary | chat_sessions | Create temporary session. |
| 4 | POST   | /api/user/chat/session | chat_sessions | Create or retrieve session. |
| 5 | GET    | /api/user/chat/sessions | chat_sessions | List sessions by user_id. |
| 6 | POST   | /api/user/chat/favourite | chat_messages | Mark/unmark favourite. |
| 7 | GET    | /api/user/chat/favourites | chat_messages, chat_sessions | List favourites by user_id. |
| 8 | POST   | /api/user/chat/feedback | chat_messages | Thumbs up/down. |
| 9 | POST   | /api/user/chat/upload-notice | file_uploads | Record notice file in chat. |
| 10| GET    | /api/user/chat/prompt-suggestions | — | Static suggestions. |
| 11| POST   | /api/user/upload | file_uploads | Upload file (multipart). |
| 12| POST   | /api/user/upload/metadata | file_uploads | Record upload metadata. |
| 13| GET    | /api/user/subscription/plans | — | Static plan list. |
| 14| GET    | /api/user/privacy/info | — | Static privacy info. |
| 15| POST   | /api/user/sessions | chat_sessions | Create session (CRUD). |
| 16| GET    | /api/user/sessions/{session_id} | chat_sessions | Get session. |
| 17| GET    | /api/user/sessions | chat_sessions | List sessions by user_id. |
| 18| PATCH  | /api/user/sessions/{session_id} | chat_sessions | Update session. |
| 19| DELETE | /api/user/sessions/{session_id} | chat_sessions | Delete session. |
| 20| POST   | /api/user/messages | chat_messages | Create message. |
| 21| GET    | /api/user/messages/{message_id} | chat_messages | Get message. |
| 22| GET    | /api/user/messages | chat_messages | List messages by session_id. |
| 23| PATCH  | /api/user/messages/{message_id} | chat_messages | Update message. |
| 24| DELETE | /api/user/messages/{message_id} | chat_messages | Delete message. |
| 25| POST   | /api/user/subscriptions | subscriptions | Create subscription. |
| 26| GET    | /api/user/subscriptions/{user_id} | subscriptions | Get subscription. |
| 27| PATCH  | /api/user/subscriptions/{user_id} | subscriptions | Update subscription. |
| 28| DELETE | /api/user/subscriptions/{user_id} | subscriptions | Delete subscription. |
| 29| POST   | /api/user/files | file_uploads | Create file record. |
| 30| GET    | /api/user/files/{file_id} | file_uploads | Get file record. |
| 31| GET    | /api/user/files | file_uploads | List files (user_id, session_id, folder). |
| 32| PATCH  | /api/user/files/{file_id} | file_uploads | Update file. |
| 33| DELETE | /api/user/files/{file_id} | file_uploads | Delete file record. |
| 34| GET    | /health | — | Health (DB, vectorstore, etc.). |

---

## Part 3: Postman Test Cases (with Explanation)

Use **Postman** with Base URL: `http://localhost:8001`. For JSON bodies, set header: **Content-Type: application/json**.

---

### 3.1 Health & Tables Check

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/health` |
| **Headers** | (none required) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response (key fields)** | `status`, `database_connected`, `vectorstore_initialized` |
| **Explanation** | Confirms the app and DB are up. If tables are created at startup, you should see successful table logs in the server terminal. |

---

### 3.2 Chat (creates session + message; returns message_id)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "question": "What is GST?", "user_id": "user-1", "session_id": "test-sess-001", "is_temporary": false }` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `answer`, `reply`, `session_id`, `query_id`, `response_id`, `message_id`, `tags`, `language_response` |
| **Explanation** | Sends a question; backend creates/uses chat_sessions and creates a row in chat_messages. Save `message_id` and `session_id` for favourite, feedback, and list tests. |

**Error case (missing question):**  
Body: `{}` → **400** with detail "Missing 'question' field".

---

### 3.3 Create temporary session (chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat/temporary?user_id=user-1` |
| **Headers** | (none required) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response (key fields)** | `id`, `user_id`, `session_id` (starts with `tmp-`), `is_temporary: true`, `created_at`, `updated_at` |
| **Explanation** | Inserts one row into chat_sessions with is_temporary=true. Use returned session_id in subsequent chat requests if desired. |

---

### 3.4 Create or retrieve session (chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat/session` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "session_id": "my-sess-002", "is_temporary": false }` |
| **Expected status** | 200 |
| **Expected response (key fields)** | Same as ChatSessionOut: `id`, `user_id`, `session_id`, `is_temporary`, `created_at`, `updated_at` |
| **Explanation** | If session_id exists, returns that row; otherwise creates a new row in chat_sessions. |

---

### 3.5 List chat sessions (chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/chat/sessions?user_id=user-1&limit=10` |
| **Headers** | (none) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response** | Array of session objects (may be empty). |
| **Explanation** | Reads chat_sessions for the given user_id, ordered by updated_at descending. |

---

### 3.6 Mark message as favourite (chat_messages)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat/favourite?message_id=1&is_favourite=true` |
| **Headers** | (none) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response (key fields)** | `{ "status": "success", "message_id": 1, "is_favourite": true }` |
| **Explanation** | Updates chat_messages.is_favourite for the given message_id (from 3.2). Use a real message_id from a prior chat response. |

**Unmark:** Same URL with `is_favourite=false`. **404** if message_id does not exist.

---

### 3.7 Get favourites (chat_messages + chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/chat/favourites?user_id=user-1&limit=20` |
| **Headers** | (none) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response** | Array of message objects (id, session_id, query_id, response_id, is_favourite, tags, feedback, created_at). |
| **Explanation** | Joins chat_messages and chat_sessions; returns messages where is_favourite=true for the user. |

---

### 3.8 Submit feedback (chat_messages)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat/feedback?message_id=1&feedback=up` |
| **Headers** | (none) |
| **Body** | none |
| **Expected status** | 200 |
| **Expected response (key fields)** | `{ "status": "success", "message_id": 1, "feedback": "up" }` |
| **Explanation** | Sets chat_messages.feedback to "up" or "down". Use a valid message_id from a chat response. |

**Alternative:** `feedback=down`. **404** if message_id not found.

---

### 3.9 Upload notice in chat (file_uploads)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/chat/upload-notice` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "file_path": "/uploads/notice.pdf", "session_id": "test-sess-001", "folder_assignment": "GST", "tags": ["GST", "return"] }` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `id`, `user_id`, `session_id`, `file_path`, `file_type`, `folder_assignment`, `tags`, `uploaded_at` |
| **Explanation** | Inserts one row into file_uploads. Optional: `content_preview` in body can trigger auto folder/tag extraction. |

---

### 3.10 Prompt suggestions (no table)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/chat/prompt-suggestions` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `{ "suggestions": [ "What is GST and how does it work?", ... ] }` |
| **Explanation** | Static list; no DB write. |

---

### 3.11 File upload multipart (file_uploads)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/upload` |
| **Headers** | Do not set Content-Type; Postman sets it to multipart/form-data with boundary. |
| **Body** | form-data: `user_id` = `user-1`, `file` = (select a file), `folder_assignment` = `GST`, `tags` = `GST,return,filing` |
| **Expected status** | 200 |
| **Expected response (key fields)** | FileUploadOut: id, user_id, file_path, folder_assignment, tags, uploaded_at |
| **Explanation** | Saves file to disk and inserts a row into file_uploads. Folder/tags can be auto-assigned from content if omitted. |

---

### 3.12 Upload metadata only (file_uploads)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/upload/metadata` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "file_path": "/storage/doc.pdf", "folder_assignment": "IT", "tags": ["TDS", "Section_80C"] }` |
| **Expected status** | 200 |
| **Expected response (key fields)** | Same as 3.11. |
| **Explanation** | Inserts file_uploads row without uploading a file (e.g. when file is stored elsewhere). |

---

### 3.13 Subscription plans (static; no subscriptions table)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/subscription/plans` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `plans`: array of { id, name, description, features, usage_limits, price }. |
| **Explanation** | Placeholder list of plans; does not read subscriptions table. |

---

### 3.14 Privacy info (no table)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/privacy/info` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `privacy_policy_url`, `data_retention_days`, `data_usage`, `contact` |
| **Explanation** | Static placeholder; no DB. |

---

### 3.15 Create subscription (subscriptions)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/subscriptions` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "plan_type": "Pro", "features": { "export": true }, "usage_limits": { "queries_per_day": 100 } }` |
| **Expected status** | 200 |
| **Expected response (key fields)** | `id`, `user_id`, `plan_type`, `features`, `usage_limits`, `created_at`, `expires_at` |
| **Explanation** | Inserts one row into subscriptions. **409** if user_id already has a subscription. |

---

### 3.16 Get subscription (subscriptions)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/subscriptions/user-1` |
| **Expected status** | 200 |
| **Expected response** | Single subscription object. **404** if not found. |
| **Explanation** | Reads subscriptions by user_id. |

---

### 3.17 Update subscription (subscriptions)

| Field | Value |
|-------|--------|
| **Method** | PATCH |
| **URL** | `http://localhost:8001/api/user/subscriptions/user-1` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "plan_type": "Enterprise", "usage_limits": {} }` |
| **Expected status** | 200 |
| **Explanation** | Updates plan_type, features, usage_limits, or expires_at. **404** if user has no subscription. |

---

### 3.18 Create session CRUD (chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/sessions` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "session_id": "crud-sess-001", "is_temporary": false }` |
| **Expected status** | 200 |
| **Explanation** | Creates a row in chat_sessions. **409** if session_id already exists. |

---

### 3.19 Get session (chat_sessions)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/sessions/crud-sess-001` |
| **Expected status** | 200 |
| **Explanation** | Returns one chat_sessions row by session_id. **404** if not found. |

---

### 3.20 List messages by session (chat_messages)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/messages?session_id=test-sess-001&favourites_only=false&limit=50` |
| **Expected status** | 200 |
| **Expected response** | Array of ChatMessageOut. |
| **Explanation** | Reads chat_messages for the given session_id; optional filter favourites_only=true. |

---

### 3.21 Create file record (file_uploads)

| Field | Value |
|-------|--------|
| **Method** | POST |
| **URL** | `http://localhost:8001/api/user/files` |
| **Headers** | `Content-Type: application/json` |
| **Body (raw JSON)** | `{ "user_id": "user-1", "file_path": "/data/report.pdf", "session_id": "test-sess-001", "folder_assignment": "GST", "tags": ["GST"] }` |
| **Expected status** | 200 |
| **Explanation** | Inserts file_uploads. **404** if session_id is provided but that chat_session does not exist. |

---

### 3.22 List files (file_uploads)

| Field | Value |
|-------|--------|
| **Method** | GET |
| **URL** | `http://localhost:8001/api/user/files?user_id=user-1&folder=GST&limit=20` |
| **Expected status** | 200 |
| **Expected response** | Array of file upload objects. |
| **Explanation** | Filters file_uploads by user_id; optional session_id and folder (GST/IT/ETC). |

---

## Part 4: Suggested Postman Test Order

1. **GET** `/health` – confirm service and DB.
2. **POST** `/api/user/chat/temporary?user_id=user-1` – create session; optional for next step.
3. **POST** `/api/user/chat` with body (question, user_id, session_id) – get `message_id` and `session_id`.
4. **POST** `/api/user/chat/favourite?message_id=<id>&is_favourite=true` – use message_id from step 3.
5. **POST** `/api/user/chat/feedback?message_id=<id>&feedback=up` – same message_id.
6. **GET** `/api/user/chat/favourites?user_id=user-1` – list favourites.
7. **GET** `/api/user/chat/sessions?user_id=user-1` – list sessions.
8. **POST** `/api/user/chat/upload-notice` – body with user_id, file_path, optional session_id, folder_assignment, tags.
9. **POST** `/api/user/subscriptions` – create subscription (user_id, plan_type, features, usage_limits).
10. **GET** `/api/user/subscriptions/user-1` – get subscription.
11. **GET** `/api/user/subscription/plans` – static plans.
12. **GET** `/api/user/privacy/info` – static privacy.
13. **POST** `/api/user/upload` – form-data file upload (or **POST** `/api/user/upload/metadata` for metadata-only).
14. **GET** `/api/user/files?user_id=user-1` – list file_uploads.

Use **Params** in Postman for query parameters (e.g. `user_id`, `message_id`, `session_id`) and **Body → raw → JSON** for JSON requests.
