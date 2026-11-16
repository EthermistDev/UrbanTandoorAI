
# UrbanTandoorAI

Restaurant data engineering pipeline and MongoDB-powered AI assistant for Urban Tandoor & Grill.

## Features

### Phase 01 — Data Engineering
- Excel and Word data ingestion
- Data validation and cleaning
- 19 structured CSV datasets
- PostgreSQL integration
- Document embeddings generation
- Incremental pipeline updates

### Phase 02 — MongoDB & AI Assistant
- MongoDB Atlas integration
- Import of 19 datasets (1,593 records)
- Migration of 1,594 document embeddings
- FastAPI CRUD endpoints
- Groq-powered restaurant chatbot
- Menu, branch, category and variant information retrieval

## Tech Stack

- Python
- FastAPI
- MongoDB Atlas / PyMongo
- PostgreSQL / SQLAlchemy
- Groq API
- FastEmbed
- Pandas
- OpenPyXL
- python-docx

## Setup

Clone the repository:

```bash
git clone https://github.com/HR-Builds/UrbanTandoorAI.git
cd UrbanTandoorAI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
MONGODB_URI=your_mongodb_connection_string
MONGODB_DATABASE=UrbanTandoorAI
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or expose API credentials.

## Run the API

```bash
python -m uvicorn src.main:app --reload
```

Open API documentation:

http://127.0.0.1:8000/docs

## Main API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/datasets` | List datasets |
| GET | `/datasets/{dataset}` | Retrieve records |
| POST | `/datasets/{dataset}` | Create record |
| GET | `/datasets/{dataset}/{record_id}` | Retrieve one record |
| PUT | `/datasets/{dataset}/{record_id}` | Update record |
| DELETE | `/datasets/{dataset}/{record_id}` | Delete record |
| POST | `/chat` | Ask restaurant chatbot |

## Project Notes

- MongoDB stores the imported restaurant datasets and migrated embeddings.
- The current chatbot retrieves structured MongoDB records and uses Groq to generate answers.
- Embeddings are preserved but are not currently used for vector search.
- Dataset orderability does not guarantee live inventory availability.
- Restaurant prices and operational information are illustrative.

## Security

Keep MongoDB credentials and Groq API keys in environment variables. Do not upload `.env` to GitHub.

## Project Status

**Phase 01: Completed**

**Phase 02: MongoDB integration, FastAPI CRUD and chatbot implemented.**
