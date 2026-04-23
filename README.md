# IntelliDOC

IntelliDOC is a FastAPI-based document question-answering app. It ingests a PDF into a local FAISS index and answers questions using Hugging Face embeddings plus hosted chat inference.

## Setup

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add a `.env` file:

```env
HUGGINGFACEHUB_API_TOKEN=your_token_here
HF_REPO_ID=Qwen/Qwen2.5-7B-Instruct
```

4. Ingest your PDF:

```bash
python ingest.py
```

5. Start the API:

```bash
python main.py
```

6. Open the docs:

`http://127.0.0.1:8000/docs`

## Files

- `main.py`: FastAPI app and RAG answer flow
- `ingest.py`: PDF ingestion and FAISS index creation
- `debug.py`: environment and model diagnostics

## Notes

- Generated files like `.env`, `faiss_index/`, and PDFs are ignored by git.
- The default hosted model is `Qwen/Qwen2.5-7B-Instruct`.
