import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from huggingface_hub import InferenceClient
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

app = FastAPI(title="IntelliDoc API")
load_dotenv()

INDEX_PATH = Path("faiss_index")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REPO_ID = os.getenv("HF_REPO_ID", "Qwen/Qwen2.5-7B-Instruct")


def get_hf_token():
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise RuntimeError("Missing HUGGINGFACEHUB_API_TOKEN in .env")
    os.environ.setdefault("HF_TOKEN", hf_token)
    return hf_token


def build_retriever():
    if not INDEX_PATH.exists():
        raise RuntimeError("FAISS index not found. Run `python ingest.py` first.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.load_local(
        str(INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vector_store.as_retriever(search_kwargs={"k": 2})


@lru_cache(maxsize=1)
def get_retriever():
    get_hf_token()
    return build_retriever()


@lru_cache(maxsize=1)
def get_inference_client():
    return InferenceClient(api_key=get_hf_token())


def generate_answer(question: str) -> str:
    docs = get_retriever().invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = (
        "Answer the question based ONLY on the following context. "
        'If you do not know, say "I don\'t find this in the document."\n\n'
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    response = get_inference_client().chat_completion(
        model=DEFAULT_REPO_ID,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


class Question(BaseModel):
    text: str


@app.get("/health")
async def health_check():
    try:
        get_retriever()
        get_inference_client()
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
async def ask_doc(query: Question):
    try:
        response = generate_answer(query.text)
        return {"answer": response}
    except Exception as e:
        print(f"Provider Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e)) from e

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
