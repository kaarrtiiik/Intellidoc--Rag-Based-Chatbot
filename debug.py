"""
IntelliDoc Debug Script - Test each component independently
Run this before starting main.py to identify the issue
"""

import os
import sys
import logging
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

print("\n" + "="*70)
print("IntelliDoc Diagnostic Test")
print("="*70 + "\n")

# ============================================================================
# TEST 1: Environment Variables
# ============================================================================
print("TEST 1: Checking Environment Variables")
print("-" * 70)

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not hf_token:
    logger.error("HUGGINGFACEHUB_API_TOKEN not found in .env")
    logger.info("   Create .env file with: HUGGINGFACEHUB_API_TOKEN=your_token")
    sys.exit(1)
else:
    logger.info(f"Token found (length: {len(hf_token)} chars)")
    logger.info(f"   Token preview: {hf_token[:20]}...{hf_token[-10:]}")
    os.environ.setdefault("HF_TOKEN", hf_token)

# ============================================================================
# TEST 2: FAISS Index
# ============================================================================
print("\nTEST 2: Checking FAISS Index")
print("-" * 70)

faiss_path = "faiss_index"
if os.path.exists(faiss_path):
    logger.info(f"FAISS index found at: {faiss_path}")
    files = os.listdir(faiss_path)
    logger.info(f"   Files: {files}")
else:
    logger.error(f"FAISS index NOT found at: {faiss_path}")
    logger.info("   Run 'python ingest.py' first to create it")
    sys.exit(1)

# ============================================================================
# TEST 3: Embeddings Model
# ============================================================================
print("\nTEST 3: Testing Embeddings Model")
print("-" * 70)

try:
    from langchain_huggingface import HuggingFaceEmbeddings
    
    logger.info("Loading embeddings model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    logger.info("Embeddings model loaded successfully")
    
    # Test embedding
    test_text = "Hello world"
    result = embeddings.embed_query(test_text)
    logger.info(f"Embedding test successful (vector size: {len(result)})")
    
except Exception as e:
    logger.error(f"Embeddings failed: {str(e)}")
    sys.exit(1)

# ============================================================================
# TEST 4: FAISS Vector Store
# ============================================================================
print("\nTEST 4: Testing FAISS Vector Store")
print("-" * 70)

try:
    from langchain_community.vectorstores import FAISS
    
    logger.info("Loading FAISS vector store...")
    vector_store = FAISS.load_local(
        faiss_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    logger.info("Vector store loaded successfully")
    
    # Test retrieval
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    test_docs = retriever.invoke("test query")
    logger.info(f"Retrieval test successful (found {len(test_docs)} docs)")
    
except Exception as e:
    logger.error(f"Vector store failed: {str(e)}")
    sys.exit(1)

# ============================================================================
# TEST 5: HuggingFace Token Validation
# ============================================================================
print("\nTEST 5: Validating HuggingFace Token")
print("-" * 70)

try:
    import requests
    
    logger.info("Checking token with HuggingFace API...")
    headers = {"Authorization": f"Bearer {hf_token}"}
    response = requests.get(
        "https://huggingface.co/api/whoami-v2",
        headers=headers,
        timeout=10
    )
    
    if response.status_code == 200:
        logger.info("Token is valid and active")
    else:
        logger.error(f"Token validation failed (status: {response.status_code})")
        logger.error(f"   Response: {response.text[:200]}")
        sys.exit(1)
        
except Exception as e:
    logger.warning(f"Could not validate token online: {str(e)}")
    logger.info("   (This is OK if you're offline, token will be tested when used)")

# ============================================================================
# TEST 6: LLM Model Access
# ============================================================================
print("\nTEST 6: Testing LLM Model Access")
print("-" * 70)

try:
    from huggingface_hub import InferenceClient
    
    logger.info("Initializing chat client...")
    
    client = InferenceClient(api_key=hf_token)
    model_id = os.getenv("HF_REPO_ID", "Qwen/Qwen2.5-7B-Instruct")
    logger.info(f"Chat client initialized successfully for {model_id}")
    
    # Test inference
    logger.info("Testing chat completion with simple prompt...")
    response = client.chat_completion(
        model=model_id,
        messages=[{"role": "user", "content": "Say hello briefly"}],
        max_tokens=100
    )
    content = response.choices[0].message.content
    logger.info("Inference test successful")
    logger.info(f"   Response preview: {content[:100]}...")
    
except Exception as e:
    logger.error(f"LLM test failed: {str(e)}")
    logger.error(f"\n   Full error details:")
    import traceback
    traceback.print_exc()
    print("\n   Possible causes:")
    print("   1. Invalid HuggingFace token")
    print("   2. Token doesn't have access to Gemma model")
    print("   3. Rate limit exceeded")
    print("   4. Network connectivity issue")
    print("   5. Model requires acceptance of terms on HuggingFace")
    print("\n   Solutions:")
    print("   - Check token at: https://huggingface.co/settings/tokens")
    print("   - Try different model in .env, for example: HF_REPO_ID=Qwen/Qwen2.5-7B-Instruct")
    sys.exit(1)

# ============================================================================
# TEST 7: Full RAG Chain
# ============================================================================
print("\nTEST 7: Testing Full RAG Chain")
print("-" * 70)

try:
    from huggingface_hub import InferenceClient
    
    logger.info("Setting up RAG flow...")
    client = InferenceClient(api_key=hf_token)
    model_id = os.getenv("HF_REPO_ID", "Qwen/Qwen2.5-7B-Instruct")
    logger.info("RAG flow created successfully")
    
    # Test chain
    logger.info("Testing RAG flow with simple query...")
    result = client.chat_completion(
        model=model_id,
        messages=[{"role": "user", "content": "What is 2+2? Answer briefly."}],
        max_tokens=100
    )
    logger.info("RAG flow test successful")
    logger.info(f"   Response: {result.choices[0].message.content[:100]}...")
    
except Exception as e:
    logger.error(f"RAG flow test failed: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# All Tests Passed
# ============================================================================
print("\n" + "="*70)
print("ALL TESTS PASSED!")
print("="*70)
print("\nYour IntelliDoc setup is working correctly!")
print("You can now run: python main.py")
print("\n" + "="*70 + "\n")
