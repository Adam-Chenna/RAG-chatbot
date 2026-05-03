# import chromadb
# from chromadb.utils import embedding_functions
# from config import JINA_API_KEY
# import requests

# # Initialize Chroma
# client = chromadb.Client()
# collection = client.create_collection(name="docs")


# # Jina embedding
# def get_embedding(text):
#     url = "https://api.jina.ai/v1/embeddings"

#     headers = {
#         "Authorization": f"Bearer {JINA_API_KEY}",
#         "Content-Type": "application/json"
#     }

#     data = {
#         "input": text,
#         "model": "jina-embeddings-v2-base-en"
#     }

#     res = requests.post(url, headers=headers, json=data)
#     return res.json()["data"][0]["embedding"]


# # Store
# def store_chunks(chunks):
#     for i, chunk in enumerate(chunks):
#         embedding = get_embedding(chunk.page_content)

#         collection.add(
#             documents=[chunk.page_content],
#             embeddings=[embedding],
#             ids=[str(i)]
#         )


# # Retrieve
# def retrieve(query, top_k=3):
#     query_embedding = get_embedding(query)

#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=top_k
#     )

#     return results["documents"][0]





import chromadb
import requests
from config import JINA_API_KEY

# Initialize Chroma DB
client = chromadb.Client()
collection = client.get_or_create_collection(name="docs")


# ------------------ EMBEDDING FUNCTION ------------------

def get_embedding(text):
    url = "https://api.jina.ai/v1/embeddings"

    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "input": text,
        "model": "jina-embeddings-v2-base-en"
    }

    try:
        res = requests.post(url, headers=headers, json=data)
        result = res.json()

        # 🔍 Debug response
        print("Jina Response:", result)

        #  If API failed
        if "data" not in result:
            error_msg = result.get("error") or result.get("detail") or "Unknown error"
            print(" Jina API Error:", error_msg)
            return None

        # Success
        return result["data"][0]["embedding"]

    except Exception as e:
        print(" Embedding Exception:", e)
        return None


# ------------------ STORE CHUNKS ------------------

def store_chunks(chunks):
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i}")

        embedding = get_embedding(chunk.page_content)

        if embedding is None:
            print(f"⚠️ Skipping chunk {i} due to embedding error")
            continue

        collection.add(
            documents=[chunk.page_content],
            embeddings=[embedding],
            ids=[str(i)]
        )

    print("✅ All valid chunks stored successfully")


# ------------------ RETRIEVE ------------------

def retrieve(query, top_k=3):
    print("🔍 Retrieving for query:", query)

    query_embedding = get_embedding(query)

    if query_embedding is None:
        return ["❌ Embedding failed. Check Jina API key or quota."]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = results.get("documents", [[]])[0]

    if not docs:
        return ["⚠️ No relevant documents found"]

    return docs