from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from transformers import pipeline
import torch
import warnings
warnings.filterwarnings("ignore")

# -------------------------------------
# Step 1: Create Knowledge Base
# -------------------------------------
documents = [
    "The Earth revolves around the Sun.",
    "The Moon affects the tides of the Earth.",
    "Albert Einstein developed the theory of relativity.",
    "Python is a programming language used for machine learning.",
    "Photosynthesis is the process by which plants make food using sunlight."
]

# -------------------------------------
# Step 2: Embedding + FAISS Index
# -------------------------------------

def build_index(docs):
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    doc_embeddings = embedder.encode(docs)
    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(doc_embeddings))
    return embedder, index

# -------------------------------------
# Step 3: Retrieve Relevant Documents
# -------------------------------------

def retrieve(query, embedder, index, docs, k=2):
    query_embedding = embedder.encode([query])
    D, I = index.search(np.array(query_embedding), k)
    return [docs[i] for i in I[0]]

# -------------------------------------
# Step 4: Generate Answer using FLAN-T5
# -------------------------------------

def generate_answer(query, embedder, index, docs):
    retriever_output = retrieve(query, embedder, index, docs, k=2)
    context = " ".join(retriever_output)

    model = pipeline("text2text-generation", model="google/flan-t5-small")
    prompt = f"Answer the question based on the context:\nContext: {context}\nQuestion: {query}"
    
    response = model(prompt, max_new_tokens=50, do_sample=False)[0]['generated_text']
    return response

# -------------------------------------
# Step 5: Unified Pipeline
# -------------------------------------

def run_pipeline():
    embedder, index = build_index(documents)
    queries = [
        "What causes the tides?",
        "Who developed the theory of relativity?",
        "What is photosynthesis?",
        "Why is Python used in AI?"
    ]
    
    print("\n=== Prompt-based QA using FLAN-T5 ===\n")
    for q in queries:
        answer = generate_answer(q, embedder, index, documents)
        print(f"Q: {q}")
        print(f"A: {answer}\n")


run_pipeline()

"""
RAG (Retrieval-Augmented Generation) combines retrieval (using FAISS for vector-based document search) with generation (using an LLM) to produce accurate, context-aware responses. 
It embeds documents and queries into vectors, retrieves top matches, and feeds them into the model for generation. 
This approach reduces hallucination, improves factual accuracy, and avoids full fine-tuning. 
Key tools include SentenceTransformers, FAISS, and Transformers, with use cases like QA systems, chatbots, and document summarization.
"""