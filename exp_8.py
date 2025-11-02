# !pip install transformers datasets evaluate rouge_score nltk faiss-cpu --quiet
from transformers import pipeline
import evaluate
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# 1. Summarization using FLAN-T5
# -----------------------------
summarizer = pipeline("summarization", model="google/flan-t5-small")

text = """Artificial Intelligence is transforming industries by automating tasks,
improving decision-making, and enhancing creativity.
From healthcare to finance, AI applications are driving efficiency and innovation at an unprecedented scale."""

prompt = f"Summarize the following text:\n\n{text}"

summary = summarizer(prompt, max_length=50, min_length=20, do_sample=False)[0]['summary_text']

print("=== Summarization Task ===")
print("Original Text:\n", text)
print("\nGenerated Summary:\n", summary)

reference_summary = ["Artificial Intelligence is revolutionizing industries by automating tasks and improving decision-making."]

# -----------------------------
# 2. Question Answering using GPT-2
# -----------------------------
qa_generator = pipeline("text-generation", model="gpt2")

context = """Python is a high-level programming language that is widely used in artificial intelligence, 
data science, and web development due to its simplicity and vast ecosystem of libraries."""
question = "Why is Python popular in AI?"

prompt_qa = f"Answer the question based on the context. Be short and precise and Answer in short words start with because:\n\nContext: {context}\nQuestion: {question}\nAnswer:"

answer = qa_generator(prompt_qa, max_length=80, num_return_sequences=1)[0]['generated_text']

answer = answer.split("Answer:")[-1].strip()

print("\n=== Question Answering Task ===")
print("Context:\n", context)
print("\nQuestion:", question)
print("\nGenerated Answer:", answer)

reference_answer = ["Because it is simple, versatile, and has many libraries for AI."]

# -----------------------------
# 3. Evaluation (ROUGE + BLEU)
# -----------------------------
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")

# Summarization evaluation
rouge_sum = rouge.compute(predictions=[summary], references=reference_summary)
bleu_sum = bleu.compute(predictions=[summary], references=reference_summary)

# Question Answering evaluation
rouge_qa = rouge.compute(predictions=[answer], references=reference_answer)
bleu_qa = bleu.compute(predictions=[answer], references=reference_answer)

print("\n=== Evaluation Metrics ===")
print("\n--- Summarization ---")
print("ROUGE:", {k: round(v, 3) for k, v in rouge_sum.items()})
print("BLEU:", round(bleu_sum['bleu'], 3))

print("\n--- Question Answering ---")
print("ROUGE:", {k: round(v, 3) for k, v in rouge_qa.items()})
print("BLEU:", round(bleu_qa['bleu'], 3))

"""
Prompt engineering involves designing input text to guide language models for tasks like summarization or question answering, especially in zero-shot or few-shot learning where models aren't fine-tuned. 
Pre-trained GPT models (GPT-2, GPT-Neo, FLAN-T5, etc.) from Hugging Face enable tasks via simple pipelines. 
Performance is evaluated using BLEU (precision-based for translation) and ROUGE (recall-based for summarization) metrics. 
The workflow includes dataset selection, prompt design, model loading, execution, and evaluation. 
BLEU measures how closely generated text matches reference text based on precision of n-grams
ROUGE measures recall by checking overlap of words or phrases with the reference text.
"""