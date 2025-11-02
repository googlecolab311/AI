import os, math, inspect
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

# 1) Dataset
if os.path.exists("corpus.txt"):
    text = open("corpus.txt", encoding="utf-8").read()
    samples = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ds = Dataset.from_dict({"text": samples})
    if len(ds) > 1:
        split = ds.train_test_split(test_size=0.1, seed=42)
        train_ds, eval_ds = split["train"], split["test"]
    else:
        train_ds, eval_ds = ds, None
else:
    raw = load_dataset("wikitext", "wikitext-2-raw-v1")
    ds = raw["train"].train_test_split(test_size=0.1, seed=42)
    train_ds = ds["train"].select(range(200))
    eval_ds = ds["test"].select(range(50))

# 2) Tokenizer & Base model
model_name = "gpt2"
tok = AutoTokenizer.from_pretrained(model_name)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)
model.config.pad_token_id = tok.pad_token_id

# 3) Apply LoRA
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["c_attn"],
)
model = get_peft_model(model, lora_cfg)

# 4) Tokenize
def tokenize_fn(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=128)

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
if eval_ds is not None:
    eval_ds = eval_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    if len(eval_ds) == 0:
        eval_ds = None

# 5) Data collator
collator = DataCollatorForLanguageModeling(tok, mlm=False)

# 6) TrainingArguments
ta_kwargs = dict(
    output_dir="out",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=1,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="no",
    fp16=False,
    report_to=[],
)

strategy = "epoch" if eval_ds is not None else "no"
sig = inspect.signature(TrainingArguments)
if "evaluation_strategy" in sig.parameters:
    ta_kwargs["evaluation_strategy"] = strategy
else:
    ta_kwargs["eval_strategy"] = strategy

args = TrainingArguments(**ta_kwargs)

# 7) Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
)

trainer.train()

# 8) Evaluate perplexity
if eval_ds is not None:
    res = trainer.evaluate()
    loss = res.get("eval_loss", None)
    if loss is not None:
        print("Perplexity:", math.exp(loss))
else:
    print("No eval dataset available, skipping perplexity.")

# 9) Generate
prompt = "Artificial intelligence is"
inputs = tok(prompt, return_tensors="pt")
out = model.generate(
    **inputs, max_new_tokens=50, do_sample=True, top_p=0.9, temperature=0.8
)
print("\n=== Generation ===")
print(tok.decode(out[0], skip_special_tokens=True))

# 10) Save LoRA adapter
model.save_pretrained("out-lora")
tok.save_pretrained("out-lora")
print("\nSaved adapter to out-lora/")

"""
Transformer-based models like GPT-2 generate text using self-attention, predicting the next word from context, while DistilGPT-2 offers a lighter version for limited resources. 
Fine-tuning adapts these models to specific tasks, and LoRA (Low-Rank Adaptation) makes it efficient by training small low-rank matrices instead of full weights. 
The workflow includes dataset prep, model loading, LoRA application, fine-tuning, and evaluation using perplexity, where lower values mean better predictions. 
Tools include Hugging Face Transformers, PEFT/LoRA, Google Colab, and Hugging Face Datasets.
"""