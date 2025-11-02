from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import time
import psutil
import os
import torch.nn.utils.prune as prune

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")
model.eval()


def measure_inference(model, text="This is a test sentence."):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        start = time.time()
        outputs = model(**inputs)
        end = time.time()

    mem_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    print(f"Inference time: {end - start:.4f} sec")
    print(f"Memory usage: {mem_usage:.2f} MB")


print("⬛ Baseline:")
measure_inference(model)

# Quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
print("⬛ After Quantization:")
measure_inference(quantized_model)

# Pruning linear layers
for name, module in quantized_model.named_modules():
    if isinstance(module, torch.nn.Linear):
        prune.l1_unstructured(module, name='weight', amount=0.3)
        prune.remove(module, 'weight')

print("⬛ After Quantization + Pruning:")
measure_inference(quantized_model)


def print_model_size(model, name):
    torch.save(model.state_dict(), f"{name}.pt")
    size_mb = os.path.getsize(f"{name}.pt") / 1024 ** 2
    print(f"{name} size: {size_mb:.2f} MB")


print_model_size(model, "baseline")
print_model_size(quantized_model, "optimized")


"""
Model optimization reduces a neural network's size and computation needs while maintaining accuracy, enabling faster and more efficient deployment. 
Key methods include pruning (removing less important weights or neurons) and quantization (reducing weight precision from 32-bit to 8-bit). 
The workflow involves pruning, quantizing, and comparing model size and inference time before and after optimization. 
It enhances deployability, speed, energy efficiency, and scalability, making models suitable for real-time and edge AI applications.
"""