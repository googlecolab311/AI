# Import modules
import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
"CompVis/stable-diffusion-v1-4", torch_dtype= torch.float16 if device=="cuda" else torch.float32
).to(device)

# Text prompt
prompt = "A cute bird is flying in the sky and enjoying the scenery."

# Generate image
with torch.autocast("cuda") if device == "cuda" else torch.no_grad(): image= pipe(prompt).images[0]

# Show image
image.save("output.png")
plt.imshow(image)
plt.axis("off")
plt.title("Generated Image")
plt.show()

"""
CLIP: A model by OpenAI that learns joint representations of images and text using contrastive learning.
CLIP-Guided Diffusion Models: Diffusion-based image generators steered by CLIP to align visuals with text prompts.
Text-to-Image Process: Starts with noise, refines iteratively using CLIP similarity until a coherent image forms.
Evaluation: Done via human visual judgment or FID score (lower = better).
Industry Use: Powers systems like Stable Diffusion, DALL·E 2, Midjourney, etc.
"""