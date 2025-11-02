#!pip install diffusers torch torchvision --quiet
import torch
from diffusers import DDPMPipeline
import matplotlib.pyplot as plt

# Load model
pipe = DDPMPipeline.from_pretrained("1aurent/ddpm-mnist")
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = pipe.to(device)

# Custom visualization for same starting noise
def visualize_same_denoising(pipe, steps_to_show=[1, 2, 3, 4, 5, 6, 7, 8, 9]):
    fig, axs = plt.subplots(1, len(steps_to_show), figsize=(15, 3))
    fig.suptitle("Same Digit: Noise → Clarity", fontsize=14, fontweight='bold')

    # Fix the random noise
    generator = torch.manual_seed(42)
    for i, step in enumerate(steps_to_show):
        with torch.no_grad():
            result = pipe(num_inference_steps=step, batch_size=1, generator=generator).images[0]
        axs[i].imshow(result.convert("L"), cmap="gray")
        axs[i].set_title(f"Step {step}")
        axs[i].axis("off")
    plt.show()

visualize_same_denoising(pipe)

"""
Diffusion models are generative models that turn random noise into structured data through a learned denoising process, involving forward diffusion (adding noise) and reverse denoising (removing noise). 
DDPMs (by Ho et al., 2020) use Gaussian noise and U-Net architectures to gradually reconstruct clean images. 
The MNIST dataset is ideal for testing these models due to its simplicity. 
Using pre-trained diffusion models enables efficient inference by iteratively denoising noise into clear images. 
With TensorFlow 2 and Google Colab, we can visualize diffusion steps using GPUs. 
These models power real-world systems like DALL·E 2, Stable Diffusion, and Imagen, influencing image, video, and data generation.
"""