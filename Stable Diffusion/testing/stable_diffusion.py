from diffusers import AutoencoderKL, StableDiffusionPipeline
import torch

print("starting_process")
# 1. Define the model identifiers
# The main Stable Diffusion model you want to use (e.g., Stable Diffusion 1.5)
model_id = "runwayml/stable-diffusion-v1-5"
# The specific VAE model you want to use from Stability AI
vae_id = "stabilityai/sd-vae-ft-mse"

# 2. Load the pre-trained VAE
# This downloads and caches the VAE model from the Hugging Face Hub.
# We specify torch_dtype=torch.float16 for better performance on modern GPUs.
vae = AutoencoderKL.from_pretrained(
    vae_id,
    torch_dtype=torch.float16
)

# 3. Load your main Stable Diffusion pipeline
# Here, we load the base pipeline and explicitly tell it to use our custom VAE.
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    vae=vae, # This is the key step to replace the default VAE
    torch_dtype=torch.float16
)

# 4. Move the pipeline to the GPU for faster inference
pipe = pipe.to("cuda")

# 5. Generate an image with the pipeline using the custom VAE
prompt = "a photorealistic portrait of a cat wearing a wizard hat"
image = pipe(prompt).images[0]

# 6. Save the generated image
image.save("cat_with_wizard_hat.png")

print("Image generated and saved successfully!")