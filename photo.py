import torch
from diffusers import AutoPipelineForInpainting
from PIL import Image
import matplotlib.pyplot as plt

pipe = AutoPipelineForInpainting.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16
).to("cuda")

image = Image.open("image1.jpg").convert("RGB")
mask_image = Image.open("image1.jpg").convert("L")

prompt = "Red roses garden along with birds in the sky"

result = pipe(
    prompt=prompt,
    image=image,
    mask_image=mask_image
).images[0]

plt.figure(figsize=(7,5))
plt.imshow(result)
plt.axis("off")
plt.show()
