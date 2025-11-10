# inference.py
import sys
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from huggingface_hub import login
from grounding_infer import run_grounding  # reuse function

# Replace "YOUR_HUGGING_FACE_TOKEN" with the token you copied
login(token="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")
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"  # use -256 for faster inference

def load_model(model_id=MODEL_ID):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_id} on {device}...")
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model.to(device)
    return model, processor, device


def generate(model, processor, device, image_path, prompt="Describe this image."):
    image = Image.open(image_path).convert("RGB")
    if "<image>" not in prompt:
        prompt = f"<image>\n{prompt}"
    # 🔧 Fix: wrap both text and image in lists
    inputs = processor(
        text=[prompt],
        images=[image],
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=150)

    # Decode and return text
    return processor.batch_decode(output, skip_special_tokens=True)[0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path> <query_text>")
        print("Example: python inference.py test.jpg 'Find the cat'")
        sys.exit(1)

    image_path = sys.argv[1]
    query_text = sys.argv[2]

    # Load model + image
    model, processor, device = load_model()
    # image = Image.open(image_path).convert("RGB")

    # 1️⃣ SmolVLM reasoning
    response = generate(model, processor, device, image_path, query_text)
    print("\n🧠 SmolVLM Output:")
    print(response)

    # 2️⃣ Grounding: locate objects
    print("\n🔍 Running grounding...")
    boxes = run_grounding(image_path, query_text)
    print(f"Found {len(boxes)} objects")

