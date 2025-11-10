# inference.py
import sys
from PIL import Image
import torch
# from transformers import Blip2Processor, Blip2ForConditionalGeneration
from grounding_infer import run_grounding  # reuse function
from transformers import AutoProcessor, AutoModelForVision2Seq  # or a class appropriate for the model

# BLIP_MODEL = "./blip2-lora-rsicd"  # or "Salesforce/blip2-flan-t5-xl"
BLIP_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
def load_blip(model_id=BLIP_MODEL):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # processor = Blip2Processor.from_pretrained(model_id)
    # model = Blip2ForConditionalGeneration.from_pretrained(model_id).to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(model_id).to(device)

    return processor, model, device

def caption_image(processor, model, device, image_path):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    out_ids = model.generate(**inputs, max_new_tokens=80)
    caption = processor.decode(out_ids[0], skip_special_tokens=True)
    return caption

def vqa_image(processor, model, device, image_path, question):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, text=question, return_tensors="pt").to(device)
    out_ids = model.generate(**inputs, max_new_tokens=32)
    answer = processor.decode(out_ids[0], skip_special_tokens=True)
    return answer

if __name__ == "__main__":
    # sample CLI
    # python inference.py caption sample.png
    # python inference.py vqa sample.png "How many roads?"
    # python inference.py ground sample.png "building;road"
    if len(sys.argv) < 3:
        print("Usage: python inference.py <task> <image> [question/queries]")
        sys.exit(1)
    task = sys.argv[1]
    image = sys.argv[2]
    if task == "ground":
        queries = sys.argv[3] if len(sys.argv) > 3 else "building;road;river"
        run_grounding(image, queries.split(";"))
    else:
        processor, model, device = load_blip()
        if task == "caption":
            print("Caption:", caption_image(processor, model, device, image))
        elif task == "vqa":
            q = sys.argv[3] if len(sys.argv) > 3 else input("Question: ")
            print("Answer:", vqa_image(processor, model, device, image, q))
        else:
            print("Unknown task")
