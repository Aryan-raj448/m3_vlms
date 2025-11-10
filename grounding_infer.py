# grounding_infer.py
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import torch
import os

MODEL = "google/owlvit-base-patch32"

def draw_boxes(image, boxes, labels, scores):
    draw = ImageDraw.Draw(image)
    for b, lab, s in zip(boxes, labels, scores):
        x0, y0, x1, y1 = b
        draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
        draw.text((x0, y0-10), f"{lab}: {s:.2f}", fill="red")
    return image

def run_grounding(image_path, queries, threshold=0.2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = OwlViTProcessor.from_pretrained(MODEL)
    model = OwlViTForObjectDetection.from_pretrained(MODEL).to(device)

    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=queries, images=image, return_tensors="pt").to(device)
    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])  # (h,w)
    results = processor.post_process_object_detection(outputs=outputs, threshold=threshold, target_sizes=target_sizes)[0]
    boxes = results["boxes"].tolist()
    labels = [queries[i] for i in results["labels"].tolist()]
    scores = results["scores"].tolist()
    img_with = draw_boxes(image.copy(), boxes, labels, scores)
    base, ext = os.path.splitext(image_path)
    out_file = f"{base}_boxes{ext}"    
    img_with.save(out_file)
    print("Saved:", out_file)
    return boxes, labels, scores

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python grounding_infer.py <image.png> \"query1;query2;query3\"")
        sys.exit(1)
    image_path = sys.argv[1]
    queries = sys.argv[2].split(";")
    run_grounding(image_path, queries)
