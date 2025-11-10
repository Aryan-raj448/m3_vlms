# train_caption_lora.py
import os
from datasets import load_dataset
from transformers import Blip2ForConditionalGeneration, Blip2Processor, Seq2SeqTrainer, Seq2SeqTrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
import torch
from PIL import Image

MODEL_ID = "Salesforce/blip2-flan-t5-xl"  # change to smaller model if GPU memory limited

def preprocess_batch(examples, processor, max_target_length=64):
    images = [Image.open(p).convert("RGB") if os.path.exists(p) else Image.open(Image.fromarray(p)).convert("RGB") for p in examples["image_path"]]
    captions = [c[0] if isinstance(c, list) else c for c in examples.get("caption", examples.get("captions", [""]))]
    inputs = processor(images=images, text=captions, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
    labels = processor.tokenizer(captions, padding="max_length", truncation=True, max_length=max_target_length).input_ids
    inputs["labels"] = torch.tensor(labels)
    return inputs

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    print("Loading model and processor...")
    processor = Blip2Processor.from_pretrained(MODEL_ID)
    model = Blip2ForConditionalGeneration.from_pretrained(MODEL_ID, device_map="auto", load_in_8bit=True)
    # Apply LoRA
    peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "k_proj"], lora_dropout=0.05)
    model = get_peft_model(model, peft_config)

    # Use RSICD via HF datasets (you can also load local)
    print("Loading RSICD sample...")
    ds = load_dataset("nateraw/rsicd")
    # Use small subset for quick demo
    ds_train = ds["train"].select(range(500))
    ds_val = ds["test"].select(range(100))

    # preprocess function wrapper
    def map_fn(ex):
        # HF RSICD gives 'image' as an URL; for speed on offline, user should download images and provide 'image_path'
        # For HF demo we use image bytes if present
        caption = ex["caption"] if "caption" in ex else ex.get("captions", [""])[0]
        image = ex.get("image")
        # convert PIL image to bytes path: the HF dataset returns PIL image object sometimes
        image_path = ex.get("image")  # this will be PIL.Image.Image in HF dataset
        return {"image_path": image_path, "caption": [caption]}

    ds_train = ds_train.map(map_fn)
    ds_val = ds_val.map(map_fn)

    # Trainer needs a Dataset that returns tensors; we will collate in data collator
    from transformers import default_data_collator

    training_args = Seq2SeqTrainingArguments(
        output_dir="./blip2-lora-rsicd",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        predict_with_generate=True,
        evaluation_strategy="epoch",
        num_train_epochs=1,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        remove_unused_columns=False,
        push_to_hub=False
    )

    # Custom data collator using processor for images
    def collate_fn(batch):
        images = [item["image_path"] for item in batch]
        captions = [item["caption"][0] for item in batch]
        inputs = processor(images=images, text=captions, return_tensors="pt", padding=True).to(device)
        # labels handled by model.generate during trainer? For seq2seq trainer, set labels manually:
        labels = processor.tokenizer(captions, padding=True, truncation=True, return_tensors="pt").input_ids
        inputs["labels"] = labels.to(device)
        return inputs

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=collate_fn,
        tokenizer=processor.text_processor if hasattr(processor, "text_processor") else processor.tokenizer
    )

    print("Starting training...")
    trainer.train()
    print("Saving...")
    trainer.save_model("./blip2-lora-rsicd")

if __name__ == "__main__":
    main()
