"""
inference.py - how the live endpoint answers "what is in this photo?".

WHERE THIS RUNS
    Inside the SageMaker endpoint (an always-on ml.m5.large computer).
    SageMaker's Hugging Face container calls the four functions below, in order,
    for every request. You never call them yourself.

        request ──> input_fn ──> predict_fn ──> output_fn ──> response
                       (model_fn runs once, when the endpoint starts)

ANALOGY
    model_fn   = the shop opens in the morning and the expert sits down at the desk
    input_fn   = the receptionist unpacks the parcel (JSON or raw image bytes)
    predict_fn = the expert looks at the photo and writes down the top 5 guesses
    output_fn  = the receptionist packs the answer back into JSON
"""

import base64
import io
import json
from urllib.parse import urlparse

import boto3
import torch
from PIL import Image
from transformers import AutoImageProcessor
from transformers import AutoModelForImageClassification


def model_fn(model_dir):
    """Runs ONCE when the endpoint starts: load the trained model from model.tar.gz."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # our endpoint is CPU-only
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()  # "exam mode": no learning, just answering
    return {"model": model, "processor": processor, "device": device}


def input_fn(input_data, content_type):
    """Turn the incoming request into a Python dict.

    Accepts JSON like {"image": "<base64 text>"} or raw image bytes (image/jpeg, image/png ...).
    """
    content_type = (content_type or "application/json").split(";")[0].strip().lower()
    if content_type == "application/json":
        if isinstance(input_data, bytes):
            input_data = input_data.decode("utf-8")
        return json.loads(input_data)
    if content_type in {"image/jpeg", "image/jpg", "image/png", "image/webp", "application/x-image"}:
        return {"image_bytes": input_data}
    raise ValueError(f"Unsupported content type: {content_type}")


def _load_image(payload):
    """Get a PIL image from raw bytes, base64 text, or an s3:// path."""
    if "image_bytes" in payload:
        return Image.open(io.BytesIO(payload["image_bytes"])).convert("RGB")
    if "image" in payload:
        image_bytes = base64.b64decode(payload["image"])
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if "s3_uri" in payload:
        parsed = urlparse(payload["s3_uri"])
        if parsed.scheme != "s3":
            raise ValueError("s3_uri must start with s3://")
        obj = boto3.client("s3").get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return Image.open(obj["Body"]).convert("RGB")
    raise ValueError("Payload must contain one of: image, image_bytes, s3_uri")


def predict_fn(payload, bundle):
    """Classify one photo and return the best label, its confidence and the top-k list."""
    image = _load_image(payload)
    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    top_k = int(payload.get("top_k", 5))

    # Resize to 224x224 + normalise colours, exactly like during training
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits                   # 11 raw scores, one per bin
        probabilities = torch.softmax(logits, dim=-1)[0]  # turn scores into percentages that sum to 100%

    labels = model.config.id2label                        # {0: "aluminium", 1: "batteries", ...}
    top_count = min(top_k, probabilities.shape[0])
    top_probs, top_indices = torch.topk(probabilities, k=top_count)
    predicted_index = int(top_indices[0].item())
    predicted_label = labels[predicted_index]
    confidence = float(top_probs[0].item())               # e.g. 0.42 = "42% sure"

    top_predictions = [
        {"label": labels[int(index.item())], "label_id": int(index.item()), "probability": float(prob.item())}
        for prob, index in zip(top_probs, top_indices)
    ]

    return {
        "predicted_label": predicted_label,
        "predicted_label_id": predicted_index,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "height": image.height,
        "width": image.width,
    }


def output_fn(prediction, accept):
    """Send the answer back as JSON."""
    return json.dumps(prediction), "application/json"
