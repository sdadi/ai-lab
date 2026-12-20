"""
c4_photo_as_text.py - how a photo travels inside JSON: base64.

RUN:  python concepts/c4_photo_as_text.py      (standard Python only, no AWS, free)

THE IDEA
    JSON can only carry text. A photo is bytes (any value 0-255, many of them unprintable).
    base64 rewrites every 3 bytes as 4 safe letters (A-Z a-z 0-9 + /), so the photo fits
    inside a JSON string:  {"image": "/9j/4AAQSkZJRgABAQ..."}
    The other side decodes the letters back into the exact same bytes.
    Cost: the text is about 4/3 of the photo's size (a 300 KB photo becomes ~400 KB).
"""
import base64
import json
import random

# Every JPEG file starts with the bytes FF D8 FF. Here: a fake 300 KB "photo".
photo_bytes = b"\xff\xd8\xff\xe0" + random.Random(42).randbytes(300_000)

as_text = base64.b64encode(photo_bytes).decode("utf-8")       # what the notebook / Lambda do
payload = json.dumps({"image": as_text, "content_type": "image/jpeg"})

print("photo starts with bytes :", photo_bytes[:4])
print("base64 text starts with :", as_text[:12], " <- every JPEG starts with '/9j/'")
print(f"photo size   : {len(photo_bytes):>8,} bytes")
print(f"base64 size  : {len(as_text):>8,} characters  (x{len(as_text)/len(photo_bytes):.2f})")
print(f"JSON payload : {len(payload):>8,} characters")
print("payload preview:", payload[:60] + "...")

# The receiving side (inference.py's _load_image) turns the text back into bytes
received = json.loads(payload)
decoded = base64.b64decode(received["image"])
print("decoded bytes identical to the original photo?", decoded == photo_bytes)
