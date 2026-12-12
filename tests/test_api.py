"""Edge cases of the running app. Usage: python tests/test_api.py http://host:8000 (needs numpy, pillow, requests)."""
import io, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

URL = sys.argv[1]


def picture(size, mode="RGB", fmt="JPEG"):
    noise = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).resize(size).convert(mode).save(buf, fmt)
    return buf.getvalue()


def send(data, field="image"):
    return requests.post(URL + "/predict", files={field: data}, timeout=120)


def check(name, r, code):
    ok = r.status_code == code and (code != 200 or (set(r.json()) == {"label", "confidence"} and 0 <= r.json()["confidence"] <= 1))
    print("PASS " if ok else "FAIL ", name, r.status_code, r.text[:80])
    assert ok


check("JPEG", send(picture((512, 384))), 200)
check("PNG", send(picture((512, 384), fmt="PNG")), 200)
check("PNG with transparency", send(picture((300, 300), "RGBA", "PNG")), 200)
check("palette PNG", send(picture((300, 300), "P", "PNG")), 200)
check("grayscale JPEG", send(picture((512, 384), "L")), 200)
check("CMYK JPEG", send(picture((512, 384), "CMYK")), 200)
check("tiny 1x1 image", send(picture((1, 1), fmt="PNG")), 200)
check("12-megapixel photo", send(picture((4000, 3000))), 200)
check("very long image 20x20000", send(picture((20, 20000), fmt="PNG")), 200)
check("100-megapixel image is refused", send(picture((10000, 10000))), 400)
check("text file", send(b"not an image"), 400)
check("empty file", send(b""), 400)
check("cut-off JPEG", send(picture((512, 384))[:2000]), 400)
check("wrong field name", send(picture((64, 64)), "file"), 422)
check("no file", requests.post(URL + "/predict", timeout=30), 422)
t, data = time.time(), picture((512, 512))
with ThreadPoolExecutor(20) as ex:
    answers = list(ex.map(lambda _: send(data), range(60)))
assert all(r.status_code == 200 for r in answers) and len({r.text for r in answers}) == 1
print(f"PASS  60 requests, 20 at a time, same answer, {time.time() - t:.1f}s")
assert requests.get(URL + "/accuracy", timeout=10).status_code == 200
print("PASS  app still answers /accuracy")
