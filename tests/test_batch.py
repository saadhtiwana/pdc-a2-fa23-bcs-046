"""Batch CSV edge cases for kaggle/train.py. Run: python tests/test_batch.py (needs torch, torchvision)."""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "kaggle"))
from train import read_batch

tmp = Path(tempfile.mkdtemp())
classes = {"apple_pie": 0, "waffles": 1}
for c in classes:
    (tmp / c).mkdir()
    for i in range(1000):
        (tmp / c / f"{i}.jpg").touch()
everything = [(f"{c}/{i}", c) for c in classes for i in range(1000)]


def check(name, raw, want, exclude=()):
    p = tmp / "b.csv"
    p.write_bytes(raw)
    assert read_batch(p, tmp, classes, set(exclude)) == want, name
    print("PASS ", name)


A, W = ("apple_pie/1", "apple_pie"), ("waffles/2", "waffles")
check("plain", b"image_id,label\napple_pie/1,apple_pie\nwaffles/2,waffles\n", [A, W])
check("CRLF, no newline at the end", b"image_id,label\r\napple_pie/1,apple_pie\r\nwaffles/2,waffles", [A, W])
check("BOM", b"\xef\xbb\xbfimage_id,label\napple_pie/1,apple_pie\n", [A])
check("spaces around values and header", b"image_id , label \n apple_pie/1 , apple_pie  \n", [A])
check("duplicate rows", b"image_id,label\napple_pie/1,apple_pie\napple_pie/1,apple_pie\n", [A])
check("extra columns, other order", b"id,label,image_id,note\n7,apple_pie,apple_pie/1,hi\n", [A])
check("empty lines and short rows", b"image_id,label\n\napple_pie/1,apple_pie\n\n,\nwaffles/2\n\n", [A])
check("class comes from label, not the path", b"image_id,label\nwaffles/2,apple_pie\n", [("waffles/2", "apple_pie")])
check("test.txt image is refused", b"image_id,label\napple_pie/1,apple_pie\nwaffles/2,waffles\n", [A], ["waffles/2"])
check("test image behind a disguised path", b"image_id,label\nwaffles//2,waffles\nwaffles/./2,waffles\n../x/waffles/2,waffles\napple_pie/1,apple_pie\n", [A], ["waffles/2"])
check("unknown class or missing image", b"image_id,label\npizza/1,pizza\nwaffles/9999,waffles\nwaffles/2,waffles\n", [W])
for n in (10, 1500):
    rows = everything[:n]  # ids that are in no train.txt: only the image has to exist
    check(f"{n} rows", ("image_id,label\n" + "".join(f"{x},{c}\n" for x, c in rows)).encode(), rows)
