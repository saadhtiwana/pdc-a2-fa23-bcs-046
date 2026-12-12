"""Food-101 training on Kaggle GPU T4 x2 (PyTorch DDP). One script, three modes:
  first   - no model.pt in the checkpoint dataset: ImageNet ResNet-50, all of train.txt
  retrain - model.pt exists: 5 more epochs on the new batch + 30,000 random train.txt images
  bench   - MODE = "bench": time one full epoch on 1 GPU and one on 2 GPUs
The app imports load_image / to_input / build_model from this file, so serving uses
exactly the same preprocessing as the test evaluation here."""
import csv, json, math, os, random, re, shutil, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

MODE = "auto"  # "auto" = first/retrain, "bench" = speedup test
STUDENT_ID = "FA23-BCS-046"
LOCAL = os.environ.get("A2_LOCAL")  # only for a small CPU test on my laptop
INPUT = Path(LOCAL, "input") if LOCAL else Path("/kaggle/input")
WORK = Path(LOCAL, "working") if LOCAL else Path("/kaggle/working")
CACHE_FILE = Path(LOCAL or "/tmp", "images.u8")

STORE, CROP = 288, 256  # cached image size / network input
BATCH = 8 if LOCAL else 96  # per GPU
FIRST_EPOCHS, MIN_EPOCHS, MAX_MINUTES = (2, 2, 80) if LOCAL else (20, 15, 80)
RETRAIN_EPOCHS, REPLAY = 5, 30_000
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------- shared with the app ----------
def load_image(src):
    """JPEG -> RGB, centre square, resized to 288x288, uint8."""
    img = Image.open(src).convert("RGB")
    side = min(img.size)
    l, t = (img.width - side) / 2, (img.height - side) / 2
    return np.asarray(img.resize((STORE, STORE), Image.BILINEAR, box=(l, t, l + side, t + side)))


def normalise(x):
    """uint8 NHWC -> normalised float NCHW."""
    x = x.permute(0, 3, 1, 2).float().div_(255)
    return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)


def to_input(x):
    """Eval preprocessing: centre crop 256 + normalise."""
    o = (STORE - CROP) // 2
    return normalise(x[:, o:o + CROP, o:o + CROP])


def build_model(n_classes, weights=None):
    model = resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, n_classes)
    return model


# ---------- data ----------
def find_inputs():
    """Dataset folders are nested, so look for them instead of hard-coding paths."""
    images = data = ckpt = None
    for d, dirs, files in os.walk(INPUT):
        if "__MACOSX" in dirs:
            dirs.remove("__MACOSX")  # junk copy of the folder tree inside the dataset
        if "images" in dirs:
            if Path(d, "images", "apple_pie").is_dir():
                images = images or Path(d, "images")
            dirs.remove("images")  # don't walk 101,000 files
        if "latest_batch.txt" in files:
            data = Path(d)
        if "model.pt" in files:
            ckpt = Path(d)
    assert images and data, f"missing inputs: images={images} data={data}"
    return images, data, ckpt


def _decode(job):
    i, path, total = job
    cache = np.memmap(CACHE_FILE, np.uint8, "r+", shape=(total, STORE, STORE, 3))
    cache[i] = load_image(path)


def build_cache(images, ids):
    """Decode every JPEG once; epochs then read raw pixels from local disk."""
    t, n = time.time(), len(ids)
    need = n * STORE * STORE * 3
    free = shutil.disk_usage(CACHE_FILE.parent).free
    print(f"caching {n} images: {need / 1e9:.1f} GB, free disk {free / 1e9:.1f} GB", flush=True)
    assert free > need, "not enough disk for the image cache"
    with open(CACHE_FILE, "wb") as f:
        f.truncate(need)
    with Pool(8 if LOCAL else 32) as pool:  # more than 4 CPUs: workers mostly wait for the slow /kaggle/input disk
        for k, _ in enumerate(pool.imap_unordered(
                _decode, ((i, images / f"{x}.jpg", n) for i, x in enumerate(ids)), chunksize=64), 1):
            if k % 20_000 == 0:
                print(f"  {k}/{n} decoded, {time.time() - t:.0f}s", flush=True)
    print(f"cache ready in {time.time() - t:.0f}s", flush=True)


class Batches(torch.utils.data.Dataset):
    """One item = one whole batch, copied straight from the cache."""
    def __init__(self, labels, index, size):
        self.labels, self.size = labels, size
        self.chunks = [index[i:i + size] for i in range(0, len(index), size)]

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        if i >= len(self):
            raise IndexError
        idx = np.sort(self.chunks[i])
        cache = np.memmap(CACHE_FILE, np.uint8, "r", shape=(len(self.labels), STORE, STORE, 3))
        return torch.from_numpy(cache[idx]), torch.from_numpy(self.labels[idx])


def loader(labels, index, size):
    return torch.utils.data.DataLoader(Batches(labels, index, size), batch_size=None,
                                       num_workers=2, pin_memory=not LOCAL, prefetch_factor=4)


def augment(x):
    """Random resized crop + flip + brightness/contrast, done on the GPU."""
    n, r = len(x), lambda lo, hi: torch.empty(len(x), device=x.device).uniform_(lo, hi)
    area, ratio = r(0.35, 1), torch.exp(r(math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    flip, zero = (r(0, 1) < 0.5).float() * 2 - 1, torch.zeros(n, device=x.device)
    theta = torch.stack([torch.stack([w * flip, zero, (1 - w) * r(-1, 1)], 1),
                         torch.stack([zero, h, (1 - h) * r(-1, 1)], 1)], 1)
    grid = F.affine_grid(theta, (n, 3, CROP, CROP), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    return x * r(0.8, 1.2).view(-1, 1, 1, 1) + r(-0.2, 0.2).view(-1, 1, 1, 1)


# ---------- training (one process per GPU) ----------
def worker(rank, world, job):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(job["port"]))
    cuda = not LOCAL
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    dev = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(rank)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    classes, labels, n_train = job["classes"], job["labels"], job["n_train"]
    if job["ckpt"]:
        model = build_model(len(classes))
        model.load_state_dict(torch.load(job["ckpt"], map_location="cpu", weights_only=True)["state_dict"])
    else:
        model = build_model(len(classes), ResNet50_Weights.IMAGENET1K_V2)
    model = model.to(dev, memory_format=torch.channels_last)
    ddp = DDP(model, device_ids=[rank] if cuda else None)

    head = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.SGD([{"params": body, "mult": 1.0}, {"params": head, "mult": job["head_mult"]}],
                          lr=job["lr"], momentum=0.9, weight_decay=1e-4, nesterov=True)
    scaler = torch.amp.GradScaler(dev.type, enabled=cuda)
    amp = lambda: torch.autocast(dev.type, torch.float16, enabled=cuda)

    epochs, steps, step = job["epochs"], math.ceil(math.ceil(n_train / world) / BATCH), 0
    say(f"world_size={world} images/epoch={n_train} steps/epoch={steps} batch/GPU={BATCH}")
    ep = 0
    while ep < epochs:
        t = time.time()
        order = np.random.default_rng(1000 + ep).permutation(n_train)
        order = np.resize(order, math.ceil(n_train / world) * world)[rank::world]  # same length per rank
        ddp.train()
        total_loss = torch.zeros((), device=dev)
        for x, y in loader(labels, order, BATCH):
            p = step / (epochs * steps)
            lr = job["lr"] * min(1, (step + 1) / max(1, job["warmup"] * steps)) * 0.5 * (1 + math.cos(math.pi * p))
            for g in opt.param_groups:
                g["lr"] = lr * g["mult"]
            x = augment(normalise(x.to(dev, non_blocking=True))).contiguous(memory_format=torch.channels_last)
            with amp():
                loss = F.cross_entropy(ddp(x), y.to(dev, non_blocking=True), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.detach()
            step += 1
        loss = (total_loss / steps).item()  # .item() also waits for the GPU to finish
        dist.barrier()
        train_s = time.time() - t
        if job["bench"]:
            say(f"BENCH epoch on {world} GPU(s): {train_s:.1f}s ({n_train / train_s:.0f} images/s)")
            if rank == 0:
                Path(job["result"]).write_text(str(train_s))
            break

        ddp.eval()
        hits = torch.zeros(2, device=dev)
        with torch.no_grad(), amp():
            for x, y in loader(labels, np.arange(n_train, len(labels))[rank::world], BATCH * 2):
                x = to_input(x.to(dev, non_blocking=True)).contiguous(memory_format=torch.channels_last)
                hits[0] += (model(x).argmax(1) == y.to(dev)).sum()
                hits[1] += len(y)
        dist.all_reduce(hits)
        acc = (hits[0] / hits[1]).item()
        ep += 1
        say(f"epoch {ep}/{epochs} loss={loss:.3f} test_acc={acc:.4f} "
            f"train={train_s:.0f}s total={(time.time() - job['t0']) / 60:.1f}min")
        if ep == 1 and job["first"]:  # keep the first run inside the 30-90 min window
            per_epoch = time.time() - t
            left = job["t0"] + MAX_MINUTES * 60 - time.time()
            new = torch.tensor(max(MIN_EPOCHS, min(epochs, 1 + int(left / per_epoch))), device=dev)
            dist.broadcast(new, 0)
            if new.item() != epochs:
                epochs = new.item()
                say(f"slow GPUs: using {epochs} epochs")

    if rank == 0 and not job["bench"]:
        state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save({"state_dict": state, "classes": classes}, WORK / "model.pt")
        Path(job["result"]).write_text(json.dumps({"accuracy": round(acc, 4), "tested": int(hits[1])}))
    dist.barrier()
    dist.destroy_process_group()


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip()]


def read_batch(path, images, classes, exclude):
    """Rows of a batch CSV as (image_id, label). The class always comes from the label column."""
    rows, skipped = {}, []
    with open(path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig also accepts a BOM
        reader = csv.DictReader(f, skipinitialspace=True)
        reader.fieldnames = [(n or "").strip().lower() for n in reader.fieldnames or []]
        for r in reader:
            x, label = (r.get("image_id") or "").strip(), (r.get("label") or "").strip()
            # strict id format, so "a//1" or "../" cannot hide a test image from the exclude check
            if label in classes and re.fullmatch(r"[a-z_]+/[0-9]+", x) and x not in exclude and (images / f"{x}.jpg").is_file():
                rows[x, label] = None  # a dict drops duplicates and keeps the order
            else:
                skipped.append((x, label))
    print(f"{path.name}: {len(rows)} usable rows, {len(skipped)} skipped {skipped[:5]}")
    return list(rows)


def main():
    t0 = time.time()
    gpus = torch.cuda.device_count()
    print("torch", torch.__version__, "| GPU count:", gpus, "| CPUs:", os.cpu_count())
    for i in range(gpus):
        print(f"  GPU {i}:", torch.cuda.get_device_name(i))
    if not LOCAL:
        assert gpus == 2, "this run needs the GPU T4 x2 accelerator"
    world = 2
    WORK.mkdir(exist_ok=True)

    images, data, ckpt = find_inputs()
    train, test = read_ids(data / "train.txt"), read_ids(data / "test.txt")
    classes = sorted({x.split("/")[0] for x in train})
    cls = {c: i for i, c in enumerate(classes)}
    assert not set(train) & set(test), "train/test overlap"
    batch = (data / "latest_batch.txt").read_text().strip()
    rows = [(x, x.split("/")[0]) for x in train]
    print(f"images={images} data={data} checkpoint={ckpt} latest_batch={batch}")
    print(f"classes={len(classes)} train={len(train)} test={len(test)}")

    bench = MODE == "bench"
    first = not bench and ckpt is None
    old = {}
    if not bench and not first:
        old = json.loads((ckpt / "metrics.json").read_text())
        assert batch != "none", "model.pt exists but there is no batch to train on"
        new = read_batch(data / f"{batch}.csv", images, cls, set(test))
        assert new, f"{batch}.csv has no usable rows"
        replay = random.Random(f"{batch}-{old['model_version']}").sample(rows, min(REPLAY, len(rows)))
        rows = new + replay
        print(f"RETRAIN on {batch}: {len(new)} new rows + {len(replay)} train.txt images, old model {old}")
    print("MODE:", "bench" if bench else "first" if first else "retrain", flush=True)

    ids = [x for x, _ in rows] + ([] if bench else test)
    labels = np.array([cls[c] for _, c in rows] + ([] if bench else [cls[x.split("/")[0]] for x in test]))
    build_cache(images, ids)

    result = CACHE_FILE.with_name("result.txt")
    job = dict(classes=classes, labels=labels, n_train=len(rows), t0=t0, first=first, bench=bench,
               ckpt=str(ckpt / "model.pt") if old else None, result=str(result), port=29500,
               epochs=RETRAIN_EPOCHS if old else FIRST_EPOCHS, lr=0.002 if old else 0.03,
               head_mult=1.0 if old else 5.0, warmup=0 if old else 1)
    if not old:
        ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)  # download once, before the GPU processes start
    spawn = lambda n: torch.multiprocessing.spawn(worker, (n, job), nprocs=n)
    if bench:
        secs = {}
        for n in (1, 2):
            job["port"] += 1
            spawn(n)
            secs[n] = float(result.read_text())
        out = {"epoch_seconds_1gpu": round(secs[1], 1), "epoch_seconds_2gpu": round(secs[2], 1),
               "speedup": round(secs[1] / secs[2], 2)}
        (WORK / "bench.json").write_text(json.dumps(out, indent=2))
        print("BENCH RESULT:", out)
        return

    spawn(world)
    res = json.loads(result.read_text())
    assert res["tested"] == len(test)
    minutes = round((time.time() - t0) / 60, 1)
    metrics = {
        "accuracy": res["accuracy"],
        "model_version": "build-0",  # Jenkins overwrites this on a retrain
        "trained_on_batch": "none" if first else batch,
        "gpus": gpus if first else old["gpus"],  # these two describe the first full run
        "train_minutes": minutes if first else old["train_minutes"],
        "student_id": STUDENT_ID,
    }
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if (data / "run_id.txt").is_file():  # lets Jenkins check that this output belongs to its build
        shutil.copy(data / "run_id.txt", WORK / "run_id.txt")
    print(f"this run took {minutes} min on {gpus} GPUs")
    print("METRICS:", json.dumps(metrics))


if __name__ == "__main__":
    main()
