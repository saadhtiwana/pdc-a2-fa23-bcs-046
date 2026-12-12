"""Does what the grading script does and prints PASS/FAIL per rubric line.

  python tools/grader_sim.py                     only the checks, nothing is pushed
  python tools/grader_sim.py --batch batch_02    also pushes data/batch_02.csv and follows the Jenkins build

The 200 /predict images are sent from a CPU-only Kaggle kernel, because the images stay on Kaggle.
Test batches come from my own train.txt. batch_01 is the grader's name and is refused here."""
import argparse, json, random, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT, OWNER, REPO = "FA23-BCS-046", "saadhtiwana", "pdc-a2-fa23-bcs-046"
IMAGE, APP = f"{OWNER}/fa23-bcs-046-food101", "http://54.165.14.97:8000"
JOB = "http://54.165.14.97:8080/job/pdc-a2-retrain"
KEYS = {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}
results = []

PREDICT = '''
import json, os, random, time
from concurrent.futures import ThreadPoolExecutor
import requests
APP, NONCE = "%s", "%s"
for d, ds, fs in os.walk("/kaggle/input"):
    if "__MACOSX" in ds: ds.remove("__MACOSX")
    if "images" in ds: images = os.path.join(d, "images"); ds.remove("images")
    if "latest_batch.txt" in fs: data = d
test = open(data + "/test.txt").read().split()
classes = {x.split("/")[0] for x in open(data + "/train.txt").read().split()}
ids = random.Random(NONCE).sample(test, 200)
def ask(x):
    with open(f"{images}/{x}.jpg", "rb") as f:
        r = requests.post(APP + "/predict", files={"image": f}, timeout=60)
    r.raise_for_status(); r = r.json()
    return r["label"] == x.split("/")[0], r["label"] in classes and 0 <= r["confidence"] <= 1
t = time.time()
with ThreadPoolExecutor(4) as ex: res = list(ex.map(ask, ids))
out = {"nonce": NONCE, "accuracy": sum(a for a, _ in res) / 200, "valid": all(b for _, b in res), "seconds": round(time.time() - t)}
json.dump(out, open("/kaggle/working/result.json", "w")); print(out)
'''


def get(url, text=False):
    req = urllib.request.Request(url, headers={"User-Agent": "grader-sim", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode()
    return body if text else json.loads(body)


def check(line, ok, info=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {line}  {info}", flush=True)


def sh(*cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed: {r.stderr or r.stdout}")
    return r.stdout.strip()


def digests():
    tags = get(f"https://hub.docker.com/v2/repositories/{IMAGE}/tags?page_size=100")["results"]
    return {t["name"]: t["digest"] for t in tags}


def predict_200():
    nonce, slug = str(time.time_ns()), f"{OWNER}/pdc-a2-grader-test"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "grade.py").write_text(PREDICT % (APP, nonce))
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": slug, "title": "pdc-a2-grader-test", "code_file": "grade.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": ["dansbecker/food-101", f"{OWNER}/pdc-a2-data"]}))
        print(sh("kaggle", "kernels", "push", "-p", str(d)).splitlines()[-1])
        for _ in range(60):
            time.sleep(15)
            status = sh("kaggle", "kernels", "status", slug)
            if "ERROR" in status or "CANCEL" in status:
                return None
            if "COMPLETE" in status:
                subprocess.run(["kaggle", "kernels", "output", slug, "-p", str(d / "out"), "--force"], capture_output=True)
                f = d / "out" / "result.json"
                if f.is_file() and json.loads(f.read_text())["nonce"] == nonce:
                    return json.loads(f.read_text())
    return None


def check_app():
    m = get(APP + "/accuracy")
    print("/accuracy:", json.dumps(m))
    check("/accuracy has exactly the required keys", set(m) == KEYS)
    check("accuracy is a fraction and >= 0.70", isinstance(m["accuracy"], float) and 0.70 <= m["accuracy"] <= 1, m["accuracy"])
    check("student_id matches", m["student_id"] == STUDENT)
    check("gpus = 2 and train_minutes 30-90", m["gpus"] == 2 and 30 <= m["train_minutes"] <= 90, (m["gpus"], m["train_minutes"]))
    p = predict_200()
    check("/predict answered 200 test images with valid labels", p and p["valid"], p)
    if p:
        gap = abs(p["accuracy"] - m["accuracy"])
        check("/predict >= 0.65 and within 8 points", p["accuracy"] >= 0.65 and gap <= 0.08, f"{p['accuracy']:.3f}, gap {gap * 100:.1f}")
    return m


def push_batch(name, rows, messy):
    ids = [x for x in (ROOT / "train.txt").read_text().split("\n") if x]
    pick = random.Random(name).sample(ids, rows)
    lines = [f"{x},{x.split('/')[0]}" for x in pick]
    if messy:  # BOM, CRLF, an extra column, spaces, duplicates and empty lines
        lines = [f"{l} ,note" for l in lines] + [f"{l} ,note" for l in lines[:20]] + ["", ""]
        raw = "﻿image_id,label,extra\r\n" + "\r\n".join(lines) + "\r\n"
    else:
        raw = "image_id,label\n" + "\n".join(lines) + "\n"
    (ROOT / "data" / f"{name}.csv").write_bytes(raw.encode())
    sh("git", "add", f"data/{name}.csv")
    sh("git", "commit", "-m", f"Add {name}")
    sh("git", "push", "origin", "HEAD:main")
    return sh("git", "rev-parse", "HEAD")


def follow_build(sha, last):
    """Wait for the build that was started by this push, 60 minutes at most."""
    start, number = time.time(), None
    while time.time() - start < 3600:
        time.sleep(15)
        try:
            if number is None:
                for b in get(f"{JOB}/api/json?tree=builds[number,actions[lastBuiltRevision[SHA1]]]")["builds"]:
                    shas = [a["lastBuiltRevision"]["SHA1"] for a in b["actions"] if a.get("lastBuiltRevision")]
                    if b["number"] > last and sha in shas:
                        number = b["number"]
                        print(f"build #{number} started {time.time() - start:.0f}s after the push", flush=True)
            else:
                b = get(f"{JOB}/{number}/api/json?tree=building,result,duration")
                if not b["building"]:
                    return number, b["result"], b["duration"] / 60000, get(f"{JOB}/{number}/consoleText", text=True)
        except OSError as e:
            print("retrying:", e)
    return number, "TIMEOUT", 60, ""


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--batch"); a.add_argument("--rows", type=int, default=1000); a.add_argument("--messy", action="store_true")
    a = a.parse_args()
    if a.batch and (a.batch == "batch_01" or not re.fullmatch(r"batch_\d+", a.batch)):
        sys.exit("use a name like batch_02; batch_01 belongs to the grader")

    print("--- GitHub and Docker Hub")
    r = get(f"https://api.github.com/repos/{OWNER}/{REPO}")
    check("GitHub repo is public and has the right name", r["name"] == REPO and not r["private"])
    files = {f["path"] for f in get(f"https://api.github.com/repos/{OWNER}/{REPO}/git/trees/main?recursive=1")["tree"]}
    need = {f"config/{STUDENT}.json", "split.py", "kaggle/train.py", "kaggle/kernel-metadata.json", "Dockerfile", "README.md", "app/main.py"}
    check("repository layout", need <= files, sorted(need - files) or "")
    check("Docker Hub image is public", not get(f"https://hub.docker.com/v2/repositories/{IMAGE}/")["is_private"])
    tags = digests()
    check("tags: latest and a versioned one", "latest" in tags and any(re.fullmatch(r"build-\d+", t) for t in tags), sorted(tags))
    print("--- App")
    before = check_app()
    check("Jenkins job is readable without login", get(f"{JOB}/api/json")["name"] == "pdc-a2-retrain")

    if a.batch:
        print(f"--- Pipeline: pushing {a.batch}")
        last = get(f"{JOB}/api/json?tree=lastBuild[number]")["lastBuild"]["number"]
        number, result, minutes, log = follow_build(push_batch(a.batch, a.rows, a.messy), last)
        check("a Jenkins build started after the push", number, f"#{number}")
        check("the build finished with SUCCESS inside 60 minutes", result == "SUCCESS", f"{result}, {minutes:.1f} min")
        if number:
            (ROOT / "report").mkdir(exist_ok=True)
            (ROOT / "report" / f"console-build-{number}.txt").write_text(log)
        after, new = get(APP + "/accuracy"), digests()
        print("before:", json.dumps(before), tags["latest"][:19]); print("after: ", json.dumps(after), new["latest"][:19])
        if after["accuracy"] > before["accuracy"]:
            ok = (after["model_version"] != before["model_version"] and after["trained_on_batch"] == a.batch
                  and new["latest"] != tags["latest"] and new.get(after["model_version"]) == new["latest"] and "model deployed" in log)
            check("consistent outcome: DEPLOYED", ok)
        else:
            check("consistent outcome: REJECTED", after == before and new["latest"] == tags["latest"] and "model rejected" in log)
        print("--- App after the build")
        check_app()
    print(f"\n{sum(results)}/{len(results)} PASS"); sys.exit(not all(results))


if __name__ == "__main__":
    main()
