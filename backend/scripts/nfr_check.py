"""Measure the non-functional requirements against the RUNNING system (Docker, real model). Run from backend/:

    set HL_EMAIL=...  &  set HL_PASSWORD=...      (a Researcher account on that system)
    python scripts/nfr_check.py --images ../ml/data/raw/urpc2020/test/images --count 100

REL-1  >= 95% of at least 100 valid images processed without a system error: one batch of --count images,
       uploaded, started and followed until every image is completed or failed.
PER-5  time from upload completion to result (upload done -> status completed), and the model time per image,
       from the same batch (the SRS target, 10 s for 95% of single images, is for a GPU server; this is the CPU).
PER-7  --users simultaneous users (separate sign-ins), each uploading and processing --per-user images and
       loading the history page at the same time: number of failed requests and response times.
Prints a Markdown report; --out also writes it to a file. Needs httpx (requirements-dev.txt).
"""
from __future__ import annotations

import argparse
import os
import statistics
import threading
import time
from pathlib import Path

import httpx

EXT = {".jpg", ".jpeg", ".png"}


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else float("nan")


class Client:
    def __init__(self, base: str, email: str, password: str):
        self.http = httpx.Client(base_url=base.rstrip("/") + "/api/v1", verify=False, timeout=120)
        r = self.http.post("/auth/login", json={"identifier": email, "password": password})
        r.raise_for_status()
        self.http.headers["Authorization"] = "Bearer " + r.json()["access_token"]

    def upload(self, path: Path, batch_id: int | None = None) -> dict:
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        with open(path, "rb") as fh:
            r = self.http.post("/images", files={"file": (path.name, fh, mime)},
                               data={"batch_id": str(batch_id)} if batch_id else None)
        r.raise_for_status()
        return r.json()


def rel1_per5(c: Client, images: list[Path]) -> list[str]:
    b = c.http.post("/batches", json={"name": f"REL-1 check ({len(images)} images)"}).json()
    t_up, rejected = {}, []
    for p in images:
        try:
            img = c.upload(p, b["id"])
            t_up[img["id"]] = time.time()
        except httpx.HTTPStatusError as e:
            rejected.append((p.name, e.response.status_code, e.response.text[:120]))
    t0 = time.time()
    c.http.post(f"/batches/{b['id']}/start").raise_for_status()
    done_at, seen, last_progress = {}, 0, time.time()
    while len(done_at) < len(t_up):
        bb = c.http.get(f"/batches/{b['id']}").json()
        now = time.time()
        for img in bb["images"]:
            if img["status"] in ("completed", "failed") and img["id"] not in done_at:
                done_at[img["id"]] = (now, img)
        if len(done_at) > seen:
            seen, last_progress = len(done_at), now
        elif now - last_progress > 300:   # nothing finished for 5 min: report what is unfinished
            break
        time.sleep(1.0)
    total = time.time() - t0
    ok = [i for _, i in done_at.values() if i["status"] == "completed"]
    failed = [i for _, i in done_at.values() if i["status"] == "failed"]
    model_ms = [i["result"]["processing_ms"] for i in ok if i.get("result")]
    dets = [i["result"]["num_detections"] for i in ok if i.get("result")]
    n = len(t_up)
    rate = len(ok) / n if n else 0
    return ["## REL-1 / PER-5: one batch through the running system", "",
            f"- Images sent: {len(images)}; accepted: {n}; rejected at upload: {len(rejected)}"
            + (f" ({rejected[:3]})" if rejected else ""),
            f"- **Completed: {len(ok)} / {n} ({rate:.1%})**, failed: {len(failed)}, unfinished: {n - len(done_at)} "
            f"-> REL-1 (>= 95%): **{'met' if rate >= 0.95 and n >= 100 else 'NOT met'}**",
            f"- Batch time: {total:.1f} s for {n} images ({total / max(n, 1):.2f} s per image, queue included)",
            f"- Model time per image (CPU): mean {statistics.mean(model_ms):.0f} ms, 95th percentile "
            f"{p95(model_ms):.0f} ms, max {max(model_ms):.0f} ms" if model_ms else "- no model times",
            f"- Detections per image: mean {statistics.mean(dets):.1f}, images with none: "
            f"{sum(d == 0 for d in dets)}" if dets else "",
            f"- Batch id {b['id']} (left in the account's history; delete it there if not wanted)", ""]


def per7(base: str, email: str, password: str, images: list[Path], users: int, per_user: int) -> list[str]:
    lat, errors, lock = {"upload": [], "result": [], "history": []}, [], threading.Lock()
    start = threading.Barrier(users)

    def user(k: int):
        try:
            c = Client(base, email, password)
            start.wait()
            for j in range(per_user):
                p = images[(k * per_user + j) % len(images)]
                t = time.time(); img = c.upload(p); t_up = time.time() - t
                c.http.post(f"/images/{img['id']}/process").raise_for_status()
                t = time.time(); h = c.http.get("/history"); h.raise_for_status(); t_h = time.time() - t
                while True:
                    s = c.http.get(f"/images/{img['id']}").json()
                    if s["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.5)
                t_res = time.time() - t
                with lock:
                    lat["upload"].append(t_up); lat["history"].append(t_h); lat["result"].append(t_res)
                    if s["status"] == "failed":
                        errors.append(f"user {k}: image {img['id']} failed")
        except Exception as e:  # noqa: BLE001
            with lock:
                errors.append(f"user {k}: {type(e).__name__}: {str(e)[:120]}")

    threads = [threading.Thread(target=user, args=(k,)) for k in range(users)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total = time.time() - t0
    fmt = lambda xs: f"mean {statistics.mean(xs):.2f} s, max {max(xs):.2f} s" if xs else "-"  # noqa: E731
    return [f"## PER-7: {users} simultaneous users", "",
            f"- {users} users signed in separately, each uploaded and processed {per_user} images and loaded the "
            f"history at the same time ({users * per_user} images, {total:.1f} s in total)",
            f"- **Failed requests: {len(errors)}** -> PER-7: **{'met' if not errors else 'NOT met'}**"
            + (f" ({errors[:3]})" if errors else ""),
            f"- Upload response: {fmt(lat['upload'])}; history page: {fmt(lat['history'])}; upload done -> "
            f"result shown (shared CPU queue): {fmt(lat['result'])}", ""]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--base", default="https://localhost:3443")
    a.add_argument("--images", type=Path, required=True, nargs="+", help="folders of test images")
    a.add_argument("--count", type=int, default=100)
    a.add_argument("--users", type=int, default=5)
    a.add_argument("--per-user", type=int, default=2)
    a.add_argument("--skip-rel1", action="store_true")
    a.add_argument("--out", type=Path)
    args = a.parse_args(argv)
    email, password = os.environ.get("HL_EMAIL"), os.environ.get("HL_PASSWORD")
    if not (email and password):
        raise SystemExit("Set HL_EMAIL and HL_PASSWORD (a Researcher account on the running system).")
    images = sorted(p for d in args.images for p in d.iterdir() if p.suffix.lower() in EXT)
    if not images:
        raise SystemExit("No images found.")
    step = max(1, len(images) // args.count)
    picked = images[::step][:args.count]
    lines = [f"# Non-functional checks against {args.base} ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    if not args.skip_rel1:
        lines += rel1_per5(Client(args.base, email, password), picked)
        print("\n".join(lines), flush=True)
    more = per7(args.base, email, password, images[::-1], args.users, args.per_user)
    print("\n".join(more), flush=True)
    if args.out:
        args.out.write_text("\n".join(lines + more) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
