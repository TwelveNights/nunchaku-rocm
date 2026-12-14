"""
Run API-format ComfyUI workflows headless, time them and check their images.

  python run_workflows.py --comfy <ComfyUI dir> [--extra-model-paths <yaml>] [--image <file>] [--runs 3] \
      [--out <dir>] [--reference <dir>] [--comfy-arg=--highvram ...] wf.json ...

Starts ``main.py`` on a free local port, submits each workflow ``--runs`` times through the HTTP API
(the seed of run i is i, so ComfyUI's cache does not skip sampling and runs are reproducible across machines;
loaders stay cached), waits for it, and prints the wall time per run and the saved images. ``--image`` is copied
into ComfyUI's input directory and used by every ``LoadImage`` node. The server is stopped at the end.

``--out`` saves every image as ``<workflow>-run<i>.png``; ``--reference`` compares each image with the file of
the same name in another directory (e.g. the ``--out`` of a full-precision run) and prints the PSNR.

GPU memory: ``/system_stats`` is polled during each run; "peak" is the most device memory in use (total minus
ComfyUI's free estimate, which counts PyTorch's cached-but-unused blocks as free), "base" is the same before the
first workflow (other processes, display, PyTorch context).
"""

import argparse
import asyncio
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", required=True)
ap.add_argument("--extra-model-paths")
ap.add_argument("--image")
ap.add_argument("--input", action="append", default=[], metavar="NODE=IMAGE", help="Assign distinct reference files")
ap.add_argument("--interrupt", action="store_true", help="First interrupt a sampling step and verify recovery")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--seed", type=int, default=0, help="First sampling seed")
ap.add_argument("--timeout", type=float, default=1800)
ap.add_argument("--out", help="save each image as <out>/<workflow>-run<i>.png")
ap.add_argument("--reference", help="directory of reference images (same names as --out) to compare against")
ap.add_argument("--log", help="ComfyUI server log (default: <comfy>/run_workflows.log)")
ap.add_argument("--comfy-arg", action="append", default=[], help="extra main.py argument (repeatable)")
ap.add_argument("workflows", nargs="+")
args = ap.parse_args()
args.comfy = os.path.abspath(args.comfy)
if args.out and args.reference and os.path.realpath(args.out) == os.path.realpath(args.reference):
    ap.error("--out and --reference must be different directories")
if args.runs < 1:
    ap.error("Use at least one run")

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = f"http://127.0.0.1:{port}"


def call(path, payload=None, raw=False):
    req = urllib.request.Request(
        url + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    return data if raw else json.loads(data)


def vram_used_gib():
    dev = call("/system_stats")["devices"][0]
    return (dev["vram_total"] - dev["vram_free"]) / 1024**3


async def verify_interrupt(wf):
    """Test progress, targeted cancellation and recovery on this private server only."""
    import aiohttp

    client = str(uuid.uuid4())
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url.replace("http:", "ws:") + "/ws?clientId=" + client) as ws:
            pid = (await asyncio.to_thread(call, "/prompt", {"prompt": wf, "client_id": client}))["prompt_id"]
            sent = False
            async for message in ws:
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                event = message.json()
                data = event.get("data") or {}
                if data.get("prompt_id") != pid:
                    continue
                if event["type"] == "progress" and not sent:
                    node = wf.get(str(data.get("node")), {})
                    if "Sampler" in node.get("class_type", "") and data.get("value", 0) > 0:
                        await asyncio.to_thread(call, "/interrupt", {"prompt_id": pid}, True)
                        sent = True
                if event["type"] == "execution_interrupted" and sent:
                    print("Observed sampler progress and targeted interruption. Retrying the same seed.", flush=True)
                    return
                if event["type"] in ("execution_success", "execution_error"):
                    raise RuntimeError(f"Expected sampler interruption, got {event['type']}")
            raise RuntimeError("Server closed before confirming interruption")


class VramPoller:
    """Polls the device memory in use in a background thread while a workflow runs."""

    def __enter__(self):
        self.peak, self.stop = 0.0, threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _poll(self):
        while not self.stop.is_set():
            try:
                self.peak = max(self.peak, vram_used_gib())
            except OSError:
                pass
            self.stop.wait(0.1)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def psnr(a_png: bytes, ref_path: str) -> float:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(a_png)).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        raise SystemExit(f"{ref_path}: shape {b.shape} != {a.shape}")
    mse = ((a - b) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


cmd = [
    sys.executable,
    "-u",
    os.path.join(args.comfy, "main.py"),
    "--listen",
    "127.0.0.1",
    "--port",
    str(port),
    "--disable-auto-launch",
    *args.comfy_arg,
]
if args.extra_model_paths:
    cmd += ["--extra-model-paths-config", args.extra_model_paths]
if args.out:
    os.makedirs(args.out, exist_ok=True)
log = open(args.log or os.path.join(args.comfy, "run_workflows.log"), "w")
server = subprocess.Popen(cmd, cwd=args.comfy, stdout=log, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while True:
        try:
            call("/system_stats")
            break
        except OSError:
            if server.poll() is not None or time.time() - t0 > 300:
                raise SystemExit(f"ComfyUI did not start; see {log.name}")
            time.sleep(1)
    base = vram_used_gib()
    print(f"ComfyUI up in {time.time() - t0:.1f}s on port {port}; GPU memory in use: {base:.2f} GiB", flush=True)

    images_by_id = {}
    for item in ([f"*={args.image}"] if args.image else []) + args.input:
        node_id, separator, source = item.partition("=")
        if not separator or not node_id or not os.path.isfile(source):
            ap.error(f"Invalid --input {item!r}")
        # Never overwrite a user's input file, even when two references share a basename.
        name = f"quant-{uuid.uuid4().hex}-{os.path.basename(source)}"
        shutil.copy(source, os.path.join(args.comfy, "input", name))
        images_by_id[node_id] = name

    for wf_path in args.workflows:
        wf = json.load(open(wf_path))
        wf_name = os.path.splitext(os.path.basename(wf_path))[0]
        for run in range(args.runs):
            for node_id, node in wf.items():
                inputs = node["inputs"]
                for key in ("seed", "noise_seed"):
                    if key in inputs and isinstance(inputs[key], int):
                        inputs[key] = args.seed + run
                image_name = images_by_id.get(node_id, images_by_id.get("*"))
                if node["class_type"] == "LoadImage" and image_name:
                    inputs["image"] = image_name
            if args.interrupt and run == 0:
                asyncio.run(asyncio.wait_for(verify_interrupt(wf), args.timeout))
            t = time.time()
            with VramPoller() as vram:
                try:
                    pid = call("/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})["prompt_id"]
                except urllib.error.HTTPError as e:  # validation errors, e.g. a missing node or model file
                    raise SystemExit(f"{os.path.basename(wf_path)} rejected: {e.read().decode()[:2000]}")
                while True:
                    hist = call(f"/history/{pid}")
                    if pid in hist:
                        break
                    if server.poll() is not None or time.time() - t > args.timeout:
                        raise SystemExit(f"ComfyUI exited or timed out; see {log.name}")
                    time.sleep(0.25)
            elapsed = time.time() - t
            status = hist[pid]["status"]
            if status.get("status_str") != "success":
                msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                raise SystemExit(f"{os.path.basename(wf_path)} failed: {json.dumps(msgs)[:2000]}")
            images = [i for o in hist[pid]["outputs"].values() for i in o.get("images", [])]
            if not images:
                raise SystemExit(f"{wf_name}: no images returned")
            line = (
                f"{wf_name} run{run + 1}: {elapsed:.2f}s, peak GPU memory {vram.peak:.2f} GiB (base {base:.2f}) "
                f"-> {[i['filename'] for i in images]}"
            )
            for k, img in enumerate(images):
                png = call(
                    "/view?" + urllib.parse.urlencode({k2: img[k2] for k2 in ("filename", "subfolder", "type")}),
                    raw=True,
                )
                name = f"{wf_name}-run{run + 1}" + (f"-{k}" if len(images) > 1 else "")
                suffix = os.path.splitext(img["filename"])[1].lower()
                if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm", ".mkv"):
                    raise ValueError(f"Unsupported result type {suffix}")
                name += suffix
                if args.out:
                    with open(os.path.join(args.out, name), "wb") as f:
                        f.write(png)
                ref = os.path.join(args.reference, name) if args.reference else None
                if ref and suffix in (".mp4", ".mov", ".webm", ".mkv"):
                    raise ValueError("Use decoded frames for video comparison")
                if ref and os.path.exists(ref):
                    line += f"; PSNR vs reference {psnr(png, ref):.2f} dB"
                elif ref:
                    line += "; no reference image"
            print(line, flush=True)
finally:
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()
    log.close()
    for image in locals().get("images_by_id", {}).values():
        os.remove(os.path.join(args.comfy, "input", image))
os._exit(0)
