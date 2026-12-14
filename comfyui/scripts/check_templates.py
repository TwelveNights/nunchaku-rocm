"""Verify UI and API workflow parity in a running private ComfyUI instance with Playwright Chromium."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8188")
args = parser.parse_args()
pack = "comfyui-nunchaku-rocm"
prompts = Path(__file__).resolve().parents[1] / "workflows"
with sync_playwright() as api:
    browser = api.chromium.launch()
    page = browser.new_page()
    page.goto(args.url, wait_until="domcontentloaded")
    page.wait_for_function("Boolean(window.app?.graph && window.app?.loadGraphData && window.app?.graphToPrompt)")
    registered = page.request.get(args.url + "/api/workflow_templates").json()[pack]
    for path in sorted(prompts.glob("*.json")):
        assert path.stem in registered, f"Missing template {path.stem}"
        workflow = page.request.get(f"{args.url}/api/workflow_templates/{pack}/{path.name}").json()
        generated = page.evaluate(
            """async w => {
            await app.loadGraphData(w, true, false, undefined, {showMissingModelsDialog: false})
            return (await app.graphToPrompt()).output
        }""",
            workflow,
        )
        graph = json.loads(path.read_text(encoding="utf8"))
        for node_id, node in graph.items():
            actual = generated[node_id]
            assert actual["class_type"] == node["class_type"], (path.name, node_id)
            for key, value in node["inputs"].items():
                assert actual["inputs"].get(key) == value, (path.name, node_id, key)
        print(f"{path.stem}: {len(graph)} nodes", flush=True)
    browser.close()
