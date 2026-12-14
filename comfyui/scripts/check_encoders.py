"""Offline FLUX.1 T5-XXL comparison and CLIP-L LoRA isolation check in a private ComfyUI process."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch


def compare(reference, observed):
    if reference.shape != observed.shape or not torch.isfinite(observed).all() or not torch.isfinite(reference).all():
        raise ValueError("Nonfinite or mismatched embeddings")
    a, b = reference.flatten().double(), observed.flatten().double()
    return {
        "shape": list(reference.shape),
        "relative_l2": ((b - a).norm() / a.norm().clamp_min(1e-12)).item(),
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).clamp(-1, 1).item(),
        "exact": torch.equal(a, b),
    }


def encode(clip, tokens):
    ((sequence, extra),) = clip.encode_from_tokens_scheduled(tokens)
    return sequence.float().cpu().clone(), extra["pooled_output"].float().cpu().clone()


def check_patch(sd, clip, tokens, base):
    # A reproducible synthetic rank-four update to only the CLIP-L value projection.
    key = "text_encoder.text_model.encoder.layers.0.self_attn.v_proj"
    gen = torch.Generator().manual_seed(42)
    tensors = {
        key + ".lora_down.weight": torch.randn(4, 768, generator=gen) * 0.05,
        key + ".lora_up.weight": torch.randn(768, 4, generator=gen) * 0.05,
    }
    _, patched = sd.load_lora_for_models(None, clip, tensors, 0, 1)
    if not patched.patcher.patches or clip.patcher.patches:
        raise AssertionError("Expected patches on the CLIP clone only")
    seq, pool = encode(patched, tokens)
    recovered = encode(clip, tokens)
    result = {
        "patched_clip": compare(base[1], pool),
        "untouched_t5": compare(base[0], seq),
        "restored_clip": compare(base[1], recovered[1]),
        "restored_t5": compare(base[0], recovered[0]),
    }
    print(json.dumps(result), flush=True)
    if result["patched_clip"]["relative_l2"] <= 1e-5:
        raise AssertionError("Encoder LoRA had no measurable effect")
    if any(result[k]["relative_l2"] > 1e-4 for k in ("untouched_t5", "restored_clip", "restored_t5")):
        raise AssertionError("Encoder branch or restoration error above tolerance")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--clip-l", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="Local FP16 T5-XXL")
    parser.add_argument("--candidate", required=True, type=Path, help="Local scaled FP8 T5-XXL")
    parser.add_argument("--prompt", action="append", help="Repeat to compare multiple prompts")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfy.resolve()))
    import comfy.cli_args

    comfy.cli_args.args.cpu = args.cpu
    import comfy.model_management as mm
    import comfy.sd as sd

    prompts = args.prompt or [
        "A cat holding a sign that says hello world, photo",
        "A red bicycle beside a stone bridge, late afternoon",
        "",
    ]
    references = []
    for index, path in enumerate((args.reference, args.candidate)):
        clip = sd.load_clip(ckpt_paths=[str(args.clip_l), str(path)], clip_type=sd.CLIPType.FLUX)
        for i, prompt in enumerate(prompts):
            tokens = clip.tokenize(prompt)
            encoded = encode(clip, tokens)
            if index == 0:
                references.append((tokens, encoded))
            else:
                ref_tokens, (sequence, pooled) = references[i]
                if tokens != ref_tokens:
                    raise AssertionError("Token IDs, padding or weights changed")
                print(
                    json.dumps(
                        {
                            "prompt_index": i,
                            "t5": compare(sequence, encoded[0]),
                            "clip_l": compare(pooled, encoded[1]),
                        }
                    ),
                    flush=True,
                )
                if i == 0:
                    check_patch(sd, clip, tokens, encoded)
        mm.unload_all_models()
        del clip
        gc.collect()
        mm.soft_empty_cache()


if __name__ == "__main__":
    main()
