"""One offline CHORD job per process. The CUDA context dies with this process."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter


class ClipTokenMeter:
    """Observe the actual CLIP input batches without running the tokenizer twice."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.prompts = []

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, text, *args, **kwargs):
        encoded = self.tokenizer(text, *args, **kwargs)
        labels = [text] if isinstance(text, str) else text
        mask = encoded.get("attention_mask")
        if self.prompts is None or mask is None or len(mask) != len(labels):
            self.prompts = None
        else:
            for label, row in zip(labels, mask):
                self.prompts.append({"label": label, "tokens": int(sum(row.tolist())), "slots": len(row)})
        return encoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from torchvision.transforms import v2
    from huggingface_hub import hf_hub_download, snapshot_download
    from omegaconf import OmegaConf
    from chord import ChordModel
    from chord.io import read_image, save_maps, load_torch_file

    if not torch.cuda.is_available():
        raise RuntimeError("CHORD needs CUDA in the configured CHORD environment.")
    # Limit the allocator cache as well as live tensors on the target laptop.
    torch.cuda.set_per_process_memory_fraction(0.93)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    ckpt = hf_hub_download("Ubisoft/ubisoft-laforge-chord", "chord_v1.safetensors",
                           local_files_only=True)
    config = OmegaConf.load(args.repo / "config" / "chord.yaml")
    base = snapshot_download("sd2-community/stable-diffusion-2-1-base", local_files_only=True)
    config.model.stable_diffusion.hf_key = base
    model = ChordModel(config)
    model.load_state_dict(load_torch_file(ckpt))
    model.eval().to("cuda")
    torch.cuda.empty_cache()
    image = read_image(str(args.input)).to("cuda")
    if image.shape[0] != 3:
        raise ValueError("CHORD worker expects an RGB texture.")
    x = v2.Resize((1024, 1024), antialias=True)(image).unsqueeze(0)
    meter = ClipTokenMeter(model.model.sd.tokenizer)
    model.model.sd.tokenizer = meter
    torch.cuda.synchronize()
    ready = perf_counter()
    with torch.no_grad(), torch.autocast("cuda"):
        predictions = model(x)
    torch.cuda.synchronize()
    inferred = perf_counter()
    # CHORD v1 emits a 1xHxW tensor for both scalar maps and 1x3xHxW for RGB.
    outputs = {}
    for name in ("basecolor", "normal", "roughness", "metalness"):
        data = predictions[name]
        if not torch.isfinite(data).all():
            raise ValueError(f"Invalid values in {name}")
        outputs[name] = v2.Resize(tuple(image.shape[-2:]), antialias=True)(data).clamp(0, 1).cpu()
    args.out.mkdir(parents=True, exist_ok=True)
    save_maps(str(args.out), outputs)
    stats = {
        "model": "Ubisoft/ubisoft-laforge-chord", "weights": Path(ckpt).name,
        "checkpoint_revision": Path(ckpt).parent.name, "sd_config_revision": Path(base).name,
        "cuda_device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "initialization_s": round(ready - started, 3), "forward_s": round(inferred - ready, 3),
        "clip_prompts": meter.prompts or None,
        "inference_size": [1024, 1024], "output_maps": list(outputs), "allocator_limit": 0.93
    }
    (args.out / "chord.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
