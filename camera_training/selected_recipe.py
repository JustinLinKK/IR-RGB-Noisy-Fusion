"""Replay the released checkpoint's training ancestry from locally generated parent runs.

Start with a camera training output directory produced by camera_training.prepare and
the previous camera worker commands. Only the checkpoints required by the selected
recipe are read. This module writes to the requested output directory.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


def read(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            digest.update(block)
    return digest.hexdigest()


def model_sha(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update(header.encode() + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def atomic_save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def source_path(root, source):
    if source["role"] == "public":
        handoff = read(root / "public_handoff.json")["public_selected"]
        return Path(handoff["checkpoint"])
    return root / "results" / "training" / source["prior_candidate"] / f"step_{source['prior_step']:06d}.pt"


class TaggedMixedPatches:
    def __init__(self, cfg):
        from camera_training.mixed_data import MixedPatches
        self.dataset = MixedPatches(cfg)
        self.cfg = cfg

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        import numpy as np
        from camera_training.common import seed
        # The historical sampler's first independent draw selects the domain.
        rng = np.random.default_rng(seed(self.cfg["seed"], "camera_mix", index))
        is_camera = rng.random() < self.cfg["own_probability"]
        return self.dataset[index], is_camera


def collate_tagged(items):
    from camera_training.mixed_data import mixed_collate
    samples, flags = zip(*items)
    batch = mixed_collate(samples)
    batch["camera"] = torch.tensor(flags, dtype=torch.bool)
    return batch



def supervision_type():
    from camera_training.losses import FrozenSupervision as DetectorSupervision
    from ir_fusion_denoise.model import load

    class SelectedSupervision(DetectorSupervision):
        def __init__(self, cfg, public_path, task_path):
            super().__init__("cuda", bool(cfg["box_loss_weight"]))
            self.image_size = cfg.get("supervision_image_size", cfg["patch"])
            self.public_anchor = load(public_path, "cuda")[0].eval().requires_grad_(False)
            self.task_expert = load(task_path, "cuda")[0].eval().requires_grad_(False)

        def box_loss(self, output, batch):
            if output.shape[-1] != self.image_size:
                output = F.interpolate(output, (self.image_size, self.image_size),
                                       mode="bilinear", align_corners=False)
            return super().box_loss(output, batch)

    return SelectedSupervision


def training_loss(output, batch, supervision, cfg):
    from camera_training.losses import loss

    value, _ = loss(output, batch, supervision, cfg)
    center = (slice(None), slice(None), slice(16, -16), slice(16, -16))
    prediction = output.float()[center]
    target = batch["target"][center]
    support = batch["mask"][center]
    count = (support.sum((1, 2, 3)) * 3).clamp_min(1)
    camera = batch["camera"]
    public = ~camera
    fruit = camera & batch["fruit"]
    mse = ((prediction - target).square() * support).sum((1, 2, 3)) / count
    weights = torch.where(camera & ~fruit, cfg["camera_target_mse_weight"],
                          torch.where(public, cfg["public_target_mse_weight"], 2.))
    value = value + (weights * mse).mean()
    if cfg["relative_mse_weight"]:
        value = value + cfg["relative_mse_weight"] * (torch.log1p(mse / 1e-4) * (~fruit).float()).mean()
    for selected, teacher, strength in [
        (public, supervision.public_anchor, cfg["public_anchor_mse_weight"]),
        (fruit, supervision.task_expert, cfg["camera_task_distill_mse_weight"]),
    ]:
        if selected.any():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ref = teacher(batch["rgb"][selected], batch["nir"][selected]).float()[center]
            error = ((prediction[selected] - ref).square() * support[selected]).sum((1, 2, 3)) / count[selected]
            value = value + strength * (error.sum() / len(output))
    return value


def fit(node, paths, output, binding):
    from ir_fusion_denoise.io import setup
    from ir_fusion_denoise.model import load

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for training")
    setup()
    cfg = node["config"]
    torch.manual_seed(cfg["seed"])
    model, _ = load(paths[node["initial"]], "cuda")
    model.train()
    supervision = supervision_type()(cfg, paths[node["public_anchor"]], paths[node["task_anchor"]])
    assert all(not p.requires_grad for p in supervision.parameters())
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096, growth_interval=1000000)
    resume = output / "optimizer.pt"
    step = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        assert saved["binding"] == binding, "Training inputs or recipe changed"
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        for entry in opt.state.values():
            for key, value in entry.items():
                if key != "step" and torch.is_tensor(value):
                    entry[key] = value.cuda()
        scaler.load_state_dict(saved["scaler"])
        step = saved["step"]
    data = TaggedMixedPatches(cfg)
    indices = range(step * cfg["batch"], node["target_step"] * cfg["batch"])
    loader = DataLoader(data, batch_size=cfg["batch"], sampler=indices, num_workers=3,
                        persistent_workers=True, pin_memory=True, collate_fn=collate_tagged, prefetch_factor=2)
    for raw in loader:
        batch = {key: value.cuda(non_blocking=True) for key, value in raw.items()}
        lr = cfg["lr"] * (.1 + .9 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2)
        for group in opt.param_groups:
            group["lr"] = lr
        for attempt in range(9):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(batch["rgb"], batch["nir"])
            prediction = pred.float() * batch["mask"] + batch["target"] * (1 - batch["mask"])
            value = training_loss(prediction, batch, supervision, cfg)
            if not torch.isfinite(value):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(value).backward()
            scaler.unscale_(opt)
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                previous_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if attempt == 8 or scaler.get_scale() >= previous_scale:
                    raise FloatingPointError("Persistent nonfinite gradient")
                continue
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            break
        step += 1
        if step % 250 == 0 or step == node["target_step"]:
            atomic_save(resume, {"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                                 "binding": binding, "step": step})
            print(node["id"], step, node["target_step"], flush=True)
    assert step == node["target_step"]
    return {k:v.detach().cpu() for k,v in model.state_dict().items()}


def blend(node, paths):
    left = torch.load(paths[node["left"]], map_location="cpu", weights_only=True)["model"]
    right = torch.load(paths[node["right"]], map_location="cpu", weights_only=True)["model"]
    assert left.keys() == right.keys()
    w = node["right_fraction"]
    return {key: (value.float() * (1.-w) + right[key].float() * w).to(value.dtype)
            if value.is_floating_point() else value.clone() for key, value in left.items()}


def main():
    release = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-run", required=True, type=Path)
    parser.add_argument("--public-cache", type=Path, default=release / "data/public/fusion")
    parser.add_argument("--recipe", type=Path, default=release / "configs/selected_fusion_recipe.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inspect", action="store_true", help="Check source hashes and report the recorded ancestry")
    args = parser.parse_args()
    camera_run = args.camera_run.resolve()
    os.environ["IRF_ADAPT_OUTPUT"] = str(camera_run)
    os.environ["IRF_PUBLIC_CACHE"] = str(args.public_cache.resolve())
    recipe = read(args.recipe)
    assert recipe["architecture"] == "signal_aware"
    paths, states = {}, {}
    for source in recipe["sources"]:
        path = source_path(camera_run, source)
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        paths[source["role"]] = path
        states[source["role"]] = model_sha(state)
        print(source["role"], "state", states[source["role"]], "matches_study", states[source["role"]] == source["state_sha256"])
    if args.inspect:
        print(json.dumps({"selected":recipe["selected"], "nodes":recipe["nodes"]}, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    contracts = {"recipe": file_sha(args.recipe), "code": file_sha(__file__),
                 "split": file_sha(camera_run / "split_manifest.jsonl"),
                 "camera_cache_manifest": file_sha(camera_run / "camera_cache/manifest.jsonl"),
                 "public_cache_manifest": file_sha(args.public_cache / "manifest.jsonl"),
                 "detector": file_sha(release / "assets/weights/fruit3_detector.pt"),
                 "noise": file_sha(release / "configs/noise_profile.json")}
    assert contracts["split"] == recipe["split_sha256"]
    assert contracts["detector"] == recipe["detector_sha256"] and contracts["noise"] == recipe["noise_sha256"]
    for node in recipe["nodes"]:
        identifier = node["id"]
        folder = args.output / identifier
        destination = folder / "fusion.pt"
        dependencies = (node["left"],node["right"]) if node["operation"] == "blend" else (node["initial"],node["public_anchor"],node["task_anchor"])
        binding = {"inputs": contracts, "node": node, "parents": {k:states[k] for k in dependencies}}
        if destination.exists():
            saved = torch.load(destination, map_location="cpu", weights_only=True)
            assert saved["binding"] == binding, "Output exists with different inputs"
            state = saved["model"]
        else:
            state = blend(node, paths) if node["operation"] == "blend" else fit(node, paths, folder, binding)
            atomic_save(destination, {"night_architecture":"signal_aware", "model":state, "binding":binding})
        paths[identifier] = destination
        states[identifier] = model_sha(state)
        print(identifier, "state", states[identifier], "matches_study", states[identifier] == node["state_sha256"], flush=True)
    print("Selected checkpoint", paths[recipe["selected"]], flush=True)


if __name__ == "__main__":
    main()
