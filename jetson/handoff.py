"""GPU-resident handoff for the fixed 640x480 canvas and square 640 detector."""

import numpy as np
import torch
import torch.nn.functional as F
import replay as rp
from replay import io


class DeviceDetector:
    def __init__(self, reference):
        reference.detect(np.zeros((480, 640, 3), dtype=np.float32))
        self.predictor = reference.detector.predictor
        self.inference = self.predictor.inference
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    @staticmethod
    def prepare(fused):
        if tuple(fused.shape) != (1, 3, 480, 640):
            raise ValueError("GPU handoff expects the fixed 640x480 replay canvas")
        # The width already equals the square detector side. LetterBox only pads.
        pixels = (fused.float().clamp(0, 1) * 255).round().half()
        return F.pad(pixels, (0, 0, 80, 80), value=114).div_(255).contiguous()

    @torch.inference_mode()
    def __call__(self, fused):
        self.events[0].record()
        return self.from_prepared(self.prepare(fused))

    @torch.inference_mode()
    def from_prepared(self, image):
        from ultralytics.utils import nms, ops

        events = self.events
        events[1].record()
        predictions = self.inference(image)
        events[2].record()
        args = self.predictor.args
        result = nms.non_max_suppression(
            predictions,
            args.conf,
            args.iou,
            args.classes,
            args.agnostic_nms,
            max_det=args.max_det,
            nc=0,
            end2end=getattr(self.predictor.model, "end2end", False),
        )[0]
        result[:, :4] = ops.scale_boxes(image.shape[2:], result[:, :4], (480, 640))
        events[3].record()
        data = result[:, :6].detach().cpu().tolist()
        events[3].synchronize()
        return (
            [{"class_id": int(b[5]), "score": b[4], "bbox": b[:4]} for b in data],
            {
                k: events[j].elapsed_time(events[j + 1])
                for j, k in enumerate(("preprocess", "inference", "postprocess"))
            },
        )


class DeviceRuntime(rp.Runtime):
    def __init__(self, method, track, checkpoint, backend=None):
        super().__init__(method, track, checkpoint, backend)
        self.fast = DeviceDetector(self) if track == "fruit" else None
        self.fusion_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    @torch.inference_mode()
    def fuse_device(self, r, n):
        if self.method == "classical":
            arr = super().fuse(r, n)
            return io.tensor(arr)
        if self.method == "original_dvn":
            return self.net(r, n)
        tr, tn = io.tensor(r), io.tensor(n)
        if self.backend:
            return self.backend(tr, tn)
        with torch.autocast("cuda", dtype=torch.float16):
            return self.net(tr, tn)

    @torch.inference_mode()
    def fuse(self, r, n):
        if self.fast is None:
            return super().fuse(r, n)
        self.fusion_events[0].record()
        fused = self.fuse_device(r, n)
        self.fusion_events[1].record()
        return fused

    @torch.inference_mode()
    def detect(self, fused):
        # Reference detection initializes the predictor once before timing.
        if isinstance(fused, np.ndarray):
            return super().detect(fused)
        pred, stages = self.fast(fused)
        stages["fusion_cuda"] = self.fusion_events[0].elapsed_time(
            self.fusion_events[1]
        )
        return pred, stages
