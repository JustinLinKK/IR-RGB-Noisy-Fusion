"""Closed-set channel suppression and stock YOLO postprocessing. Inputs contain no labels."""
import torch
from ultralytics.utils import nms, ops


def scores_from(output):
    raw = output[0] if isinstance(output, (list, tuple)) else output
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 7:
        raise ValueError("Expected one decoded three-class YOLO head [1,7,N]")
    return raw


def mask_orange(raw):
    restricted = raw.clone()
    restricted[:, 5, :].zero_()  # xywh, apple, orange, banana
    return restricted


def postprocess(raw, image_hw, native_hw, restricted=False):
    scores = mask_orange(raw) if restricted else raw
    boxes = nms.non_max_suppression(scores, conf_thres=.001, iou_thres=.7, nc=3,
                                    multi_label=False, agnostic=False, max_det=300)[0]
    boxes[:, :4] = ops.scale_boxes(image_hw, boxes[:, :4], native_hw)
    return [{"class_id": int(b[5]), "score": b[4], "bbox": b[:4]} for b in boxes[:, :6].cpu().tolist()]


def check():
    # Two orange winners have different runners-up. A third has no eligible score.
    raw = torch.zeros((1, 7, 3), device="cuda")
    raw[0, :4] = torch.tensor([[20, 100, 180], [20, 100, 180], [8, 8, 8], [8, 8, 8]], device="cuda")
    raw[0, 4:] = torch.tensor([[.82, .02, 0], [.95, .9, .99], [.1, .7, 0]], device="cuda")
    original = raw.clone()
    masked = mask_orange(raw)
    assert torch.equal(masked[:, [0,1,2,3,4,6]], original[:, [0,1,2,3,4,6]])
    assert not masked[:, 5].any()
    full = postprocess(raw, (640, 640), (640, 640))
    two = postprocess(raw, (640, 640), (640, 640), True)
    assert [p["class_id"] for p in full] == [1, 1, 1]
    assert [p["class_id"] for p in two] == [0, 2]
    assert [p["bbox"] for p in two] == [[16.,16.,24.,24.],[96.,96.,104.,104.]]
    assert torch.equal(original, raw)
    return {"initial_head_unchanged": True, "coordinates_and_allowed_scores_preserved": True,
            "orange_winners_can_recover_as_apple_or_banana": True, "orange_only_anchor_dropped": True,
            "postprocess_inputs": ["head tensor", "detector shape", "output shape", "fixed mode"]}
