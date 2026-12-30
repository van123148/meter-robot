"""Classify the instrument shown in the complete camera frame before reading it."""

from pathlib import Path

import cv2
import numpy as np
import torch


FAMILIES = ("pointer", "digital", "liquid_column", "other")
DIAL_KINDS = ("ammeter", "voltmeter", "pressure_gauge", "thermometer", "speedometer", "tachometer",
              "weighing_scale", "sphygmomanometer", "hygrometer", "fuel_gauge")
SIZE = 192


def thumbnail(image):
    height, width = image.shape[:2]
    scale = SIZE / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    thumb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (SIZE - w) // 2, (SIZE - h) // 2
    return cv2.copyMakeBorder(thumb, top, SIZE-h-top, left, SIZE-w-left, cv2.BORDER_CONSTANT, value=(114,114,114))


class MeterFamily:
    def __init__(self, weights: Path, device="cpu", classes=FAMILIES):
        self.device = device
        self.classes = classes
        with weights.open("rb") as stream:
            self.model = torch.jit.load(stream, map_location=device).eval()

    @torch.inference_mode()
    def classify(self, image):
        view = thumbnail(image)
        tensor = torch.from_numpy(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).permute(2,0,1)[None]
        scores = self.model(tensor.to(self.device).float().div_(255)).softmax(1)[0].cpu().numpy()
        index = int(np.argmax(scores))
        score = float(scores[index])
        margin = score - float(np.partition(scores, -2)[-2])
        kind = self.classes[index] if score >= .55 and margin >= .18 else "unknown"
        return {"family": kind, "score": round(score, 5), "margin": round(margin, 5)}
