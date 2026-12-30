"""Image-supported needle direction refinement around a pose proposal."""
import math
import cv2
import numpy as np


def refine_needle(image, points):
    """Search local ray contrast, avoiding the hub and outer printed scale.

    A bounded search cannot replace detection or perspective rectification.
    Weak or boundary optima retain the original neural proposal.
    """
    points = np.asarray(points, dtype=np.float32)
    center, tip = points[1], points[3]
    delta = tip-center
    length = float(np.linalg.norm(delta))
    evidence = {'method': 'local_ray_contrast', 'applied': False}
    if length < 20:
        return points.tolist(), evidence
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    theta = math.atan2(float(delta[1]), float(delta[0]))
    angles = theta + np.linspace(-math.radians(8), math.radians(8), 161)
    radii = np.linspace(.22*length, .82*length, 96)
    direction = np.stack([np.cos(angles), np.sin(angles)], -1)
    perpendicular = np.stack([-np.sin(angles), np.cos(angles)], -1)
    xy = center + direction[:, None, :]*radii[None, :, None]
    def sample(offset):
        loc = xy+perpendicular[:, None, :]*offset
        return cv2.remap(gray, loc[..., 0].astype(np.float32), loc[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    center_values = (sample(-1)+sample(0)+sample(1))/3
    background = (sample(.055*length)+sample(-.055*length))/2
    # Absolute contrast also accommodates bright needles on dark faces.
    contrast = np.abs(background-center_values)
    scores = np.mean(np.sort(contrast, axis=1)[:, 10:86], axis=1)
    best = int(np.argmax(scores))
    evidence.update(contrast=float(scores[best]), angle_change_degrees=float(np.degrees(angles[best]-theta)))
    if best < 4 or best > len(angles)-5 or scores[best] < 8:
        return points.tolist(), evidence
    updated = points.copy()
    updated[3] = center + length*direction[best]
    evidence['applied'] = True
    return updated.tolist(), evidence
