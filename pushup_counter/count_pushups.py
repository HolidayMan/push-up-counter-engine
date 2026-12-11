"""Count visible up/down/up cycles in a video. All inference runs on the CPU."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

FPS = 8
SIZE = 384
DEFAULT_MODEL = Path(os.getenv("PUSHUP_POSE_MODEL", ".models/pose_landmarker_lite.task")).expanduser()


@dataclass(frozen=True)
class ArmPose:
    angle: float
    height: float  # vertical shoulder-to-wrist distance, in projected arm lengths


def elbow_signal(landmarks, side) -> ArmPose | None:
    shoulder, elbow, wrist, hip = [landmarks[i + side] for i in (11, 13, 15, 23)]
    points = (shoulder, elbow, wrist, hip)
    if any(min(p.visibility, p.presence) < 0.50 for p in points):
        return None
    if any(not (0 <= p.x <= 1 and 0 <= p.y <= 1) for p in points):
        return None
    # In a supported plank the wrists are below the shoulders and the torso
    # extends roughly across the image or away from the camera.
    torso_too_steep = hip.y - shoulder.y > abs(hip.x - shoulder.x) * 0.85 + 0.035
    if wrist.y <= shoulder.y + 0.035 or torso_too_steep:
        return None
    u = (shoulder.x - elbow.x, shoulder.y - elbow.y)
    v = (wrist.x - elbow.x, wrist.y - elbow.y)
    upper, lower = math.hypot(*u), math.hypot(*v)
    if min(upper, lower) < 0.018:
        return None
    cross = u[0] * v[1] - u[1] * v[0]
    dot = u[0] * v[0] + u[1] * v[1]
    angle = math.degrees(math.atan2(abs(cross), dot))
    return ArmPose(angle, (wrist.y - shoulder.y) / (upper + lower))


@dataclass
class ArmTrack:
    phase: str = "unknown"
    last_seen: float | None = None
    last_up: float = 0
    top_height: float = 0
    tracking_gap: bool = False
    seen: int = 0
    reps: list[float] = field(default_factory=list)

    def update(self, time: float, pose: ArmPose | None):
        if pose is None:
            return
        if self.last_seen is not None and time - self.last_seen > 0.5:
            self.phase = "unknown"
            self.tracking_gap = True
        self.last_seen = time
        self.seen += 1
        if pose.angle >= 145:
            if self.phase == "down" and time - self.last_up >= 0.35:
                self.reps.append(time)
            self.phase = "up"
            self.last_up = time
            self.top_height = pose.height
        elif self.phase == "up" and pose.angle <= 105 and self.top_height - pose.height >= 0.12:
            self.phase = "down"


def frames(path, *, include_last_frame=False):
    # Apply sampling before scaling. FFmpeg uses actual presentation timestamps
    # for variable frame rates and applies the video's rotation metadata.
    # At a fractional output boundary FFmpeg can otherwise round away the
    # last source image, even when its presentation time is on the sample grid.
    end = ":eof_action=pass" if include_last_frame else ""
    video_filter = (f"fps={FPS}{end},scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,"
                    f"pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path.resolve()), "-map", "0:v:0",
           "-vf", video_filter, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            while data := proc.stdout.read(SIZE * SIZE * 3):
                if len(data) != SIZE * SIZE * 3:
                    raise ValueError("Incomplete decoded frame")
                yield data
            if proc.wait():
                raise ValueError("FFmpeg could not decode the video")
        finally:
            if proc.poll() is None:
                proc.kill()


def _observe(path, model, gamma_lut, shadows=False, *, include_last_frame=False):
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.22 if shadows else 0.5,
        min_pose_presence_confidence=0.22 if shadows else 0.5,
        min_tracking_confidence=0.45 if shadows else 0.5,
    )
    shadow_lut = np.rint(255 * np.minimum(np.arange(256) / 50, 1) ** 0.67).astype(np.uint8)
    with vision.PoseLandmarker.create_from_options(options) as detector:
        for i, data in enumerate(frames(path, include_last_frame=include_last_frame)):
            rgb = np.frombuffer(data, np.uint8).reshape((SIZE, SIZE, 3))
            thumb = cv2.resize(rgb, (36, 36), interpolation=cv2.INTER_AREA)
            # Ignore letterboxing and white borders around circular video.
            intensity = cv2.cvtColor(thumb[9:27, 9:27], cv2.COLOR_RGB2GRAY)
            underexposed = np.quantile(intensity, 0.90) < 60
            if shadows:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                detector_rgb = cv2.cvtColor(cv2.LUT(gray, shadow_lut), cv2.COLOR_GRAY2RGB)
            else:
                detector_rgb = cv2.LUT(rgb, gamma_lut) if underexposed else rgb
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=detector_rgb)
            result = detector.detect_for_video(image, round(1000 * i / FPS))
            yield thumb, result.pose_landmarks, underexposed


def _coordinates(pose):
    import numpy as np

    if not pose:
        return np.full((33, 5), np.nan)
    return [[p.x, p.y, p.z, p.visibility, p.presence] for p in pose[0]]


def _interior_tracking_gaps(landmarks, fps):
    """Find sustained torso disappearance bracketed by reliable torso positions."""
    import numpy as np

    joints = np.asarray(landmarks)[:, (11, 12, 23, 24), :]
    reliable = ((joints[:, :, 3:] >= .55).all(axis=2)
                & (joints[:, :, :2] >= 0).all(axis=2) & (joints[:, :, :2] <= 1).all(axis=2))
    body = reliable[:, :2].any(axis=1) & reliable[:, 2:].any(axis=1)
    lost = np.flatnonzero(np.diff((~body).astype(np.int8), prepend=0, append=0)).reshape(-1, 2)
    # A missing joint is a reason to inspect the video, not proof of a missed
    # push-up. Exclude one-frame detections around an otherwise empty view.
    flank = max(2, round(.5 * fps))
    return [[round(a / fps, 3), round(b / fps, 3)] for a, b in lost
            if b - a >= fps and a >= flank and b + flank <= len(body)
            and body[a-flank:a].mean() >= .75 and body[b:b+flank].mean() >= .75]


def count(path, model=DEFAULT_MODEL):
    import numpy as np

    if __package__:
        from .pose_templates import propose_pose_templates
    else:
        from pose_templates import propose_pose_templates

    arms = [ArmTrack(), ArmTrack()]
    gamma_lut = np.rint(255 * (np.arange(256) / 255) ** 0.42).astype(np.uint8)
    dark_frames = 0
    thumbnails = []
    landmarks = []
    for i, (thumb, pose, dark) in enumerate(_observe(path, model, gamma_lut)):
        for side, arm in enumerate(arms):
            arm.update(i / FPS, elbow_signal(pose[0], side) if pose else None)
        landmarks.append(_coordinates(pose))
        thumbnails.append(thumb)
        dark_frames += int(dark)
    sampled = len(thumbnails)
    if not sampled:
        raise ValueError("No frames in video")
    best, other = sorted(arms, key=lambda a: a.seen, reverse=True)
    reasons = []
    if best.seen < FPS or best.seen < sampled * 0.55:
        reasons.append("limited_pose_visibility")
    if best.tracking_gap:
        reasons.append("interrupted_tracking")
    if other.seen > best.seen * 0.80 and len(other.reps) != len(best.reps):
        reasons.append("arm_counts_disagree")
    result = {
        "count": None if reasons else len(best.reps),
        "observed_cycles": len(best.reps),
        "method": "elbow_angle",
        "reasons": reasons,
        "end_times_s": best.reps,
        "confidence": "low" if reasons else "medium",
        "sampled_frames": sampled,
        "visible_fraction": round(best.seen / sampled, 2),
        "arm_cycle_counts": [len(a.reps) for a in arms],
    }
    result["brightened_fraction"] = round(dark_frames / sampled, 2)
    gaps = _interior_tracking_gaps(landmarks, FPS)
    if gaps:
        result["torso_tracking_gaps_s"] = gaps
    if dark_frames > sampled / 2:
        thumbnails = gamma_lut[np.asarray(thumbnails)]
    template_result = propose_pose_templates(landmarks, thumbnails, FPS)
    method = "pose_appearance"
    if template_result is None and dark_frames > sampled * 0.70 and reasons:
        shadow_landmarks = [_coordinates(pose) for _, pose, _ in _observe(path, model, gamma_lut, shadows=True)]
        template_result = propose_pose_templates(shadow_landmarks, thumbnails, FPS, allow_partial=True)
        method = "pose_appearance_low_light"
    if template_result:
        result.update(template_result)
        result["method"] = method
    result["status"] = "review" if result["count"] is None else "counted"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.exit(2, "Pose model missing. See README.md for the model download.\n")
    try:
        result = count(args.video, args.model)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
