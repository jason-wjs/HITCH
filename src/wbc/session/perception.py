"""RGB-D geometry in the observation frame O, and the observation images."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wbc.core.camera import pixel_rays
from wbc.core.errors import invalid
from wbc.robot.kinematics import Kinematics, link_transform

BACKGROUND = (18, 24, 34)
FOREGROUND = (218, 230, 243)


@dataclass(frozen=True)
class Camera:
    """Camera with optional lens distortion and pose in O (optical frame: x right, y down, z forward)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    pose: np.ndarray  # 4x4, O <- camera
    distortion: dict | None = None

    def to_dict(self) -> dict:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "width": self.width,
            "height": self.height,
            "pose": np.asarray(self.pose).tolist(),
            **({"distortion": self.distortion} if self.distortion is not None else {}),
        }

    @classmethod
    def from_dict(cls, value: dict) -> Camera:
        return cls(
            value["fx"],
            value["fy"],
            value["cx"],
            value["cy"],
            int(value["width"]),
            int(value["height"]),
            np.asarray(value["pose"], float),
            value.get("distortion"),
        )


def camera_in_observation(kin: Kinematics, pose_o, link: str, link_to_camera, intrinsics, shape) -> Camera:
    transform = link_transform(kin, pose_o, link) @ np.asarray(link_to_camera, float)
    height, width = shape
    return Camera(
        float(intrinsics["fx"]),
        float(intrinsics["fy"]),
        float(intrinsics["cx"]),
        float(intrinsics["cy"]),
        int(width),
        int(height),
        transform,
        intrinsics.get("distortion"),
    )


def point_at(depth, camera: Camera, u: int, v: int) -> dict:
    """The point in O that the camera ray through pixel (u, v) meets at its axial depth."""
    h, w = depth.shape
    record = {"pixel": [u, v], "valid": False, "xyz": None}
    if not (0 <= u < w and 0 <= v < h):
        return {**record, "reason": "outside the image"}
    if not np.isfinite(depth[v, u]) or depth[v, u] <= 0:
        return {**record, "reason": "no depth at this pixel"}
    patch = depth[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
    patch = patch[np.isfinite(patch)]
    spread = float(np.ptp(patch)) if patch.size else 0.0
    ray = pixel_rays([u, v], camera.to_dict())
    xyz = camera.pose[:3, :3] @ (ray * depth[v, u]) + camera.pose[:3, 3]
    return {  # millimetres: finer digits are noise
        **record,
        "valid": True,
        "xyz": [round(c, 3) + 0.0 for c in xyz.tolist()],
        "depth_m": round(float(depth[v, u]), 3),
        "ground_distance_m": round(float(np.linalg.norm(xyz[:2])), 3),
        "patch_depth_spread_m": round(spread, 3),
    }


def perceive(depth, camera: Camera, image_points) -> list[dict]:
    """3D points in the observation frame O for normalized image points ``[x, y]`` (each 0–1000, top-left [0, 0],
    x right, y down): one record per point, in order, with the pixel read (the nearest one) and the requested
    coordinates echoed as ``image_point``."""
    if not isinstance(image_points, (list, tuple)) or not 1 <= len(image_points) <= 100:
        raise invalid("points: give 1-100 image points [x, y]")
    for point in image_points:
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c <= 1000 for c in point)
        ):
            raise invalid(f"points: each image point is [x, y], each 0-1000; got {point!r}")
    height, width = depth.shape
    located = []
    for x, y in image_points:
        record = point_at(depth, camera, round(x * (width - 1) / 1000), round(y * (height - 1) / 1000))
        located.append({**record, "image_point": [x, y]})
    return located


def font(size=16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_points(rgb, points: list[dict], output, title: str) -> None:
    image = Image.fromarray(np.asarray(rgb)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for i, p in enumerate(points):
        u, v = p["pixel"]
        color = (105, 255, 180) if p["valid"] else (255, 125, 110)
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=color)
        draw.text(
            (u + 5, v - 11),
            str(i + 1),
            fill=color,
            stroke_width=2,
            stroke_fill=(10, 16, 25),
            font=font(13),
        )
    _save_marked(image, output, title)


CAPTION_HEIGHT = 30


def _save_marked(image, output, title):
    # The title sits in a strip above the image, so it never hides points near the top edge.
    canvas = Image.new("RGB", (image.width, image.height + CAPTION_HEIGHT), BACKGROUND)
    canvas.paste(image, (0, CAPTION_HEIGHT))
    ImageDraw.Draw(canvas).text((9, 5), title, fill=FOREGROUND, font=font(13))
    canvas.save(output)


def perceive_region(depth, camera: Camera, boxes) -> list[dict]:
    """Robust surface statistics on a bounded uniform sample of each normalized ROI."""
    if not isinstance(boxes, (list, tuple)) or not 1 <= len(boxes) <= 20:
        raise invalid("boxes: give 1-20 normalized rectangles")
    height, width = depth.shape
    regions = []
    for box in boxes:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or not all(type(c) in (int, float) and 0 <= c <= 1000 for c in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise invalid(f"expected [x1,y1,x2,y2] in increasing order, 0-1000: {box!r}")
        x1, y1, x2, y2 = [round(c * (n - 1) / 1000) for c, n in zip(box, (width, height, width, height), strict=True)]
        # Collect all valid pixels first so thin/sparse surfaces are never missed by a coarse grid stride,
        # then bound ray-unprojection cost uniformly.
        samples = 384 if camera.distortion else 1024
        roi = depth[y1 : y2 + 1, x1 : x2 + 1]
        v_all, u_all = np.nonzero(np.isfinite(roi) & (roi > 0))
        region = dict(
            box=list(box),
            valid=bool(u_all.size),
            valid_ratio=round(float(u_all.size / roi.size), 4),
            point_count=0,
            center_xyz=None,
            min_xyz=None,
            max_xyz=None,
            size_xyz=None,
            top_z_m=None,
            bottom_z_m=None,
            median_depth_m=None,
        )
        regions.append(region)
        if not u_all.size:
            continue
        if u_all.size > samples:
            pick = np.linspace(0, u_all.size - 1, samples, dtype=int)
            u, v = u_all[pick], v_all[pick]
        else:
            u, v = u_all, v_all
        z = roi[v, u]
        if z.size >= 8:
            low, high = np.percentile(z, [10, 90])
            keep = (z >= low) & (z <= high)
            if not keep.any():
                keep[:] = True
        else:
            keep = np.ones(z.size, dtype=bool)
        pixels = np.column_stack((x1 + u[keep], y1 + v[keep]))
        optical = pixel_rays(pixels, camera.to_dict()) * z[keep, None]
        xyz = optical @ camera.pose[:3, :3].T + camera.pose[:3, 3]
        lower, center, upper = np.percentile(xyz, [5, 50, 95], axis=0).round(3)
        region.update(
            point_count=len(xyz),
            center_xyz=center.tolist(),
            min_xyz=lower.tolist(),
            max_xyz=upper.tolist(),
            size_xyz=(upper - lower).round(3).tolist(),
            top_z_m=float(upper[2]),
            bottom_z_m=float(lower[2]),
            median_depth_m=round(float(np.median(z[keep])), 3),
        )
    return regions


def draw_regions(rgb, regions, output, title):
    image = Image.fromarray(np.asarray(rgb)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, region in enumerate(regions, 1):
        x1, y1, x2, y2 = [round(c * (n - 1) / 1000) for c, n in zip(region["box"], image.size * 2, strict=True)]
        if x1 == x2 and y1 == y2:
            draw.point((x1, y1), fill="lime")
        elif x1 == x2 or y1 == y2:
            draw.line((x1, y1, x2, y2), fill="lime", width=1)
        else:
            draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
        draw.text((x1, y1), str(index), fill="white", stroke_width=1, stroke_fill="black")
    _save_marked(image, output, title)


def add_axis_ticks(rgb) -> Image.Image:
    image = Image.fromarray(np.asarray(rgb)).convert("RGB")
    left, top = 32, 18
    canvas = Image.new("RGB", (image.width + left + 15, image.height + top + 7), BACKGROUND)
    canvas.paste(image, (left, top))
    draw = ImageDraw.Draw(canvas)
    label = font(10)
    for i in range(11):
        x = left + round(i * (image.width - 1) / 10)
        y = top + round(i * (image.height - 1) / 10)
        draw.line((x, top - 4, x, top - 1), fill=FOREGROUND)
        draw.line((left - 4, y, left - 1, y), fill=FOREGROUND)
        if image.width >= 240 or i in (0, 5, 10):
            draw.text((x, top - 5), str(i * 100), anchor="mb", font=label, fill=FOREGROUND)
        if image.height >= 120 or i in (0, 5, 10):
            draw.text((left - 5, y), str(i * 100), anchor="rm", font=label, fill=FOREGROUND)
    return canvas


def encode_vlm_jpeg(image, quality=85) -> bytes:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
