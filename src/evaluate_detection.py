"""Score circle candidates against hand-labeled reference circles."""

import argparse
import json
import math
from pathlib import Path

import cv2


def compare(detections, circles):
    remaining = set(range(len(circles)))
    matched, extras = [], []
    for row in sorted(detections, key=lambda coin: -coin["votes"]):
        x, y, radius = row["x"], row["y"], row["radius"]
        distances = []
        for index in sorted(remaining):
            cx, cy, expected_radius = circles[index]
            centre_error = math.hypot(x - cx, y - cy) / expected_radius
            radius_error = abs(radius - expected_radius) / expected_radius
            if max(centre_error, radius_error) <= 0.25:
                distances.append((centre_error + radius_error, index))
        if distances:
            _, index = min(distances)
            remaining.remove(index)
            matched.append(row)
        else:
            extras.append(row)
    return matched, extras, [circles[index] for index in sorted(remaining)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--detections", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--overlay", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.overlay.resolve() == args.image.resolve():
            raise ValueError("Choose an overlay path different from the input image")
        image = cv2.imread(str(args.image))
        if image is None:
            raise OSError(f"Could not read {args.image}")
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        candidates = json.loads(args.detections.read_text(encoding="utf-8"))
        if (
            candidates["image"] != args.image.name or reference["image"] != args.image.name
            or image.shape[:2] != (reference["image_height"], reference["image_width"])
        ):
            raise ValueError("The reference and detections must correspond to the input image")

        matched, extras, missed = compare(candidates["detections"], reference["circles"])
        for rows, color in ((matched, (80, 215, 65)), (extras, (12, 183, 255))):
            for row in rows:
                cv2.circle(image, (row["x"], row["y"]), row["radius"], color, 2, cv2.LINE_AA)
        for x, y, radius in missed:
            cv2.circle(image, (x, y), radius, (255, 85, 225), 2, cv2.LINE_AA)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.overlay), image):
            raise OSError(f"Could not write {args.overlay}")
        print(json.dumps({
            "image": args.image.name, "true_positives": len(matched),
            "false_positives": len(extras), "missed_coins": len(missed),
            "precision": len(matched) / max(1, len(candidates["detections"])),
            "recall": len(matched) / max(1, len(reference["circles"])),
            "centre_and_radius_tolerance": 0.25,
        }, indent=2))
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
