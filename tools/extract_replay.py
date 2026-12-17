"""Extract full-resolution MuMu screenshots embedded in a Codex rollout.

The old rollout is only used as an offline test corpus. Nothing extracted here
is sent back to the model or included in a chat request.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path


DATA_URL_RE = re.compile(
    r"data:image/(?P<kind>png|jpeg|jpg);base64,(?P<data>[A-Za-z0-9+/=]+)"
)


def image_size(blob: bytes) -> tuple[int, int] | None:
    if blob.startswith(b"\x89PNG\r\n\x1a\n") and len(blob) >= 24:
        return (
            int.from_bytes(blob[16:20], "big"),
            int.from_bytes(blob[20:24], "big"),
        )
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    saved = 0
    with args.rollout.open("r", encoding="utf-8") as handle:
        for ordinal, line in enumerate(handle):
            if '"input_image"' not in line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = record.get("payload", {})
            if record.get("type") != "response_item" or payload.get("type") != "function_call_output":
                continue
            content = payload.get("output")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "input_image":
                    continue
                match = DATA_URL_RE.search(str(part.get("image_url", "")))
                if not match:
                    continue
                blob = base64.b64decode(match.group("data"))
                if image_size(blob) != (args.width, args.height):
                    continue
                name = f"frame_{saved:04d}_{ordinal:05d}.png"
                (args.output / name).write_bytes(blob)
                saved += 1

    print(json.dumps({"saved": saved, "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
