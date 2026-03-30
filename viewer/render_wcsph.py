#!/usr/bin/env python3
"""WCSPH particle sequence viewer using polyscope.

Features:
- Switch dataset among data/wcsph, data/wcsph1, data/wcsph2
- Frame slider + prev/next stepping
- Play/pause with FPS control

Dependencies:
- numpy
- polyscope
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

FRAME_RE = re.compile(r"particles_(\d+)\.ply$")
DEFAULT_DATASETS = ("wcsph", "wcsph1", "wcsph2", "pinn_pred")


class ViewerError(RuntimeError):
    pass


@dataclass
class ViewerConfig:
    data_root: Path
    dataset: str
    start_frame: int
    point_radius: float
    fps: float


def _read_header_lines(fp) -> Tuple[List[str], bytes]:
    """Read PLY header and return decoded lines and format marker."""
    first = fp.readline()
    if first.strip() != b"ply":
        raise ViewerError("Not a valid PLY file (missing 'ply' magic)")

    header_lines = ["ply"]
    fmt: bytes | None = None

    while True:
        line = fp.readline()
        if not line:
            raise ViewerError("Unexpected EOF while reading PLY header")
        raw = line.strip()
        text = raw.decode("ascii", errors="strict")
        header_lines.append(text)

        if text.startswith("format "):
            parts = text.split()
            if len(parts) < 2:
                raise ViewerError("Malformed format line in PLY header")
            fmt = parts[1].encode("ascii")

        if text == "end_header":
            break

    if fmt is None:
        raise ViewerError("PLY header missing format declaration")
    return header_lines, fmt


def _parse_vertex_layout(header_lines: Sequence[str]) -> Tuple[int, List[Tuple[str, str]]]:
    """Extract vertex count and properties from header."""
    vertex_count = None
    in_vertex_element = False
    props: List[Tuple[str, str]] = []

    for line in header_lines:
        if line.startswith("element "):
            parts = line.split()
            if len(parts) != 3:
                continue
            name = parts[1]
            count = int(parts[2])
            in_vertex_element = name == "vertex"
            if in_vertex_element:
                vertex_count = count
            continue

        if in_vertex_element and line.startswith("property "):
            parts = line.split()
            if len(parts) == 3:
                # property float x
                props.append((parts[2], parts[1]))
            elif len(parts) == 5 and parts[1] == "list":
                # We do not support list fields in vertex records for this viewer.
                raise ViewerError("List-type vertex properties are not supported")

    if vertex_count is None:
        raise ViewerError("PLY header missing 'element vertex N'")

    if not props:
        raise ViewerError("PLY vertex element has no scalar properties")

    return vertex_count, props


def _dtype_token_to_numpy(token: str) -> str:
    table = {
        "char": "i1",
        "int8": "i1",
        "uchar": "u1",
        "uint8": "u1",
        "short": "i2",
        "int16": "i2",
        "ushort": "u2",
        "uint16": "u2",
        "int": "i4",
        "int32": "i4",
        "uint": "u4",
        "uint32": "u4",
        "float": "f4",
        "float32": "f4",
        "double": "f8",
        "float64": "f8",
    }
    if token not in table:
        raise ViewerError(f"Unsupported PLY property type: {token}")
    return table[token]


def load_positions_from_ply(path: Path) -> np.ndarray:
    """Read x/y/z from ASCII or binary PLY into (N, 3) float32 array."""
    with path.open("rb") as fp:
        header, fmt = _read_header_lines(fp)
        vertex_count, props = _parse_vertex_layout(header)

        names = [name for name, _ in props]
        for axis in ("x", "y", "z"):
            if axis not in names:
                raise ViewerError(f"PLY file missing vertex property '{axis}': {path}")

        np_fields: List[Tuple[str, str]] = []
        for name, ptype in props:
            np_fields.append((name, _dtype_token_to_numpy(ptype)))

        dtype = np.dtype(np_fields)

        if fmt == b"ascii":
            values = np.loadtxt(fp, dtype=np.float64, max_rows=vertex_count)
            if values.ndim == 1:
                values = values.reshape(1, -1)
            x = values[:, names.index("x")]
            y = values[:, names.index("y")]
            z = values[:, names.index("z")]
            return np.column_stack((x, y, z)).astype(np.float32, copy=False)

        if fmt not in (b"binary_little_endian", b"binary_big_endian"):
            raise ViewerError(f"Unsupported PLY format: {fmt.decode('ascii')}")

        endian = "<" if fmt == b"binary_little_endian" else ">"
        dtype = dtype.newbyteorder(endian)

        arr = np.fromfile(fp, dtype=dtype, count=vertex_count)
        if arr.shape[0] != vertex_count:
            raise ViewerError(f"Vertex count mismatch in {path}")

        out = np.empty((vertex_count, 3), dtype=np.float32)
        out[:, 0] = arr["x"].astype(np.float32, copy=False)
        out[:, 1] = arr["y"].astype(np.float32, copy=False)
        out[:, 2] = arr["z"].astype(np.float32, copy=False)
        return out


def sorted_frame_paths(dataset_dir: Path) -> List[Path]:
    if not dataset_dir.is_dir():
        raise ViewerError(f"Dataset directory not found: {dataset_dir}")

    indexed: List[Tuple[int, Path]] = []
    for p in dataset_dir.glob("particles_*.ply"):
        m = FRAME_RE.match(p.name)
        if m:
            indexed.append((int(m.group(1)), p))

    if not indexed:
        raise ViewerError(f"No particles_*.ply found in {dataset_dir}")

    indexed.sort(key=lambda x: x[0])
    return [p for _, p in indexed]


def reorient_positions_for_display(pts: np.ndarray) -> np.ndarray:
    """Rotate coordinates so depth motion is shown as vertical motion.

    Mapping:
    x' =  x
    y' =  z
    z' = -y
    """
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


class WCSPHViewer:
    def __init__(self, config: ViewerConfig):
        self.config = config
        self.datasets = self._discover_datasets()
        if config.dataset not in self.datasets:
            raise ViewerError(
                f"Unknown dataset '{config.dataset}'. Available: {', '.join(self.datasets)}"
            )

        self.dataset_name = config.dataset
        self.frames: List[Path] = []
        self.frame_index = 0

        self.playing = False
        self.play_fps = max(1.0, float(config.fps))
        self.last_tick = time.perf_counter()
        self.point_radius = float(config.point_radius)

        self.pc = None
        self.set_dataset(self.dataset_name, config.start_frame)

    def _discover_datasets(self) -> List[str]:
        names = [d for d in DEFAULT_DATASETS if (self.config.data_root / d).is_dir()]
        if names:
            return list(names)

        dynamic = [p.name for p in self.config.data_root.iterdir() if p.is_dir()]
        dynamic.sort()
        if not dynamic:
            raise ViewerError(f"No dataset folders found under {self.config.data_root}")
        return dynamic

    def set_dataset(self, name: str, start_frame: int = 0) -> None:
        self.frames = sorted_frame_paths(self.config.data_root / name)
        self.dataset_name = name
        self.frame_index = int(np.clip(start_frame, 0, len(self.frames) - 1))
        # During startup, Polyscope is not initialized yet.
        # Defer point-cloud registration until run().
        if self.pc is not None:
            self.load_frame(self.frame_index)

    def load_frame(self, idx: int) -> None:
        idx = int(np.clip(idx, 0, len(self.frames) - 1))
        path = self.frames[idx]
        pts = load_positions_from_ply(path)
        pts = reorient_positions_for_display(pts)

        if self.pc is None:
            self.pc = ps.register_point_cloud("particles", pts, radius=self.point_radius)
        else:
            # Keep one structure and only update positions for smoother playback.
            self.pc.update_point_positions(pts)

        self.frame_index = idx

    def step_next(self) -> None:
        self.load_frame((self.frame_index + 1) % len(self.frames))

    def step_prev(self) -> None:
        self.load_frame((self.frame_index - 1) % len(self.frames))

    def _tick_playback(self) -> None:
        if not self.playing:
            return

        now = time.perf_counter()
        period = 1.0 / max(self.play_fps, 1.0)
        if now - self.last_tick >= period:
            self.step_next()
            self.last_tick = now

    def ui(self) -> None:
        changed, ds_idx = psim.Combo(
            "Dataset",
            self.datasets.index(self.dataset_name),
            self.datasets,
        )
        if changed:
            self.set_dataset(self.datasets[ds_idx], 0)
            self.last_tick = time.perf_counter()

        changed, new_frame = psim.SliderInt("Frame", self.frame_index, 0, len(self.frames) - 1)
        if changed:
            self.load_frame(new_frame)
            self.last_tick = time.perf_counter()

        if psim.Button("Prev"):
            self.step_prev()
            self.last_tick = time.perf_counter()

        psim.SameLine()
        if psim.Button("Next"):
            self.step_next()
            self.last_tick = time.perf_counter()

        changed, self.playing = psim.Checkbox("Play", self.playing)
        if changed:
            self.last_tick = time.perf_counter()

        changed, self.play_fps = psim.SliderFloat("FPS", self.play_fps, 1.0, 300.0)
        if changed:
            self.last_tick = time.perf_counter()

        psim.TextUnformatted(f"Frames: {len(self.frames)}")
        psim.TextUnformatted(f"Current: {self.frames[self.frame_index].name}")

        self._tick_playback()

    def run(self) -> None:
        ps.init()
        ps.set_ground_plane_height(0.0)
        self.load_frame(self.frame_index)
        ps.set_program_name("WCSPH Viewer")
        ps.set_user_callback(self.ui)
        ps.show()


def parse_args() -> ViewerConfig:
    viewer_dir = Path(__file__).resolve().parent
    default_data_root = viewer_dir.parent / "data"

    parser = argparse.ArgumentParser(description="Simple polyscope renderer for WCSPH data")
    parser.add_argument("--dataset", default="wcsph", help="Dataset folder name under data/")
    parser.add_argument("--data-root", type=Path, default=default_data_root, help="Root data directory")
    parser.add_argument("--start-frame", type=int, default=0, help="Initial frame index")
    parser.add_argument("--point-radius", type=float, default=0.002, help="Point radius")
    parser.add_argument("--fps", type=float, default=30.0, help="Initial playback FPS")

    args = parser.parse_args()
    return ViewerConfig(
        data_root=args.data_root,
        dataset=args.dataset,
        start_frame=args.start_frame,
        point_radius=args.point_radius,
        fps=args.fps,
    )


def main() -> int:
    try:
        cfg = parse_args()
        app = WCSPHViewer(cfg)
        app.run()
        return 0
    except ViewerError as exc:
        print(f"[WCSPH Viewer] {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
