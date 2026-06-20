"""
Entry point for the LiDAR vehicle detection and tracking pipeline.

Usage:
    python main.py <data_dir> [options]

See `python main.py --help` for the full argument list.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import open3d as o3d
from tqdm.auto import trange

from config import (
    ClusterConfig,
    FilterConfig,
    GroundRemovalConfig,
    MotionDetectionConfig,
    PreprocessConfig,
    TrackerConfig,
)
from pipeline import (
    cluster,
    extract_moving_points,
    filter_vehicle_clusters,
    load_point_cloud,
    preprocess,
    remove_ground,
)
from tracker import VehicleTracker
from vehicle import write_frame_csv

logger = logging.getLogger(__name__)


def run(
    data_path: Path,
    output_path: Path,
    start_index: int,
    end_index: int,
    preprocess_cfg: PreprocessConfig,
    ground_cfg: GroundRemovalConfig,
    motion_cfg: MotionDetectionConfig,
    cluster_cfg: ClusterConfig,
    filter_cfg: FilterConfig,
    tracker_cfg: TrackerConfig,
    debug: bool = False,
) -> None:
    pcd_files = sorted(data_path.glob("*.pcd"), key=lambda p: int(p.stem))
    if end_index < 0:
        end_index = len(pcd_files) + end_index

    # The first frame serves as the static background reference.
    # A clean background can be captured from any empty scene scan.
    background = load_point_cloud(data_path / f"{start_index}.pcd")
    background = preprocess(background, preprocess_cfg)
    background = remove_ground(background, ground_cfg)

    # No vehicles in the background frame; write an empty result.
    write_frame_csv(output_path / f"{start_index}.csv", [])

    tracker = VehicleTracker(tracker_cfg)

    vis: o3d.visualization.Visualizer | None = None
    if debug:
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=800, height=600)

    for frame_idx in trange(start_index + 1, end_index + 1, desc="Processing frames"):
        pcd = load_point_cloud(data_path / f"{frame_idx}.pcd")
        pcd = preprocess(pcd, preprocess_cfg)
        pcd = remove_ground(pcd, ground_cfg)

        moving = extract_moving_points(pcd, background, motion_cfg)
        labels = cluster(moving, cluster_cfg)
        detections = filter_vehicle_clusters(moving, labels, filter_cfg)
        vehicles = tracker.update(detections)

        write_frame_csv(output_path / f"{frame_idx}.csv", vehicles)

        if debug and vis is not None:
            vis.clear_geometries()
            vis.add_geometry(moving)
            vis.poll_events()
            vis.update_renderer()

        logger.debug("Frame %d: %d vehicles", frame_idx, len(vehicles))

    if vis is not None:
        vis.destroy_window()

    logger.info("Done. Results written to %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LiDAR-based vehicle detection and tracking pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "data_path",
        type=Path,
        help="Directory containing sequentially named .pcd files",
    )
    p.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("results"),
        help="Output directory for per-frame CSV files",
    )
    p.add_argument(
        "-s",
        "--start_index",
        type=int,
        default=0,
        help="Index of the first frame to process",
    )
    p.add_argument(
        "-e",
        "--end_index",
        type=int,
        default=-1,
        help="Index of the last frame (-1 = last available)",
    )
    p.add_argument(
        "--voxel_size", type=float, default=0.05, help="Downsampling voxel size (m)"
    )
    p.add_argument(
        "--distance_threshold",
        type=float,
        default=0.4,
        help="Motion detection distance threshold (m)",
    )
    p.add_argument(
        "--ransac_iterations",
        type=int,
        default=1000,
        help="RANSAC iterations for ground removal",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Open an Open3D window to visualise moving points per frame",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="Enable DEBUG-level logging"
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    args.output_path.mkdir(parents=True, exist_ok=True)

    run(
        data_path=args.data_path,
        output_path=args.output_path,
        start_index=args.start_index,
        end_index=args.end_index,
        preprocess_cfg=PreprocessConfig(voxel_size=args.voxel_size),
        ground_cfg=GroundRemovalConfig(num_iterations=args.ransac_iterations),
        motion_cfg=MotionDetectionConfig(distance_threshold=args.distance_threshold),
        cluster_cfg=ClusterConfig(),
        filter_cfg=FilterConfig(),
        tracker_cfg=TrackerConfig(),
        debug=args.debug,
    )
