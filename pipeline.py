"""
LiDAR perception pipeline: load → preprocess → ground removal →
motion segmentation → clustering → geometric filtering.

Each stage is a pure function to keep testing and parameter sweeps easy.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import open3d as o3d

from config import (
    ClusterConfig,
    FilterConfig,
    GroundRemovalConfig,
    MotionDetectionConfig,
    PreprocessConfig,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------


def load_point_cloud(path: Path) -> o3d.geometry.PointCloud:
    return o3d.io.read_point_cloud(str(path))


# -----------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------


def preprocess(
    pcd: o3d.geometry.PointCloud, cfg: PreprocessConfig
) -> o3d.geometry.PointCloud:
    """Voxel downsample to control point density.

    Skipped when voxel_size <= 0 so callers can disable it without
    branching on their side.
    """
    if cfg.voxel_size > 0:
        return pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
    return pcd


def remove_ground(
    pcd: o3d.geometry.PointCloud, cfg: GroundRemovalConfig
) -> o3d.geometry.PointCloud:
    """Strip the dominant planar surface via RANSAC.

    RANSAC is preferred over height thresholding because it handles
    sloped roads and sensor tilt without per-scene calibration.
    """
    _, inliers = pcd.segment_plane(
        distance_threshold=cfg.distance_threshold,
        ransac_n=cfg.ransac_n,
        num_iterations=cfg.num_iterations,
    )
    return pcd.select_by_index(inliers, invert=True)


# -----------------------------------------------------------------------
# Motion segmentation
# -----------------------------------------------------------------------


def extract_moving_points(
    current: o3d.geometry.PointCloud,
    background: o3d.geometry.PointCloud,
    cfg: MotionDetectionConfig,
) -> o3d.geometry.PointCloud:
    """Isolate dynamic points by nearest-neighbour distance to a static reference frame.

    Frame-differencing in 3D is fast and assumption-free. It doesn't
    require optical flow, scene flow estimation, or ego-motion correction
    because the sensor is fixed at a roadside installation.
    """
    if len(current.points) == 0 or len(background.points) == 0:
        return current

    distances = np.asarray(current.compute_point_cloud_distance(background))
    dynamic_indices = np.where(distances > cfg.distance_threshold)[0]

    moving = o3d.geometry.PointCloud()
    moving.points = o3d.utility.Vector3dVector(
        np.asarray(current.points)[dynamic_indices]
    )
    return moving


# -----------------------------------------------------------------------
# Clustering and geometric filtering
# -----------------------------------------------------------------------


def cluster(pcd: o3d.geometry.PointCloud, cfg: ClusterConfig) -> np.ndarray:
    """DBSCAN cluster labels; -1 indicates noise."""
    if len(pcd.points) == 0:
        return np.array([])
    return np.array(
        pcd.cluster_dbscan(eps=cfg.eps, min_points=cfg.min_points, print_progress=False)
    )


def filter_vehicle_clusters(
    pcd: o3d.geometry.PointCloud,
    labels: np.ndarray,
    cfg: FilterConfig,
) -> list[dict]:
    """Apply geometric heuristics to discard non-vehicle clusters.

    The size and aspect-ratio thresholds encode domain knowledge about
    passenger cars and light trucks.  They intentionally reject pedestrians
    (too small in XY), buildings (too large), and fences (extreme aspect
    ratio).
    """
    detections: list[dict] = []

    if labels.size == 0 or labels.max() < 0:
        return detections

    points = np.asarray(pcd.points)

    for cid in range(labels.max() + 1):
        indices = np.where(labels == cid)[0]
        cluster_pts = points[indices]
        n = len(cluster_pts)

        if not (cfg.min_cluster_size <= n <= cfg.max_cluster_size):
            continue

        bbox_min = cluster_pts.min(axis=0)
        bbox_max = cluster_pts.max(axis=0)
        extent = bbox_max - bbox_min

        if extent[0] > cfg.max_xy_extent or extent[1] > cfg.max_xy_extent:
            continue
        if not (cfg.min_z_extent <= extent[2] <= cfg.max_z_extent):
            continue

        nonzero = extent[extent > 0.05]
        min_dim = nonzero.min() if nonzero.size > 0 else 0.05
        aspect = extent.max() / (min_dim + 1e-6)
        if aspect > cfg.max_aspect_ratio:
            continue

        detections.append(
            {
                "center": (bbox_min + bbox_max) / 2.0,
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "num_points": n,
            }
        )

    logger.debug("Frame produced %d valid detections", len(detections))
    return detections
