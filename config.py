"""
Central configuration for the detection and tracking pipeline.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreprocessConfig:
    # Voxel size controls the density/speed tradeoff.  0.05 m gives a good
    # balance for typical roadside LiDAR at ~10 Hz.
    voxel_size: float = 0.05


@dataclass(frozen=True)
class GroundRemovalConfig:
    # 0.25 m threshold is tight enough to catch tilted ground planes without
    # accidentally eating low-riding vehicle undersides.
    distance_threshold: float = 0.25
    ransac_n: int = 3
    num_iterations: int = 1000


@dataclass(frozen=True)
class MotionDetectionConfig:
    # Distance a point must move relative to the background frame to be
    # considered dynamic.  Increase in windy / high-vibration environments.
    distance_threshold: float = 0.4


@dataclass(frozen=True)
class ClusterConfig:
    eps: float = 1.5
    min_points: int = 3


@dataclass(frozen=True)
class FilterConfig:
    # Point count bounds exist to discard noise clusters and merged/split
    # super-clusters that don't correspond to single vehicles.
    min_cluster_size: int = 3
    max_cluster_size: int = 2000

    # Bounding-box extent limits (meters). Values chosen for passenger cars
    # and light trucks at crossroad distances.
    max_xy_extent: float = 15.0
    max_z_extent: float = 6.0
    min_z_extent: float = 0.15

    # Aspect ratio cap filters out fence-line detections and long shadows.
    max_aspect_ratio: float = 25.0


@dataclass(frozen=True)
class TrackerConfig:
    # Gate radius for nearest-neighbour association.  4 m covers typical
    # inter-frame displacement at 10 Hz for vehicles up to ~40 m/s.
    max_distance: float = 4.0
    # Frames a track survives without a matching detection before deletion.
    max_age: int = 5
