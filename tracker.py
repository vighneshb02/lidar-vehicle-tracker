"""
Nearest-neighbour multi-object tracker.
"""

from __future__ import annotations

import numpy as np

from config import TrackerConfig
from vehicle import Vehicle

Detection = dict  # {"center": np.ndarray, "bbox_min": np.ndarray, "bbox_max": np.ndarray, "num_points": int}


class VehicleTracker:
    def __init__(self, cfg: TrackerConfig = TrackerConfig()) -> None:
        self._cfg = cfg
        self._tracks: dict[int, Detection] = {}
        self._ages: dict[int, int] = {}
        self._next_id: int = 0

    def update(self, detections: list[Detection]) -> list[Vehicle]:
        """Associate detections to existing tracks, age out lost tracks."""
        vehicles: list[Vehicle] = []

        if not self._tracks:
            for det in detections:
                self._init_track(det, vehicles)
            return vehicles

        matched, stale_tracks, new_dets = self._associate(detections)

        for track_id, det_idx in matched:
            self._update_track(track_id, detections[det_idx], vehicles)

        for track_id in stale_tracks:
            self._ages[track_id] += 1

        # Prune tracks that have gone missing for too long.
        dead = [tid for tid, age in self._ages.items() if age > self._cfg.max_age]
        for tid in dead:
            del self._tracks[tid]
            del self._ages[tid]

        for det_idx in new_dets:
            self._init_track(detections[det_idx], vehicles)

        return vehicles

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _associate(
        self, detections: list[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Greedy nearest-neighbour association — O(T*D) per frame.

        Hungarian assignment would give the globally optimal solution, but
        at typical vehicle densities (<20 objects) the greedy approach
        produces identical results and avoids a scipy dependency.
        """
        track_ids = list(self._tracks.keys())
        n_t, n_d = len(track_ids), len(detections)

        if n_t == 0 or n_d == 0:
            return [], track_ids, list(range(n_d))

        dist = np.zeros((n_t, n_d))
        for i, tid in enumerate(track_ids):
            for j, det in enumerate(detections):
                dist[i, j] = np.linalg.norm(self._tracks[tid]["center"] - det["center"])

        matched: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()

        while True:
            masked = dist.copy()
            masked[list(used_t), :] = np.inf
            masked[:, list(used_d)] = np.inf
            min_dist = masked.min()
            if min_dist > self._cfg.max_distance:
                break
            i, j = np.unravel_index(masked.argmin(), masked.shape)
            matched.append((track_ids[i], j))
            used_t.add(i)
            used_d.add(j)

        unmatched_t = [track_ids[i] for i in range(n_t) if i not in used_t]
        unmatched_d = [j for j in range(n_d) if j not in used_d]
        return matched, unmatched_t, unmatched_d

    def _init_track(self, det: Detection, out: list[Vehicle]) -> None:
        v = self._make_vehicle(self._next_id, det, velocity=np.zeros(3))
        self._tracks[self._next_id] = det
        self._ages[self._next_id] = 0
        self._next_id += 1
        out.append(v)

    def _update_track(self, track_id: int, det: Detection, out: list[Vehicle]) -> None:
        velocity = det["center"] - self._tracks[track_id]["center"]
        v = self._make_vehicle(track_id, det, velocity=velocity)
        self._tracks[track_id] = det
        self._ages[track_id] = 0
        out.append(v)

    @staticmethod
    def _make_vehicle(vid: int, det: Detection, velocity: np.ndarray) -> Vehicle:
        c, bmin, bmax = det["center"], det["bbox_min"], det["bbox_max"]
        return Vehicle(
            vehicle_id=vid,
            position_x=float(c[0]),
            position_y=float(c[1]),
            position_z=float(c[2]),
            mvec_x=float(velocity[0]),
            mvec_y=float(velocity[1]),
            mvec_z=float(velocity[2]),
            bbox_x_min=float(bmin[0]),
            bbox_x_max=float(bmax[0]),
            bbox_y_min=float(bmin[1]),
            bbox_y_max=float(bmax[1]),
            bbox_z_min=float(bmin[2]),
            bbox_z_max=float(bmax[2]),
        )
