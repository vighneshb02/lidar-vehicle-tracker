"""
Vehicle data model and CSV serialisation helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Vehicle:
    vehicle_id: int = -1
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 0.0
    mvec_x: float = 0.0
    mvec_y: float = 0.0
    mvec_z: float = 0.0
    bbox_x_min: float = 0.0
    bbox_x_max: float = 1.0
    bbox_y_min: float = 0.0
    bbox_y_max: float = 1.0
    bbox_z_min: float = 0.0
    bbox_z_max: float = 1.0

    @classmethod
    def csv_header(cls) -> str:
        return ",".join(cls.__annotations__.keys())

    def csv_row(self) -> str:
        return ",".join(str(self.__dict__[f]) for f in self.__annotations__)


def write_frame_csv(path: Path, vehicles: Iterable[Vehicle]) -> None:
    """Write per-frame detection results to a CSV file."""
    with open(path, "w") as f:
        f.write(Vehicle.csv_header() + "\n")
        for v in vehicles:
            f.write(v.csv_row() + "\n")
