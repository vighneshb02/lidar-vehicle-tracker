# LiDAR-Based Vehicle Detection & Tracking

A real-time pipeline for detecting and tracking vehicles in sequential LiDAR point cloud frames. It processes raw `.pcd` files from a fixed roadside sensor, segments moving objects against a static background, and maintains per-vehicle identities across frames. Output is a set of per-frame CSV files containing each vehicle's 3D position, bounding box, and inter-frame motion vector.

---

## Pipeline Architecture

```
 .pcd frames (sequential)
        │
        ▼
┌───────────────────┐
│   Voxel Downsample│  Reduce point density for consistent processing speed
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Ground Removal   │  RANSAC plane fitting — handles sloped roads without
│  (RANSAC)         │  per-scene height calibration
└────────┬──────────┘
         │
         ▼
┌───────────────────┐     ┌─────────────────────┐
│  Motion Detection │◄────│  Background Frame   │  First static frame used
│  (frame diff)     │     │  (frame 0)          │  as the reference scan
└────────┬──────────┘     └─────────────────────┘
         │
         ▼
┌───────────────────┐
│  DBSCAN Clustering│  Groups dynamic points into candidate objects
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Geometric Filter │  Discards pedestrians, fences, noise via
│                   │  bbox extent + aspect ratio heuristics
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Nearest-Neighbour│  Maintains vehicle IDs across frames;
│  Tracker          │  computes per-frame motion vectors
└────────┬──────────┘
         │
         ▼
  Per-frame CSV output
  (vehicle_id, position, bbox, motion vector)
```

---

## Setup

**Requirements:** Python 3.10+

```bash
git clone https://github.com/vighnesb02/lidar-vehicle-tracker.git
cd lidar-vehicle-tracker

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## Usage

### Basic run

```bash
python main.py /path/to/pcd_dataset -o results/
```

Frames must be named `0.pcd`, `1.pcd`, `2.pcd`, ... in the data directory. Results are written as `0.csv`, `1.csv`, ... in the output directory.

### Process a specific frame range

```bash
python main.py /path/to/pcd_dataset -o results/ -s 5 -e 120
```

### Tune detection parameters

```bash
python main.py /path/to/pcd_dataset \
  --voxel_size 0.08 \
  --distance_threshold 0.3 \
  --ransac_iterations 500
```

### Debug mode (Open3D visualiser)

Renders the moving-point cloud for each frame in an interactive window. Useful for parameter tuning.

```bash
python main.py /path/to/pcd_dataset --debug
```

### Verbose logging

```bash
python main.py /path/to/pcd_dataset -v
```

---

## Output Format

Each frame produces a CSV with one row per detected vehicle:

| Field | Description |
|---|---|
| `vehicle_id` | Persistent ID across frames |
| `position_x/y/z` | 3D centroid of the bounding box (meters) |
| `mvec_x/y/z` | Inter-frame displacement vector (meters/frame) |
| `bbox_x/y/z_min/max` | Axis-aligned bounding box corners |

---

## Configuration

All algorithm parameters live in `config.py` as frozen dataclasses. Edit them directly for persistent changes, or pass the CLI flags listed above for one-off runs.

| Config class | Controls |
|---|---|
| `PreprocessConfig` | Voxel downsampling size |
| `GroundRemovalConfig` | RANSAC plane fitting thresholds |
| `MotionDetectionConfig` | Dynamic point distance threshold |
| `ClusterConfig` | DBSCAN `eps` and `min_points` |
| `FilterConfig` | Bounding box size and aspect ratio limits |
| `TrackerConfig` | Association gate distance, track max age |

---

## Tech Stack

| Component | Library |
|---|---|
| Point cloud I/O & processing | `open3d >= 0.18` |
| Array operations | `numpy >= 1.24` |
| Progress display | `tqdm >= 4.65` |
| Language | Python 3.10+ |

---

## Project Structure

```
lidar-vehicle-tracker/
├── main.py          # CLI entry point and top-level orchestration
├── pipeline.py      # Stateless perception stages (preprocess → cluster)
├── tracker.py       # VehicleTracker — nearest-neighbour MOT
├── vehicle.py       # Vehicle dataclass and CSV serialisation
├── config.py        # All algorithm parameters in one place
└── requirements.txt
```
