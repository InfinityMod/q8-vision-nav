# Q8 Vision Nav

A small side project over Christmas: a HASAKEE Q8 toy drone (about €35) finds its way around a room using only its own camera.
A Mac does the seeing and the steering over Wi-Fi, and the drone keeps its own stabilisation.

![The drone in front of the board, the map growing during a flight, and a visit to a plant](docs/demo.gif)

## Status

This is an experiment, not a product. It was tested with one drone, on one Mac with an M4 Pro.

What works:

- It takes off, finds a printed chessboard and holds its place in front of it.
- It builds a 3D map in metres during the flight. The chessboard gives the scale.
- It finds its position in that map. One search takes about 40 ms per picture on an M4 Pro, measured offline.
- It explores by itself for short stretches. The longest ones ran for more than 90 seconds without a key press.

What does not work yet:

- Most explorations end after less than a minute.
- It loses its place at blank walls and in dark rooms.
- Not perfect yet, still a work in progress.

## How it works

```mermaid
flowchart LR
    drone["Q8 drone"] -- "video" --> driver["Driver"]
    driver -- "sticks" --> drone
    driver -- "pictures" --> window["Flight window"]
    window -- "sticks" --> driver
    window --- board["Board hold"]
    window --- explore["Explorer"]
    window -- "pictures" --> depth["Depth: MoGe-2"]
    window -- "pictures" --> map["Room map: Memor + XFeat"]
    depth -- "metres to the next obstacle" --> window
    depth -- "metric depth" --> map
    map -- "position and route" --> window
    window -- "recording, after landing" --> worker["Map worker: Memor"]
    worker -- "stored room" --> map
```

The flight window is the only program that talks to the drone. The depth and map programs run beside it and send their
results over ROS 2, on this computer only.

### Techniques

- **Monocular depth and obstacle avoidance (MoGe-2):** [MoGe-2](https://github.com/microsoft/MoGe) (`moge-2-vitb-normal`,
  with the normal head removed for speed, running in FP16 on Apple Silicon MPS) estimates metric depth from each 640×360
  camera picture, with an empirically fitted power-law distance correction. Left, centre and right depth sectors
  (smoothed with a 5-frame median and a blank-wall check) stop forward flight when an obstacle is nearer than 1.2 m.
  An iterative least-squares floor plane fit gives height above the floor, while a 2-second odometry-frame obstacle
  memory keeps track of nearby obstacles outside the 39° horizontal field of view. (Depth Anything V2 is also supported
  as an optional backend in [config.yaml](config.yaml).)
- **Live and offline 3D mapping (Memor + MLX):** [Memor](https://facebookresearch.github.io/memor/) (DINOv3 ViT encoder,
  SparseAAT consolidator and VCT pointmap/pose/scale decoders) builds the 3D room map from single camera pictures.
  During flight, a native Apple Silicon MLX port in [localization/memor_port/](localization/memor_port/) runs 8-bit
  quantised weights (`group_size = 64`) at 256 px to bootstrap a map from scratch or grow an existing stored room in the
  background, caching encoded prefixes in `.mlx_latent.safetensors`. After landing, an offline PyTorch W8A16 worker with
  streaming dense attention updates the stored room. Redundant views are merged by geometry-aware patch fusion
  ([localization/memor_fusion.py](localization/memor_fusion.py)), and the map is scaled and levelled to gravity with the
  chessboard, 3-point RANSAC floor fitting, Umeyama Sim(3) registration
  ([localization/memor_alignment.py](localization/memor_alignment.py)) and inter-view bundle adjustment
  ([localization/view_links.py](localization/view_links.py)).
- **Relocalisation and dropout bridging (XFeat + PnP + optical flow):** [XFeat](https://github.com/verlab/accelerated_features)
  features (up to 1,500 keypoints per undistorted frame) are matched against stored keyframes by mutual nearest-neighbour
  cosine matching and solved with AP3P RANSAC (`solvePnPRansac`) plus object-space IRLS refinement (about 40 ms per
  picture offline). During turns or blur, three short-term bridges hold the pose: rolling local XFeat keyframes lifted
  with PnP-calibrated MoGe-2 depth, forward-backward pyramidal Lucas-Kanade tracking of 3D PnP inliers
  ([localization/room_map_tracking.py](localization/room_map_tracking.py)), and 6-DoF RGB-D visual odometry
  (`Scenery` in [explore.py](explore.py): Shi-Tomasi corners, forward-backward LK optical flow and Cauchy-weighted IRLS
  Gauss-Newton PnP).
- **3D voxel planning and frontier exploration:** Ray-visibility voting builds a 5 cm 3D voxel occupancy grid
  ([localization/room_map.py](localization/room_map.py)), merged with live calibrated MoGe-2 depth. A 3D Euclidean
  distance transform enforces clearance from obstacles (0.25 m) and unseen space (0.10 m). Frontiers bordering unseen
  space are ranked by width over distance, and clearance-weighted 3D Dijkstra on a 26-connected voxel graph with
  line-of-sight shortcutting plans routes around obstacles.
- **Board hold, control and system identification:** A 4-stage chessboard detector (A4 paper hull with OpenCV ECC
  alignment, saddle-point ROI corner search, forward-backward LK tracking and edge-clipped template matching) recovers
  hover pose via planar homography ([board_hold.py](board_hold.py)). PID loops with alpha-beta filtering, pitch-tilt
  feedforward and yaw deadband pulse shaping hold position and height. During calm hover, short balanced doublet pushes
  measure the drone's stick-to-velocity gain and delay via ridge regression with jackknife gating
  ([learn_response.py](learn_response.py)) and store trim in `calibration.json`.
- **Drone link and local ROS 2 stack:** [hasakee_driver.py](hasakee_driver.py) talks to the Q8 over its 25 Hz UDP control
  protocol (11-byte packets) and RTSP/RTP MJPEG stream, patching the camera's malformed JPEG DRI header and dropping
  queued frames for low latency. The flight window, depth node and map nodes communicate locally over ROS 2 Jazzy with
  CycloneDDS bound to loopback (`127.0.0.1`).

### Parts

| Part | File | What it does |
| --- | --- | --- |
| Driver | [hasakee_driver.py](hasakee_driver.py) | Receives the video, sends stick values and commands |
| Flight window | [mac_teleop.py](mac_teleop.py), [flight_dashboard.py](flight_dashboard.py) | Reads the keys, decides who steers, records the flight |
| Board hold | [board_hold.py](board_hold.py) | Finds the chessboard, stays in front of it, learns the drift |
| Stick response | [learn_response.py](learn_response.py) | Works out from recordings how the drone reacts to each stick |
| Explorer | [explore.py](explore.py) | Flies on while the way is clear, turns away from obstacles, keeps the height |
| ROS link | [ros_link.py](ros_link.py), [explore_relay.py](explore_relay.py) | Brings depth and position from ROS 2 into the flight window |
| Depth | [perception/depth_bridge.py](perception/depth_bridge.py), [perception/q8_depth.py](perception/q8_depth.py) | Estimates distances in metres from one picture |
| Live map | [localization/live_memor_ros.py](localization/live_memor_ros.py) | Builds the map with Memor during the flight and plans the way |
| Memor on MLX | [localization/memor_port/](localization/memor_port/) | Runs Memor on Apple Silicon with 8-bit weights |
| Stored map | [localization/room_map_ros.py](localization/room_map_ros.py), [localization/room_map.py](localization/room_map.py) | Finds the position in a stored room with XFeat and plans the way |
| Map worker | [localization/memor_worker.py](localization/memor_worker.py) | Adds a recorded flight to the stored room after landing |
| Replay | [replay_live.py](replay_live.py) | Plays a recording through the same programs, without a drone |

## What you need

- A HASAKEE Q8 drone (about €35).
- A Mac with Apple Silicon. The map worker alone needs about 13 GB of memory.
- About 45 GB of free disk space, most of it for the Memor weights.
- ROS 2 Jazzy with RViz, `cv_bridge` and CycloneDDS, for example from [RoboStack](https://robostack.github.io/).
- `ffmpeg` and `uv`.
- A Hugging Face account with access to the [Memor weights](https://huggingface.co/facebook/memor). You have to ask for it.
- A printer.

For flying by hand and holding in front of the board you need neither ROS 2 nor Memor.

## Install

Run everything from the project folder.

1. Install the tools:

   ```bash
   brew install ffmpeg uv
   ```

2. Create a ROS 2 Jazzy environment and activate it. With conda and RoboStack:

   ```bash
   conda create -n q8 -c robostack-jazzy -c conda-forge python=3.12 ros-jazzy-desktop ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-cv-bridge py-opencv=4.13
   conda activate q8
   ```

3. Install the Python packages into it:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the depth model, XFeat and the Memor code. Memor gets its own Python environment:

   ```bash
   localization/install_moge.sh
   localization/install_room_map.sh
   localization/install_memor.sh
   ```

5. Download the Memor weights (33 GB). Do this after step 4, because `install_memor.sh` stops if its folder already exists:

   ```bash
   hf auth login
   hf download facebook/memor config.json model.safetensors --local-dir localization/third_party/memor/weights
   ```

6. Convert the weights for the live map. The result is about 9 GB in `localization/third_party/memor/weights_mlx_q8`:

   ```bash
   python localization/memor_port/memor_mlx_export.py --src localization/third_party/memor/weights
   ```

   Keep the 33 GB file. The map worker uses it after each explore flight.

If the weights are in another folder, change `localization.memor_weights` in [config.yaml](config.yaml).

## Print the board

Print [localization/checkerboard.pdf](localization/checkerboard.pdf) on upright A4 at 100 %, without "fit to page".
Then measure it: **the 10 squares must be exactly 170 mm across.** The map takes its metres from this board, so a wrong
size gives wrong heights and distances. Fix the sheet upright and flat, in good light, at the height where the drone should
hover, on a wall or door that is clearly darker than the paper: the program looks for the white sheet.

Optional: measure your camera's field of view, on the drone's Wi-Fi. The drone stays in your hand and cannot take off here.

```bash
python localization/calibrate_camera.py
```

Put the result into `drone.camera_hfov_deg` in [config.yaml](config.yaml).

## Fly

Read [Safety](#safety) first. Switch the drone on, join its Wi-Fi and click the flight window, so that it gets the keys.
Finish the install before that: on the drone's Wi-Fi the Mac usually has no internet.

Put the drone on the floor about 2 m in front of the board, with the camera towards it. Leave free space behind it, because
it backs off after takeoff.

Start with the board. After `T` the drone looks for it, holds in front of it and learns its drift and stick response:

```bash
./launch_mac.sh teleop --to-board
```

Then explore. Press `T`, wait until it holds in front of the board, then press `X`:

```bash
./launch_mac.sh explore
```

The first explore flight has no stored room, so it builds the map live. After the flight, the map worker stores the room
in `runs/room`. Later flights use the newest stored room and keep extending it in the background with the MLX live map. Before you start again, wait until a new
`room_*.npz` file appears there; the progress is in `runs/room/worker.log`. Every start of `launch_mac.sh` stops the worker,
and it goes on only after the next `explore` flight.

| Command | What it does |
| --- | --- |
| `./launch_mac.sh teleop` | Fly by hand |
| `./launch_mac.sh teleop --to-board` | Catch the board after takeoff and calibrate |
| `./launch_mac.sh explore` | Explore with the newest stored room, or with a live map if there is none |
| `./launch_mac.sh explore --live-memor` | Also build a live map although a room is stored |
| `./launch_mac.sh explore --fresh-memor` | Ignore stored rooms and start a new map, kept apart in `runs/fresh` |

`explore` does not start when less than 50 % of the processor is free. `Q8_BUSY_OK=1 ./launch_mac.sh explore` starts anyway.

| Key | Action |
| --- | --- |
| `SPACE` | **Emergency stop: the motors stop and the drone falls** |
| `G` | Land |
| `T` | Take off |
| `W` `S` / `A` `D` | Forward, back / left, right |
| `I` `K` / `J` `L` | Up, down / turn left, turn right |
| `X` | Exploring on and off (only with `explore`) |
| `P` | Pause or resume exploring |
| `B` | Hold in front of the board when it is in view |
| `M` | Measure the stick response again (needs a recording, as with `--to-board`) |
| `+` `-` | Stick strength |
| `Q` | Land and quit |

Flight keys always win over the program. `U` starts the motors without a takeoff, `C` calibrates the gyro on the ground.

## Replay without a drone

A replay runs a recorded flight through the depth model, the stored room and RViz. It never connects to the drone. This
repository contains no recordings, so you need one of your own, and a stored room.

```bash
python replay_live.py runs/hover/<flight>
python replay_live.py runs/hover/<flight> --start 20 --speed 0.5 --room runs/room/<room>.npz
```

Here `SPACE` pauses, `[` and `]` jump 10 seconds, `R` starts again and `Q` quits. Do not run a replay during a flight:
both use the same ROS topics.

To build or extend a stored room from a recording that shows a flight in front of the board:

```bash
PYTHONPATH= localization/third_party/memor/env/bin/python localization/memor_worker.py runs/hover/<flight>
```

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python -m pytest -q
```

They need no drone. Tests that need a missing download or package are skipped.

## Safety

- Propellers can hurt eyes, fingers and hair. Use propeller guards if you have them, and wear eye protection.
- Fly only indoors, in a private room, with no other people and no animals near.
- Keep the flight window in front and a finger on `G` and `SPACE`. Without the keyboard you cannot stop the drone.
- Try `teleop` and both stop keys before the first `explore`.
- The camera sees only what is ahead. The drone does not see the ceiling, or what is beside and behind it.

Known failures:

- Position, height and distance can be wrong. A wrong height has flown the drone into the ceiling.
- Blank walls, dim light and blurred pictures make it lose its place.
- When it cannot find the board, has no usable picture or does not know its height, it tries to land where it is.
- Other busy programs on the Mac slow down the picture analysis and make the control worse.

The limits were measured for one drone and one room. Check them for your drone and your room before you explore:

| Limit | Value | Where |
| --- | --- | --- |
| Flying height above the floor | 0.7 to 1.5 m | `LOW_M`, `HIGH_M` in [explore.py](explore.py) |
| Height held with the map | 0.65 to 1.45 m | `HOLD_Z`, `CRUISE_Z` in [explore.py](explore.py) |
| No climbing above | 1.45 m | `CEILING_Z` in [explore.py](explore.py) |
| Heights where the map plans routes | 0.4 to 1.6 m | `LOW`, `HIGH` in [localization/room_map.py](localization/room_map.py) |
| Counts as an obstacle ahead | nearer than 1.2 m | `STOP_M` in [explore_relay.py](explore_relay.py) |
| Exploring speed | 0.15 m/s | `SPEED` in [explore.py](explore.py) |
| Distance to the board | 1.7 m | `DISTANCE` in [board_hold.py](board_hold.py) |
| Camera angle | 14 degrees down | `CAMERA_DOWN` in [perception/q8_depth.py](perception/q8_depth.py) |

There is no warranty. You fly at your own risk and are responsible for following your local rules.

## Licences

**This project as a whole is not open source. Use it only for noncommercial research.**

- My own code is under the [MIT licence](LICENSE).
- [localization/memor_port/](localization/memor_port/) is derived from Memor and stays under the
  [FAIR Noncommercial Research License](localization/memor_port/LICENSE), which includes an acceptable use policy.
- The Memor weights, and the weights you convert from them, are under the same FAIR licence.
- Maps made with Memor are noncommercial too. That includes the ones in [docs/demo.gif](docs/demo.gif).
- The MoGe-2 weights are under CC BY-NC-SA 4.0, so they are noncommercial too.

No weights are included here. The install steps download them from their owners.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list.

This project has no connection to HASAKEE, Meta or Microsoft.

## Credits

The map is built with [Memor](https://facebookresearch.github.io/memor/) by Meta and Carnegie Mellon University. Without
it this project would not exist. If you use it in your research, please cite:

```bibtex
@article{keetha2026memor,
  title   = {{Memor}: Scaling Flexible Memory Decoding for Spatial Intelligence},
  author  = {Nikhil Keetha and Yuchen Zhang and Johannes Sch{\"o}nberger and Duncan Zauss
             and Manuel Lopez-Antequera and Mehar Khurana and Darshil Jariwala and Minsik Jeon
             and Saksham Sharma and Jay Karhade and Omar Alama and Lorenzo Bertoni
             and Linfei Pan and Kevin Sheridan and Khiem Vuong and Jensen Zhou
             and Christian Richardt and Peter Hedman and Samuel Rota Bul{\`o}
             and Shubham Tulsiani and Sebastian Scherer and Wenshan Wang
             and Deva Ramanan and Peter Kontschieder},
  journal = {arXiv preprint},
  year    = {2026}
}
```

Thanks also to [XFeat](https://github.com/verlab/accelerated_features) (finding the position),
[MoGe](https://github.com/microsoft/MoGe) (depth), [DINOv3](https://github.com/facebookresearch/dinov3) (the image encoder
inside Memor), [MLX](https://github.com/ml-explore/mlx) and [ROS 2](https://docs.ros.org/en/jazzy/).

Built with DINOv3.
