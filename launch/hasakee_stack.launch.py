import os
import sys
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _setup_nodes(context):
    cfg_path = LaunchConfiguration("config").perform(context)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    # all child processes (depth, map, rviz) inherit this; without it macOS drops most raw frames
    dds_profile = os.path.join(base_dir, "fastdds_large_frames.xml")
    os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", dds_profile)
    os.environ.setdefault("FASTDDS_DEFAULT_PROFILES_FILE", dds_profile)
    cfg = {}
    if cfg_path and os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    d_cfg = cfg.get("drone", {})
    depth_cfg = cfg.get("depth", {})
    rviz_cfg = cfg.get("rviz", {})
    launch_rviz_arg = LaunchConfiguration("rviz").perform(context).lower()
    if launch_rviz_arg in ("true", "1", "yes"):
        launch_rviz = True
    elif launch_rviz_arg in ("false", "0", "no"):
        launch_rviz = False
    else:
        launch_rviz = bool(rviz_cfg.get("launch_rviz", True))

    depth_script = os.path.join(base_dir, "perception", "depth_bridge.py")
    python_path = os.pathsep.join(
        part for part in (base_dir, os.environ.get("PYTHONPATH", "")) if part
    )

    actions = []
    live_map = LaunchConfiguration("live_map").perform(context) == "memor"
    stored_room = LaunchConfiguration("stored_room").perform(context)

    if bool(depth_cfg.get("enabled", True)):
        depth_cmd = [
            sys.executable,
            depth_script,
            "--ros-args",
            "-p",
            f"depth_model_id:={depth_cfg.get('depth_model_id', 'moge-2-vitb')}",
            "-p",
            f"use_mps:={'true' if depth_cfg.get('use_mps', True) else 'false'}",
            "-p",
            f"depth_input_height:={int(depth_cfg.get('depth_input_height', 252))}",
            "-p",
            f"camera_hfov_deg:={float(d_cfg.get('camera_hfov_deg', 39.0))}",
        ]
        actions.append(
            ExecuteProcess(
                cmd=depth_cmd,
                additional_env={
                    "KMP_DUPLICATE_LIB_OK": "TRUE",
                    "PYTHONPATH": python_path,
                },
                output="screen",
            )
        )

    if live_map:
        save_live = LaunchConfiguration("save_live_memor").perform(context) == "true"
        memor_cmd = [
            "nice",
            "-n",
            "5",
            sys.executable,
            os.path.join(base_dir, "localization", "live_memor_ros.py"),
        ]
        if save_live:
            memor_cmd += ["--save-dir", os.path.join(base_dir, "runs", "room")]
        if not stored_room:
            # No stored .npz map yet: live_memor_ros owns live board scaling, Discovery frontiers, and /drone/stored_room_fix.
            memor_cmd.append("--standalone")
        actions.append(
            ExecuteProcess(
                cmd=memor_cmd,
                additional_env={"PYTHONPATH": python_path},
                output="screen",
            )
        )

    if stored_room:
        bg_memor = LaunchConfiguration("bg_memor").perform(context) == "true"
        room_cmd = ["nice", "-n", "10", sys.executable, os.path.join(base_dir, "localization", "room_map_ros.py"), stored_room]
        if not live_map:
            if bg_memor:
                # RViz draws ONLY the clean bi-directional joint Memor cloud (/drone/stored_room_points) — no MoGe-2 ghost copies.
                room_cmd.append("--live-memor-bg")
            else:
                room_cmd.append("--publish-live-cloud")
        actions.append(
            ExecuteProcess(
                cmd=room_cmd,
                additional_env={"PYTHONPATH": python_path},
                output="screen",
            )
        )

    if launch_rviz:
        rviz_rel = str(rviz_cfg.get("config_file", "rviz/hasakee_q8.rviz"))
        rviz_path = (
            rviz_rel if os.path.isabs(rviz_rel) else os.path.join(base_dir, rviz_rel)
        )
        # they publish in different map frames; the .rviz file can only name one
        rviz_cmd = [
            "rviz2",
            "-f",
            "start_place" if (stored_room or live_map) else "odom",
        ]
        if os.path.exists(rviz_path):
            rviz_cmd.extend(["-d", rviz_path])
        actions.append(
            ExecuteProcess(
                cmd=rviz_cmd,
                output="screen",
            )
        )

    return actions


def generate_launch_description():
    default_cfg = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config", default_value=default_cfg, description="Path to config.yaml"
            ),
            DeclareLaunchArgument(
                "rviz", default_value="auto", description="auto | true | false"
            ),
            DeclareLaunchArgument(
                "live_map",
                default_value="false",
                choices=["false", "memor"],
                description="memor = build the room map with Memor while flying and show it in RViz",
            ),
            DeclareLaunchArgument(
                "save_live_memor",
                default_value="false",
                choices=["true", "false"],
                description="Save the live streaming Memor map to runs/room on clean shutdown (only used with live_map:=memor)",
            ),
            DeclareLaunchArgument(
                "bg_memor",
                default_value="true",
                choices=["true", "false"],
                description="Run background seeded MLX Memor to render unrendered areas live into stored_room",
            ),
            DeclareLaunchArgument(
                "stored_room",
                default_value="",
                description="Finished room map (runs/room/*.npz) to show the drone's place and a planned way in",
            ),
            OpaqueFunction(function=_setup_nodes),
        ]
    )
