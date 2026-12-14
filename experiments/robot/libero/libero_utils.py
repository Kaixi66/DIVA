"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import os
import gc

# Use headless EGL rendering by default for LIBERO evals. This avoids falling
# back to a brittle backend/device selection path in robosuite offscreen reads.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if _cuda_visible_devices and os.environ.get("MUJOCO_EGL_DEVICE_ID") is None:
    _first_visible_device = _cuda_visible_devices.split(",")[0].strip()
    if _first_visible_device.isdigit():
        os.environ["MUJOCO_EGL_DEVICE_ID"] = _first_visible_device

import imageio
import numpy as np
import tensorflow as tf
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from experiments.robot.robot_utils import (
    DATE,
    DATE_TIME,
)


def get_libero_env(task, model_family, resolution=256):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    render_gpu_device_id = -1
    mujoco_egl_device_id = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if mujoco_egl_device_id is not None and mujoco_egl_device_id.isdigit():
        render_gpu_device_id = int(mujoco_egl_device_id)

    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
        "render_gpu_device_id": render_gpu_device_id,
        # We set the full simulator state before each episode, so rebuilding the
        # MuJoCo sim on every reset is unnecessary and can destabilize offscreen rendering.
        "hard_reset": False,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def reset_libero_egl_display() -> None:
    """Tear down robosuite's process-global EGL display so a fresh one is created next episode."""
    if os.environ.get("MUJOCO_GL", "").lower().strip() != "egl":
        return

    try:
        from robosuite.renderers.context import egl_context

        egl_display = getattr(egl_context, "EGL_DISPLAY", None)
        if egl_display is None or egl_display == egl_context.EGL.EGL_NO_DISPLAY:
            return

        egl_context.EGL.eglMakeCurrent(
            egl_display,
            egl_context.EGL.EGL_NO_SURFACE,
            egl_context.EGL.EGL_NO_SURFACE,
            egl_context.EGL.EGL_NO_CONTEXT,
        )
        egl_context.EGL.eglTerminate(egl_display)
        egl_context.EGL.eglReleaseThread()
        egl_context.EGL_DISPLAY = None
        gc.collect()
    except Exception:
        pass


def get_libero_dummy_action(model_family: str):
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


def get_libero_image(obs):
    """Extracts third-person image from observations and preprocesses it."""
    img = obs["agentview_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def get_libero_wrist_image(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robot0_eye_in_hand_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def _slugify_for_path(text: str, max_len: int = 180) -> str:
    """Convert arbitrary text into a filesystem-friendly slug."""
    sanitized = "".join(ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "rollout"
    return sanitized[:max_len] if len(sanitized) > max_len else sanitized


def save_rollout_video(rollout_images, idx, success, task_description, log_file=None, run_id=None):
    """Saves an MP4 replay of an episode."""
    rollout_run_name = _slugify_for_path(run_id) if run_id is not None else DATE
    rollout_prefix = rollout_run_name if run_id is not None else DATE_TIME
    rollout_dir = f"./rollouts/{rollout_run_name}"
    os.makedirs(rollout_dir, exist_ok=True)
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = (
        f"{rollout_dir}/{rollout_prefix}--openvla_oft--episode={idx}"
        f"--success={success}--task={processed_task_description}.mp4"
    )
    video_writer = imageio.get_writer(mp4_path, fps=30)
    for img in rollout_images:
        video_writer.append_data(img)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den
