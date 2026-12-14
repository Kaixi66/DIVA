"""
run_libero_eval.py

Evaluates a trained policy in a LIBERO simulation benchmark task suite.
"""

import json
import logging
import multiprocessing as mp
import os
import sys
import faulthandler
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

import wandb

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    reset_libero_egl_display,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import (
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL.value: 220,  # longest training demo has 193 steps
    TaskSuite.LIBERO_OBJECT.value: 280,  # longest training demo has 254 steps
    TaskSuite.LIBERO_GOAL.value: 300,  # longest training demo has 270 steps
    TaskSuite.LIBERO_10.value: 520,  # longest training demo has 505 steps
    TaskSuite.LIBERO_90.value: 400,  # longest training demo has 373 steps
}
DEFAULT_TASK_MAX_STEPS = 520


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)
faulthandler.enable()


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 2                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = True                         # Whether to include proprio state in input

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    num_open_loop_steps: int = 8                     # Number of actions to execute open-loop before requerying policy

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL  # Task suite
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    initial_states_path: str = "DEFAULT"             # "DEFAULT", or path to initial states JSON file
    env_img_res: int = 256                           # Resolution for environment images (not policy input resolution)

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs
    save_gate_activation_maps: bool = False          # Whether to save text-token-gate heatmaps during eval
    gate_activation_map_dir: str = "outputs/diva_maps"  # Output dir

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project

    seed: int = 7                                    # Random Seed (for reproducibility)

    # fmt: on


def validate_config(cfg: GenerateConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"
    assert str(cfg.pretrained_checkpoint).strip(), "pretrained_checkpoint must not be empty!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    benchmark_dict = benchmark.get_benchmark_dict()
    assert cfg.task_suite_name in benchmark_dict, (
        f"Invalid task suite: {cfg.task_suite_name}. Available suites: {sorted(benchmark_dict.keys())}"
    )


def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    # Load model
    model = get_model(cfg)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    base_model._configure_text_token_gate_from_config()

    # Load proprio projector if needed
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            model.llm_dim,
            proprio_dim=8,  # 8-dimensional proprio for LIBERO
        )

    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    # Get OpenVLA processor if needed
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)
        check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, noisy_action_projector, processor


def check_unnorm_key(cfg: GenerateConfig, model) -> None:
    """Check that the model contains the action un-normalization key."""
    # Initialize unnorm_key
    unnorm_key = cfg.task_suite_name

    # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
    # with the suffix "_no_noops" in the dataset name)
    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"

    assert unnorm_key in model.norm_stats, f"Action un-norm key {unnorm_key} not found in VLA `norm_stats`!"

    # Set the unnorm_key in cfg
    cfg.unnorm_key = unnorm_key


def _slugify_for_path(text: str, max_len: int = 180) -> str:
    """Convert arbitrary text into a filesystem-friendly slug."""
    sanitized = "".join(ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "eval"
    return sanitized[:max_len] if len(sanitized) > max_len else sanitized


def _checkpoint_name_for_run_id(pretrained_checkpoint: Union[str, Path]) -> str:
    checkpoint_str = str(pretrained_checkpoint).rstrip("/")
    checkpoint_name = Path(checkpoint_str).name if checkpoint_str else "checkpoint"
    if not checkpoint_name:
        checkpoint_name = checkpoint_str.replace("/", "_")
    return _slugify_for_path(checkpoint_name, max_len=140)


def _build_base_run_id(cfg: GenerateConfig) -> str:
    checkpoint_name = _checkpoint_name_for_run_id(cfg.pretrained_checkpoint)
    task_suite_name = _slugify_for_path(cfg.task_suite_name, max_len=80)
    run_id = f"{checkpoint_name}--{task_suite_name}"
    if cfg.run_id_note is not None:
        run_id += f"--{_slugify_for_path(cfg.run_id_note, max_len=60)}"
    return _slugify_for_path(run_id, max_len=240)


def _eval_run_outputs_exist(cfg: GenerateConfig, run_id: str) -> bool:
    candidate_paths = [
        Path(cfg.local_log_dir) / f"{run_id}.txt",
        Path("./rollouts") / run_id,
    ]
    if cfg.save_gate_activation_maps:
        candidate_paths.append(Path(cfg.gate_activation_map_dir) / run_id)
    return any(path.exists() for path in candidate_paths)


def _dedupe_run_id(cfg: GenerateConfig, base_run_id: str) -> str:
    if not _eval_run_outputs_exist(cfg, base_run_id):
        return base_run_id

    suffix_idx = 2
    while True:
        candidate = f"{base_run_id}--r{suffix_idx}"
        if not _eval_run_outputs_exist(cfg, candidate):
            return candidate
        suffix_idx += 1


def setup_logging(cfg: GenerateConfig):
    """Set up logging to file and optionally to wandb."""
    # Create run ID from the checkpoint name so logs/visualizations are grouped
    # by the evaluated checkpoint rather than by wall-clock time.
    run_id = _dedupe_run_id(cfg, _build_base_run_id(cfg))
    cfg.eval_run_id = run_id

    # Set up local logging
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging if enabled
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def load_initial_states(cfg: GenerateConfig, task_suite, task_id: int, log_file=None):
    """Load initial states for the given task."""
    # Get default initial states
    initial_states = task_suite.get_task_init_states(task_id)

    # If using custom initial states, load them from file
    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)
        log_message(f"Using initial states from {cfg.initial_states_path}", log_file)
        return initial_states, all_initial_states
    else:
        log_message("Using default initial states", log_file)
        return initial_states, None


def prepare_observation(obs, resize_size):
    """Prepare observation for policy input."""
    # Get preprocessed images
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Resize images to size expected by model
    img_resized = resize_image_for_policy(img, resize_size)
    wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

    # Prepare observations dict
    observation = {
        "full_image": img_resized,
        "wrist_image": wrist_img_resized,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }

    return observation, img  # Return both processed observation and original image for replay


def _episode_env_worker(
    conn,
    task_suite_name: str,
    task_id: int,
    model_family: str,
    env_img_res: int,
    initial_state,
):
    """Isolated worker that owns a single LIBERO env for one episode."""
    env = None
    try:
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[task_suite_name]()
        task = task_suite.get_task(task_id)
        env, _ = get_libero_env(task, model_family, resolution=env_img_res)

        env.reset()
        if initial_state is not None:
            obs = env.set_init_state(initial_state)
        else:
            obs = env.get_observation()

        conn.send(("ready", obs))

        while True:
            message = conn.recv()
            command = message["command"]

            if command == "step":
                obs, reward, done, info = env.step(message["action"])
                conn.send(("step", obs, reward, done, info))
            elif command == "close":
                conn.send(("closed",))
                break
            else:
                raise ValueError(f"Unknown worker command: {command}")
    except BaseException as exc:
        try:
            conn.send(("error", repr(exc)))
        except Exception:
            pass
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        reset_libero_egl_display()
        try:
            conn.close()
        except Exception:
            pass


def _recv_episode_worker_message(parent_conn, worker_process) -> tuple:
    """Receive a message from the episode worker or raise if it crashed."""
    while True:
        if parent_conn.poll(1.0):
            try:
                return parent_conn.recv()
            except EOFError as exc:
                raise RuntimeError(
                    f"Episode env worker pipe closed unexpectedly (exitcode={worker_process.exitcode})"
                ) from exc

        if not worker_process.is_alive():
            raise RuntimeError(f"Episode env worker exited unexpectedly with code {worker_process.exitcode}")


def _start_episode_env_worker(
    cfg: GenerateConfig,
    task_id: int,
    initial_state,
):
    """Launch an isolated subprocess that owns the LIBERO env for one episode."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker_process = ctx.Process(
        target=_episode_env_worker,
        args=(
            child_conn,
            cfg.task_suite_name,
            task_id,
            cfg.model_family,
            cfg.env_img_res,
            initial_state,
        ),
    )
    worker_process.start()
    child_conn.close()

    message = _recv_episode_worker_message(parent_conn, worker_process)
    if message[0] == "ready":
        return worker_process, parent_conn, message[1]
    if message[0] == "error":
        raise RuntimeError(f"Episode env worker failed during startup: {message[1]}")
    raise RuntimeError(f"Unexpected startup message from episode env worker: {message[0]}")


def _step_episode_env_worker(worker_process, parent_conn, action):
    """Step the isolated episode env and return the resulting transition."""
    try:
        parent_conn.send({"command": "step", "action": action})
    except (BrokenPipeError, EOFError) as exc:
        raise RuntimeError(
            f"Episode env worker failed before step dispatch (exitcode={worker_process.exitcode})"
        ) from exc

    message = _recv_episode_worker_message(parent_conn, worker_process)
    if message[0] == "step":
        _, obs, reward, done, info = message
        return obs, reward, done, info
    if message[0] == "error":
        raise RuntimeError(f"Episode env worker reported error: {message[1]}")
    raise RuntimeError(f"Unexpected step message from episode env worker: {message[0]}")


def _close_episode_env_worker(worker_process, parent_conn) -> None:
    """Tear down the isolated episode env worker."""
    try:
        if worker_process.is_alive():
            try:
                parent_conn.send({"command": "close"})
                if parent_conn.poll(2.0):
                    parent_conn.recv()
            except Exception:
                pass
    finally:
        try:
            parent_conn.close()
        except Exception:
            pass

        worker_process.join(timeout=5.0)
        if worker_process.is_alive():
            worker_process.terminate()
            worker_process.join(timeout=5.0)


def process_action(action, model_family):
    """Process action before sending to environment."""
    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
    action = normalize_gripper_action(action, binarize=True)

    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    if model_family == "openvla":
        action = invert_gripper_action(action)

    return action


def run_episode(
    cfg: GenerateConfig,
    task_id: int,
    task_description: str,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    initial_state=None,
    log_file=None,
    episode_idx: int = 1,
):
    """Run a single episode in the environment."""
    worker_process, parent_conn = None, None
    obs = None

    # Initialize action queue
    if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
        print(f"WARNING: cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match the NUM_ACTIONS_CHUNK "
              f"({NUM_ACTIONS_CHUNK}) constant defined in prismatic.vla.constants! For best performance (in terms of "
               "both speed and success rate), we recommend executing the full action chunk.")
    action_queue = deque(maxlen=cfg.num_open_loop_steps)

    # Setup
    t = 0
    policy_query_idx = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS.get(cfg.task_suite_name, DEFAULT_TASK_MAX_STEPS)

    # Run episode
    success = False
    try:
        worker_process, parent_conn, obs = _start_episode_env_worker(cfg, task_id, initial_state)

        while t < max_steps + cfg.num_steps_wait:
            # Do nothing for the first few timesteps to let objects stabilize
            if t < cfg.num_steps_wait:
                obs, reward, done, info = _step_episode_env_worker(
                    worker_process, parent_conn, get_libero_dummy_action(cfg.model_family)
                )
                t += 1
                continue

            # Prepare observation
            observation, img = prepare_observation(obs, resize_size)
            replay_images.append(img)

            # If action queue is empty, requery model
            if len(action_queue) == 0:
                # Query model to get action
                actions = get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                    episode_idx=episode_idx,
                    policy_query_idx=policy_query_idx,
                )
                action_queue.extend(actions)
                policy_query_idx += 1

            # Get action from queue
            action = action_queue.popleft()

            # Process action
            action = process_action(action, cfg.model_family)

            # Execute action in environment
            obs, reward, done, info = _step_episode_env_worker(worker_process, parent_conn, action.tolist())
            if done:
                success = True
                break
            t += 1

    except Exception as e:
        log_message(f"Episode error: {e}", log_file)
    finally:
        if worker_process is not None and parent_conn is not None:
            _close_episode_env_worker(worker_process, parent_conn)

    return success, replay_images


def run_task(
    cfg: GenerateConfig,
    task_suite,
    task_id: int,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    total_episodes=0,
    total_successes=0,
    log_file=None,
):
    """Run evaluation for a single task."""
    # Get task
    task = task_suite.get_task(task_id)

    # Get initial states
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file)

    # Start episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        task_description = task.language
        log_message(f"\nTask: {task_description}", log_file)

        # Handle initial state
        if cfg.initial_states_path == "DEFAULT":
            # Use default initial state
            initial_state = initial_states[episode_idx]
        else:
            # Get keys for fetching initial episode state from JSON
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            # Skip episode if expert demonstration failed to complete the task
            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue

            # Get initial state
            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {task_episodes + 1}...", log_file)

        # Run episode
        success, replay_images = run_episode(
            cfg,
            task_id,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            initial_state,
            log_file,
            task_episodes + 1,
        )

        # Update counters
        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1

        # Save replay video
        if replay_images:
            save_rollout_video(
                replay_images,
                total_episodes,
                success=success,
                task_description=task_description,
                log_file=log_file,
                run_id=getattr(cfg, "eval_run_id", None),
            )
        else:
            log_message("No replay frames collected for this episode; skipping rollout video save.", log_file)

        # Log results
        log_message(f"Success: {success}", log_file)
        log_message(f"# episodes completed so far: {total_episodes}", log_file)
        log_message(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)", log_file)

    # Log task results
    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    total_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"Current task success rate: {task_success_rate}", log_file)
    log_message(f"Current total success rate: {total_success_rate}", log_file)

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                f"success_rate/{task_description}": task_success_rate,
                f"num_episodes/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    """Main function to evaluate a trained policy on LIBERO benchmark tasks."""
    # Validate configuration
    validate_config(cfg)

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Initialize model and components
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Setup logging
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    log_message(f"Task suite: {cfg.task_suite_name}", log_file)

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks)):
        total_episodes, total_successes = run_task(
            cfg,
            task_suite,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            total_episodes,
            total_successes,
            log_file,
        )

    # Calculate final success rate
    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    # Log final results
    log_message("Final results:", log_file)
    log_message(f"Total episodes: {total_episodes}", log_file)
    log_message(f"Total successes: {total_successes}", log_file)
    log_message(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": final_success_rate,
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    # Close log file
    if log_file:
        log_file.close()

    return final_success_rate


if __name__ == "__main__":
    eval_libero()
