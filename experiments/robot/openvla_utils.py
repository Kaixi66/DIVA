"""Utils for evaluating OpenVLA or fine-tuned OpenVLA policies."""

import filecmp
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import json_numpy
import numpy as np
import requests
import tensorflow as tf
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

# Apply JSON numpy patch for serialization
json_numpy.patch()

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import DiffusionActionHead, L1RegressionActionHead
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
from prismatic.models.projectors import NoisyActionProjector, ProprioProjector
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    STOP_INDEX,
)
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

# Match the training pipeline and keep TensorFlow off the GPU so it does not
# contend with PyTorch / MuJoCo during eval preprocessing.
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

# Initialize important constants
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
OPENVLA_IMAGE_SIZE = 224  # Standard image size expected by OpenVLA

# Configure NumPy print settings
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "qkv",
    "proj",
    "fc1",
    "fc2",
    "fc3",
]


def model_is_on_hf_hub(model_path: str) -> bool:
    """Checks whether a model path points to a model on Hugging Face Hub."""
    # If the API call below runs without error, the model is on the hub
    try:
        HfApi().model_info(model_path)
        return True
    except Exception:
        return False


def update_auto_map(pretrained_checkpoint: str) -> None:
    """
    Update the AutoMap configuration in the checkpoint config.json file.

    This loads the config.json file inside the checkpoint directory and overwrites
    the AutoConfig and AutoModelForVision2Seq fields to use OpenVLA-specific classes.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    config_path = os.path.join(pretrained_checkpoint, "config.json")
    if not os.path.exists(config_path):
        print(f"Warning: No config.json found at {config_path}")
        return

    # Create timestamped backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(pretrained_checkpoint, f"config.json.back.{timestamp}")
    shutil.copy2(config_path, backup_path)
    print(f"Created backup of original config at: {os.path.abspath(backup_path)}")

    # Read and update the config
    with open(config_path, "r") as f:
        config = json.load(f)

    config["auto_map"] = {
        "AutoConfig": "configuration_prismatic.OpenVLAConfig",
        "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
    }

    # Write back the updated config
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Updated config.json at: {os.path.abspath(config_path)}")
    print("Changes made:")
    print('  - Set AutoConfig to "configuration_prismatic.OpenVLAConfig"')
    print('  - Set AutoModelForVision2Seq to "modeling_prismatic.OpenVLAForActionPrediction"')


def check_identical_files(path1: Union[str, Path], path2: Union[str, Path]) -> bool:
    """
    Check if two files are identical in content.

    Args:
        path1: Path to the first file
        path2: Path to the second file

    Returns:
        bool: True if files are identical, False otherwise
    """
    path1, path2 = Path(path1), Path(path2)

    # First check if file sizes match
    if path1.stat().st_size != path2.stat().st_size:
        return False

    # Check if contents match
    return filecmp.cmp(path1, path2, shallow=False)


def _handle_file_sync(curr_filepath: str, checkpoint_filepath: str, file_type: str) -> None:
    """
    Handle syncing of files between current directory and checkpoint.

    Creates backups if files exist but differ, and copies current versions to checkpoint.

    Args:
        curr_filepath: Path to the current file version
        checkpoint_filepath: Path where the file should be in the checkpoint
        file_type: Description of the file type for logging
    """
    if os.path.exists(checkpoint_filepath):
        # Check if existing files are identical
        match = check_identical_files(curr_filepath, checkpoint_filepath)

        if not match:
            print(
                "\n------------------------------------------------------------------------------------------------\n"
                f"Found mismatch between:\n"
                f"Current:   {curr_filepath}\n"
                f"Checkpoint: {checkpoint_filepath}\n"
            )

            # Create timestamped backup
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"{checkpoint_filepath}.back.{timestamp}"
            shutil.copy2(checkpoint_filepath, backup_path)
            print(f"Created backup of original checkpoint file at: {os.path.abspath(backup_path)}")

            # Copy current version to checkpoint directory
            shutil.copy2(curr_filepath, checkpoint_filepath)
            print(f"Copied current version to checkpoint at: {os.path.abspath(checkpoint_filepath)}")
            print(
                f"Changes complete. The checkpoint will now use the current version of {file_type}"
                "\n------------------------------------------------------------------------------------------------\n"
            )
    else:
        # If file doesn't exist in checkpoint directory, copy it
        shutil.copy2(curr_filepath, checkpoint_filepath)
        print(
            "\n------------------------------------------------------------------------------------------------\n"
            f"No {file_type} found in checkpoint directory.\n"
            f"Copied current version from: {curr_filepath}\n"
            f"To checkpoint location: {os.path.abspath(checkpoint_filepath)}"
            "\n------------------------------------------------------------------------------------------------\n"
        )


def check_model_logic_mismatch(pretrained_checkpoint: str) -> None:
    """
    Check and sync model logic files between current code and checkpoint.

    Handles the relationship between current and checkpoint versions of both
    modeling_prismatic.py and configuration_prismatic.py:
    - If checkpoint file exists and differs: creates backup and copies current version
    - If checkpoint file doesn't exist: copies current version

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    # Find current files
    curr_files = {"modeling_prismatic.py": None, "configuration_prismatic.py": None}

    for root, _, files in os.walk("./prismatic/"):
        for filename in curr_files.keys():
            if filename in files and curr_files[filename] is None:
                curr_files[filename] = os.path.join(root, filename)

    # Check and handle each file
    for filename, curr_filepath in curr_files.items():
        if curr_filepath is None:
            print(f"WARNING: `{filename}` is not found anywhere in the current directory.")
            continue

        checkpoint_filepath = os.path.join(pretrained_checkpoint, filename)
        _handle_file_sync(curr_filepath, checkpoint_filepath, filename)


def find_checkpoint_file(pretrained_checkpoint: str, file_pattern: str) -> str:
    """
    Find a specific checkpoint file matching a pattern.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
        file_pattern: String pattern to match in filenames

    Returns:
        str: Path to the matching checkpoint file

    Raises:
        AssertionError: If no files or multiple files match the pattern
    """
    assert os.path.isdir(pretrained_checkpoint), f"Checkpoint path must be a directory: {pretrained_checkpoint}"

    checkpoint_files = []
    for filename in os.listdir(pretrained_checkpoint):
        if file_pattern in filename and "checkpoint" in filename:
            full_path = os.path.join(pretrained_checkpoint, filename)
            checkpoint_files.append(full_path)

    assert len(checkpoint_files) == 1, (
        f"Expected exactly 1 {file_pattern} checkpoint but found {len(checkpoint_files)} in directory: {pretrained_checkpoint}"
    )

    return checkpoint_files[0]


def load_component_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    Load a component's state dict from checkpoint and handle DDP prefix if present.

    Args:
        checkpoint_path: Path to the checkpoint file

    Returns:
        Dict: The processed state dictionary for loading
    """
    state_dict = torch.load(checkpoint_path, weights_only=True)

    # If the component was trained with DDP, elements in the state dict have prefix "module." which we must remove
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    return new_state_dict


def _sync_local_model_files(model_path: str) -> None:
    """Apply config/model file sync for a local model directory."""
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    update_auto_map(model_path)
    check_model_logic_mismatch(model_path)


def get_vla(cfg: Any) -> torch.nn.Module:
    """
    Load and initialize the VLA model from checkpoint.

    Args:
        cfg: Configuration object

    Returns:
        torch.nn.Module: The initialized VLA model
    """
    print("Instantiating pretrained VLA policy...")

    # If loading a locally stored pretrained checkpoint, check whether config or model files
    # need to be synced so that any changes the user makes to the VLA modeling code will
    # actually go into effect
    # If loading a pretrained checkpoint from Hugging Face Hub, we just assume that the policy
    # will be used as is, with its original modeling logic
    if not model_is_on_hf_hub(cfg.pretrained_checkpoint):
        _sync_local_model_files(cfg.pretrained_checkpoint)

    # Load the local merged model (or a direct HF checkpoint).
    # We no longer keep the fallback path that reconstructs a model from
    # base model + LoRA adapter just to recover old checkpoints with a missing
    # merged text token gate.
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        # attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # If using FiLM, wrap the vision backbone to allow for infusion of language inputs
    if cfg.use_film:
        vla = _apply_film_to_vla(vla, cfg)

    # Set number of images in model input
    base_vla = vla.get_base_model() if hasattr(vla, "get_base_model") else vla
    base_vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

    vla.eval()

    # Move model to device if not using quantization
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        vla = vla.to(DEVICE)

    # Load dataset stats for action normalization
    _load_dataset_stats(vla, cfg.pretrained_checkpoint)

    return vla


def _apply_film_to_vla(vla: torch.nn.Module, cfg: Any) -> torch.nn.Module:
    """
    Apply FiLM (Feature-wise Linear Modulation) to the VLA vision backbone.

    Args:
        vla: The VLA model
        cfg: Configuration object with model parameters

    Returns:
        torch.nn.Module: VLA model with FiLM applied
    """
    from peft import LoraConfig, get_peft_model

    # Apply LoRA configuration
    lora_config = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=min(cfg.lora_rank, 16),
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        init_lora_weights="gaussian",
    )
    vla = get_peft_model(vla, lora_config)

    # Create and apply FiLMed vision backbone
    new_vision_backbone = FiLMedPrismaticVisionBackbone(
        vision_backbone=vla.vision_backbone, llm_dim=vla.llm_dim,
    )
    vla.model.vision_backbone = new_vision_backbone

    # Load vision backbone checkpoint
    checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "vision_backbone")
    state_dict = torch.load(checkpoint_path, weights_only=True)
    vla.model.vision_backbone.load_state_dict(state_dict)

    # Use the model component instead of wrapper and convert to bfloat16
    vla = vla.model
    vla.vision_backbone = vla.vision_backbone.to(torch.bfloat16)

    return vla


def _load_dataset_stats(vla: torch.nn.Module, checkpoint_path: str) -> None:
    """
    Load dataset statistics used during training for action normalization.

    Args:
        vla: The VLA model
        checkpoint_path: Path to the checkpoint directory
    """
    if model_is_on_hf_hub(checkpoint_path):
        # Download dataset stats directly from HF Hub
        dataset_statistics_path = hf_hub_download(
            repo_id=checkpoint_path,
            filename="dataset_statistics.json",
        )
    else:
        dataset_statistics_path = os.path.join(checkpoint_path, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            norm_stats = json.load(f)
        vla.norm_stats = norm_stats
        base_vla = vla.get_base_model() if hasattr(vla, "get_base_model") else vla
        base_vla.norm_stats = norm_stats
    else:
        print(
            "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
            "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
            "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
        )


def get_processor(cfg: Any) -> AutoProcessor:
    """
    Get the VLA model's Hugging Face processor.

    Args:
        cfg: Configuration object with model parameters

    Returns:
        AutoProcessor: The model's processor
    """
    return AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)


def get_proprio_projector(cfg: Any, llm_dim: int, proprio_dim: int) -> ProprioProjector:
    """
    Get proprioception projector for the VLA model.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model
        proprio_dim: Dimension of proprioception data

    Returns:
        ProprioProjector: The initialized proprio projector
    """
    # Initialize projector and move to device
    proprio_projector = ProprioProjector(
        llm_dim=llm_dim,
        proprio_dim=proprio_dim,
    ).to(DEVICE)
    proprio_projector = proprio_projector.to(torch.bfloat16).to(DEVICE)
    proprio_projector.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_proprio_projector_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "proprio_projector--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "proprio_projector--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_proprio_projector_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        proprio_projector_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_proprio_projector_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(proprio_projector_path)
        proprio_projector.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "proprio_projector")
        state_dict = load_component_state_dict(checkpoint_path)
        proprio_projector.load_state_dict(state_dict)

    return proprio_projector


def get_noisy_action_projector(cfg: Any, llm_dim: int) -> NoisyActionProjector:
    """
    Get noisy action projector for diffusion-based action prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        NoisyActionProjector: The initialized noisy action projector
    """
    # Initialize projector and move to device
    noisy_action_projector = NoisyActionProjector(
        llm_dim=llm_dim,
    ).to(DEVICE)
    noisy_action_projector = noisy_action_projector.to(torch.bfloat16).to(DEVICE)
    noisy_action_projector.eval()

    # Find and load checkpoint
    checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "noisy_action_projector")
    state_dict = load_component_state_dict(checkpoint_path)
    noisy_action_projector.load_state_dict(state_dict)

    return noisy_action_projector


def get_action_head(cfg: Any, llm_dim: int) -> Union[L1RegressionActionHead, DiffusionActionHead]:
    """
    Get action head for continuous value prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        Union[L1RegressionActionHead, DiffusionActionHead]: The initialized action head

    Raises:
        AssertionError: If both L1 regression and diffusion are specified
    """
    assert not (cfg.use_l1_regression and cfg.use_diffusion), "Cannot use both L1 regression and diffusion action head!"

    # Initialize appropriate action head based on configuration
    if cfg.use_l1_regression:
        action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM)
    elif cfg.use_diffusion:
        action_head = DiffusionActionHead(
            input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM, num_diffusion_steps_train=cfg.num_diffusion_steps_train
        )
        # Set number of diffusion steps for inference
        action_head.noise_scheduler.set_timesteps(cfg.num_diffusion_steps_inference)
    else:
        raise ValueError("Either use_l1_regression or use_diffusion must be True")

    action_head = action_head.to(torch.bfloat16).to(DEVICE)
    action_head.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_action_head_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "action_head--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "action_head--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_action_head_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        action_head_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_action_head_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(action_head_path)
        action_head.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "action_head")
        state_dict = load_component_state_dict(checkpoint_path)
        action_head.load_state_dict(state_dict)

    return action_head


def resize_image_for_policy(img: np.ndarray, resize_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    """
    Resize an image to match the policy's expected input size.

    Uses the same resizing scheme as in the training data pipeline for distribution matching.

    Args:
        img: Numpy array containing the image
        resize_size: Target size as int (square) or (height, width) tuple

    Returns:
        np.ndarray: The resized image
    """
    assert isinstance(resize_size, int) or isinstance(resize_size, tuple)
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)

    # Resize using the same pipeline as in RLDS dataset builder
    img = tf.image.encode_jpeg(img)  # Encode as JPEG
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)  # Decode back
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)

    return img.numpy()


def crop_and_resize(image: tf.Tensor, crop_scale: float, batch_size: int) -> tf.Tensor:
    """
    Center-crop an image and resize it back to original dimensions.

    Uses the same logic as in the training data pipeline for distribution matching.

    Args:
        image: TF Tensor of shape (batch_size, H, W, C) or (H, W, C) with values in [0,1]
        crop_scale: Area of center crop relative to original image
        batch_size: Batch size

    Returns:
        tf.Tensor: The cropped and resized image
    """
    # Handle 3D inputs by adding batch dimension if needed
    assert image.shape.ndims in (3, 4), "Image must be 3D or 4D tensor"
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    # Calculate crop dimensions (note: we use sqrt(crop_scale) for h/w)
    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))

    # Create bounding box for the crop
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )

    # Apply crop and resize
    image = tf.image.crop_and_resize(
        image, bounding_boxes, tf.range(batch_size), (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE)
    )

    # Remove batch dimension if it was added
    if expanded_dims:
        image = image[0]

    return image


def center_crop_image(image: Union[np.ndarray, Image.Image]) -> Image.Image:
    """
    Center crop an image to match training data distribution.

    Args:
        image: Input image (PIL or numpy array)

    Returns:
        Image.Image: Cropped PIL Image
    """
    batch_size = 1
    crop_scale = 0.9

    # Convert to TF Tensor if needed
    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(np.array(image))

    orig_dtype = image.dtype

    # Convert to float32 in range [0,1]
    image = tf.image.convert_image_dtype(image, tf.float32)

    # Apply center crop and resize
    image = crop_and_resize(image, crop_scale, batch_size)

    # Convert back to original data type
    image = tf.clip_by_value(image, 0, 1)
    image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)

    # Convert to PIL Image
    return Image.fromarray(image.numpy()).convert("RGB")


def check_image_format(image: Any) -> None:
    """
    Validate input image format.

    Args:
        image: Image to check

    Raises:
        AssertionError: If image format is invalid
    """
    is_numpy_array = isinstance(image, np.ndarray)
    has_correct_shape = len(image.shape) == 3 and image.shape[-1] == 3
    has_correct_dtype = image.dtype == np.uint8

    assert is_numpy_array and has_correct_shape and has_correct_dtype, (
        "Incorrect image format detected! Make sure that the input image is a "
        "numpy array with shape (H, W, 3) and dtype np.uint8!"
    )


def normalize_proprio(proprio: np.ndarray, norm_stats: Dict[str, Any]) -> np.ndarray:
    """
    Normalize proprioception data to match training distribution.

    Args:
        proprio: Raw proprioception data
        norm_stats: Normalization statistics

    Returns:
        np.ndarray: Normalized proprioception data
    """
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["min"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["max"]), np.array(norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["q99"]), np.array(norm_stats["q01"])
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    normalized_proprio = np.clip(
        np.where(
            mask,
            2 * (proprio - proprio_low) / (proprio_high - proprio_low + 1e-8) - 1,
            proprio,
        ),
        a_min=-1.0,
        a_max=1.0,
    )

    return normalized_proprio


def prepare_images_for_vla(images: List[np.ndarray], cfg: Any) -> List[Image.Image]:
    """
    Prepare images for VLA input by resizing and cropping as needed.

    Args:
        images: List of input images as numpy arrays
        cfg: Configuration object with parameters

    Returns:
        List[Image.Image]: Processed images ready for the model
    """
    processed_images = []

    for image in images:
        # Validate format
        check_image_format(image)

        # Resize if needed
        if image.shape != (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE, 3):
            image = resize_image_for_policy(image, OPENVLA_IMAGE_SIZE)

        # Convert to PIL image
        pil_image = Image.fromarray(image).convert("RGB")

        # Apply center crop if configured
        if cfg.center_crop:
            pil_image = center_crop_image(pil_image)

        processed_images.append(pil_image)

    return processed_images


def _slugify_for_path(text: str, max_len: int = 80) -> str:
    """Convert arbitrary text into a filesystem-friendly slug."""
    sanitized = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "eval"
    return sanitized[:max_len] if len(sanitized) > max_len else sanitized


def _slugify_run_name_for_path(text: str, max_len: int = 180) -> str:
    """Filesystem-friendly slug for run names, preserving checkpoint-name case."""
    sanitized = "".join(ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "eval"
    return sanitized[:max_len] if len(sanitized) > max_len else sanitized


def _get_eval_output_run_name(cfg: Any) -> str:
    run_id = getattr(cfg, "eval_run_id", None)
    if run_id is not None:
        return _slugify_run_name_for_path(run_id, max_len=180)

    checkpoint_name = Path(str(getattr(cfg, "pretrained_checkpoint", "checkpoint")).rstrip("/")).name
    checkpoint_name = _slugify_run_name_for_path(checkpoint_name or "checkpoint", max_len=120)
    task_suite_name = _slugify_run_name_for_path(getattr(cfg, "task_suite_name", "eval"), max_len=60)
    return _slugify_run_name_for_path(f"{checkpoint_name}--{task_suite_name}", max_len=180)


def _get_base_vla_model(vla: torch.nn.Module) -> torch.nn.Module:
    """Unwrap helper for eval-time debug access."""
    return vla.get_base_model() if hasattr(vla, "get_base_model") else vla


TEXT_TOKEN_GATE_STOPWORDS = frozenset({"the", "a", "an", "of", "and", "to", "it"})


def _get_stopword_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans for stopwords in a task instruction."""
    stopword_pattern = "|".join(re.escape(word) for word in sorted(TEXT_TOKEN_GATE_STOPWORDS, key=len, reverse=True))
    return [match.span() for match in re.finditer(rf"\b(?:{stopword_pattern})\b", text.lower())]


def _normalize_token_for_stopword_check(token: str) -> str:
    return token.strip().lower().lstrip("▁Ġ").strip(".,!?;:()[]{}\"'")


def _filter_stopword_tokens(
    tokenizer: Any,
    prompt: str,
    instruction: str,
    input_ids: list[int],
    mask: torch.Tensor,
    instruction_start: int,
) -> torch.Tensor:
    """Remove stopword tokens from an instruction-only text pooling mask."""
    stopword_spans = [
        (instruction_start + start, instruction_start + end)
        for start, end in _get_stopword_spans(instruction)
    ]
    if not stopword_spans:
        return mask

    filtered_mask = mask.clone()
    try:
        tokenized_with_offsets = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
        offsets = tokenized_with_offsets.offset_mapping
        if len(offsets) == len(input_ids):
            for idx, (start, end) in enumerate(offsets):
                if not filtered_mask[idx]:
                    continue
                if any(end > span_start and start < span_end for span_start, span_end in stopword_spans):
                    filtered_mask[idx] = False
            return filtered_mask
    except (NotImplementedError, TypeError, ValueError):
        pass

    if hasattr(tokenizer, "convert_ids_to_tokens"):
        for idx, token in enumerate(tokenizer.convert_ids_to_tokens(input_ids)):
            if filtered_mask[idx] and _normalize_token_for_stopword_check(token) in TEXT_TOKEN_GATE_STOPWORDS:
                filtered_mask[idx] = False
    return filtered_mask


def build_instruction_token_mask(
    tokenizer: Any,
    prompt: str,
    instruction: str,
    filter_stopwords: bool = False,
) -> torch.Tensor:
    """Return a bool mask that marks only the instruction span in a tokenized eval prompt."""
    tokenized = tokenizer(prompt, add_special_tokens=True)
    input_ids = tokenized.input_ids
    mask = torch.zeros(len(input_ids), dtype=torch.bool)

    instruction_start = prompt.lower().find(instruction.lower())
    if instruction_start < 0:
        return mask

    instruction_end = instruction_start + len(instruction)

    try:
        tokenized_with_offsets = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
        offsets = tokenized_with_offsets.offset_mapping
        if len(offsets) == len(input_ids):
            for idx, (start, end) in enumerate(offsets):
                if end > instruction_start and start < instruction_end:
                    mask[idx] = True
            if mask.any():
                if filter_stopwords:
                    mask = _filter_stopword_tokens(
                        tokenizer,
                        prompt,
                        instruction,
                        input_ids,
                        mask,
                        instruction_start,
                    )
                return mask
    except (NotImplementedError, TypeError, ValueError):
        pass

    instruction_ids = tokenizer(instruction, add_special_tokens=False).input_ids
    if instruction_ids:
        for start_idx in range(0, len(input_ids) - len(instruction_ids) + 1):
            if input_ids[start_idx : start_idx + len(instruction_ids)] == instruction_ids:
                mask[start_idx : start_idx + len(instruction_ids)] = True
                if filter_stopwords:
                    mask = _filter_stopword_tokens(
                        tokenizer,
                        prompt,
                        instruction,
                        input_ids,
                        mask,
                        instruction_start,
                    )
                return mask

    prefix_ids = tokenizer(prompt[:instruction_start], add_special_tokens=True).input_ids
    start_idx = len(prefix_ids)
    end_idx = min(start_idx + len(instruction_ids), len(input_ids))
    if start_idx < end_idx:
        mask[start_idx:end_idx] = True

    if filter_stopwords:
        mask = _filter_stopword_tokens(
            tokenizer,
            prompt,
            instruction,
            input_ids,
            mask,
            instruction_start,
        )

    return mask


def _tensor_vector_or_none(tensor: Optional[torch.Tensor], target_len: int) -> Optional[list[Optional[float]]]:
    if tensor is None:
        return None

    values = tensor.detach().float().cpu()
    if values.ndim == 3:
        values = values[0].mean(dim=0)
    elif values.ndim == 2:
        values = values[0]
    elif values.ndim == 1:
        pass
    else:
        return None

    vector = values.tolist()
    if len(vector) < target_len:
        vector.extend([None] * (target_len - len(vector)))
    return vector[:target_len]


def _eval_language_token_ids_for_export(model_inputs: Dict[str, Any], target_len: int) -> list[Optional[int]]:
    input_ids = model_inputs.get("input_ids")
    if input_ids is None:
        return [None] * target_len

    token_ids = input_ids[0].detach().cpu().tolist()
    if token_ids and token_ids[-1] != 29871:
        token_ids.append(29871)
    while len(token_ids) < target_len:
        token_ids.append(STOP_INDEX)
    return token_ids[:target_len]


def _save_text_pooling_weights(
    query_dir: Path,
    base_vla: torch.nn.Module,
    processor: Any,
    model_inputs: Dict[str, Any],
) -> None:
    text_pool_weights = getattr(base_vla, "_debug_last_text_pool_weights", None)
    text_pool_mask = getattr(base_vla, "_debug_last_text_pool_mask", None)
    contrastive_scores = getattr(base_vla, "_debug_last_contrastive_scores", None)

    candidate_lengths = []
    for tensor in (text_pool_weights, text_pool_mask, contrastive_scores):
        if tensor is not None:
            candidate_lengths.append(int(tensor.shape[-1]))
    if not candidate_lengths:
        return

    target_len = max(candidate_lengths)
    token_ids = _eval_language_token_ids_for_export(model_inputs, target_len)
    weight_values = _tensor_vector_or_none(text_pool_weights, target_len)
    pool_mask_values = _tensor_vector_or_none(text_pool_mask, target_len)
    contrastive_values = _tensor_vector_or_none(contrastive_scores, target_len)

    if hasattr(processor.tokenizer, "convert_ids_to_tokens"):
        token_strings = [
            processor.tokenizer.convert_ids_to_tokens(token_id) if token_id is not None else None
            for token_id in token_ids
        ]
    else:
        token_strings = [str(token_id) if token_id is not None else None for token_id in token_ids]

    entries = []
    for idx, token_id in enumerate(token_ids):
        token_string = token_strings[idx]
        normalized_token = _normalize_token_for_stopword_check(token_string or "")
        entry = {
            "index": idx,
            "token_id": token_id,
            "token": token_string,
            "weight": weight_values[idx] if weight_values is not None else None,
            "is_pool_token": bool(pool_mask_values[idx]) if pool_mask_values is not None else False,
            "is_stopword": normalized_token in TEXT_TOKEN_GATE_STOPWORDS,
        }
        if getattr(base_vla.config, "text_token_gate_text_pooling_mode", None) == "contrastive_alignment_score":
            entry["contrastive_score"] = (
                contrastive_values[idx] if contrastive_values is not None else None
            )
        entries.append(entry)

    payload = {
        "text_pooling_mode": getattr(base_vla.config, "text_token_gate_text_pooling_mode", None),
        "tokens": entries,
    }
    with open(query_dir / "text_token_weights.json", "w") as f:
        json.dump(payload, f, indent=2)


def _patch_gate_stats(patch_gate: torch.Tensor, threshold: Optional[float], top_k: int = 10) -> Dict[str, Any]:
    patch_values = patch_gate.detach().float().cpu().numpy()
    flat_values = patch_values.reshape(-1)
    top_count = min(top_k, flat_values.size)
    top_indices = np.argsort(-flat_values)[:top_count]
    grid_size = patch_values.shape[0]

    stats = {
        "mean": float(flat_values.mean()),
        "max": float(flat_values.max()),
        "min": float(flat_values.min()),
        "std": float(flat_values.std()),
        "below_threshold_fraction": None,
        "top_k": [
            {
                "rank": rank + 1,
                "patch_index": int(index),
                "patch_row": int(index // grid_size),
                "patch_col": int(index % grid_size),
                "value": float(flat_values[index]),
            }
            for rank, index in enumerate(top_indices)
        ],
    }
    if threshold is not None:
        stats["below_threshold_fraction"] = float((flat_values < threshold).mean())
    return stats


def save_gate_activation_maps(
    cfg: Any,
    vla: torch.nn.Module,
    processed_images: List[Image.Image],
    processor: Any,
    prompt: str,
    model_inputs: Dict[str, Any],
    task_label: str,
    episode_idx: int,
    policy_query_idx: int,
) -> None:
    """Save token-gate heatmaps for the images used in the current VLA query."""
    if not getattr(cfg, "save_gate_activation_maps", False):
        return

    base_vla = _get_base_vla_model(vla)
    token_gate = getattr(base_vla, "_debug_last_token_gate", None)
    if token_gate is None:
        return

    token_gate = token_gate.detach().float().cpu()
    if token_gate.ndim != 3 or token_gate.shape[0] != 1 or token_gate.shape[2] != 1:
        return

    num_images = len(processed_images)
    num_patches_per_image = base_vla.vision_backbone.get_num_patches()
    expected_num_tokens = num_images * num_patches_per_image
    if token_gate.shape[1] != expected_num_tokens:
        print(
            f"Warning: expected {expected_num_tokens} gated visual tokens but found {token_gate.shape[1]}; "
            "skipping gate activation map save."
        )
        return

    patch_grid_size = int(np.sqrt(num_patches_per_image))
    if patch_grid_size * patch_grid_size != num_patches_per_image:
        print(
            f"Warning: num_patches_per_image={num_patches_per_image} is not a square number; "
            "skipping gate activation map save."
        )
        return

    from matplotlib import cm
    import torch.nn.functional as F

    task_slug = _slugify_for_path(task_label)
    eval_run_name = _get_eval_output_run_name(cfg)
    query_dir = (
        Path(cfg.gate_activation_map_dir)
        / eval_run_name
        / task_slug
        / f"episode_{episode_idx:04d}"
        / f"query_{policy_query_idx:04d}"
    )
    query_dir.mkdir(parents=True, exist_ok=True)

    token_gate = token_gate[0, :, 0]
    layer_gate_mode = getattr(base_vla.config, "layer_gate_mode", "none")
    layer_gate_threshold = getattr(base_vla.config, "layer_gate_threshold", 0.15)
    layer_gate_strength = getattr(base_vla.config, "layer_gate_strength", 0.5)
    suppression_threshold = layer_gate_threshold if layer_gate_mode == "threshold" else None
    gate_stats = {
        "task_label": task_label,
        "episode_idx": episode_idx,
        "policy_query_idx": policy_query_idx,
        "num_images": num_images,
        "num_patches_per_image": num_patches_per_image,
        "patch_grid_size": patch_grid_size,
        "layer_gate": {
            "mode": layer_gate_mode,
            "threshold": layer_gate_threshold,
            "strength": layer_gate_strength,
        },
        "cameras": {},
    }
    for image_idx, processed_image in enumerate(processed_images):
        camera_name = "primary" if image_idx == 0 else f"wrist_{image_idx}"
        gate_start = image_idx * num_patches_per_image
        gate_end = gate_start + num_patches_per_image
        patch_gate = token_gate[gate_start:gate_end].reshape(patch_grid_size, patch_grid_size)
        gate_stats["cameras"][camera_name] = _patch_gate_stats(patch_gate, suppression_threshold)

        image_np = np.array(processed_image.convert("RGB"), dtype=np.uint8)
        image_height, image_width = image_np.shape[:2]

        upsampled_gate = F.interpolate(
            patch_gate.unsqueeze(0).unsqueeze(0),
            size=(image_height, image_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        gate_min, gate_max = float(upsampled_gate.min()), float(upsampled_gate.max())
        if gate_max > gate_min:
            normalized_gate = (upsampled_gate - gate_min) / (gate_max - gate_min)
        else:
            normalized_gate = np.zeros_like(upsampled_gate)

        heat_rgb = (cm.jet(normalized_gate)[..., :3] * 255).astype(np.uint8)
        overlay = (
            0.55 * image_np.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

        Image.fromarray(image_np).save(query_dir / f"{camera_name}_input.png")
        Image.fromarray(heat_rgb).save(query_dir / f"{camera_name}_heatmap.png")
        Image.fromarray(overlay).save(query_dir / f"{camera_name}_overlay.png")

        suppressed_patch_mask = patch_gate < layer_gate_threshold if layer_gate_mode == "threshold" else torch.zeros_like(
            patch_gate, dtype=torch.bool
        )
        upsampled_suppressed_mask = F.interpolate(
            suppressed_patch_mask.float().unsqueeze(0).unsqueeze(0),
            size=(image_height, image_width),
            mode="nearest",
        )[0, 0].numpy()
        Image.fromarray((upsampled_suppressed_mask * 255).astype(np.uint8)).save(
            query_dir / f"{camera_name}_suppressed_mask.png"
        )

    with open(query_dir / "gate_stats.json", "w") as f:
        json.dump(gate_stats, f, indent=2)
    _save_text_pooling_weights(query_dir, base_vla, processor, model_inputs)


def get_vla_action(
    cfg: Any,
    vla: torch.nn.Module,
    processor: Any,
    obs: Dict[str, Any],
    task_label: str,
    action_head: Optional[torch.nn.Module] = None,
    proprio_projector: Optional[torch.nn.Module] = None,
    noisy_action_projector: Optional[torch.nn.Module] = None,
    use_film: bool = False,
    episode_idx: Optional[int] = None,
    policy_query_idx: Optional[int] = None,
) -> List[np.ndarray]:
    """
    Generate action predictions with the VLA policy.

    Args:
        cfg: Configuration object with parameters
        vla: The VLA model
        processor: Model processor for inputs
        obs: Observation dictionary
        task_label: Text description of the task
        action_head: Optional action head for continuous actions
        proprio_projector: Optional proprioception projector
        noisy_action_projector: Optional noisy action projector for diffusion
        use_film: Whether to use FiLM

    Returns:
        List[np.ndarray]: Predicted actions
    """
    with torch.inference_mode():

        # Collect all input images
        all_images = [obs["full_image"]]
        if cfg.num_images_in_input > 1:
            all_images.extend([obs[k] for k in obs.keys() if "wrist" in k])

        # Process images
        all_images = prepare_images_for_vla(all_images, cfg)

        # Extract primary image and additional images
        primary_image = all_images.pop(0)

        # Build VLA prompt
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
        text_token_pool_mask = None

        # Process primary image
        inputs = processor(prompt, primary_image).to(DEVICE, dtype=torch.bfloat16)
        base_vla = _get_base_vla_model(vla)
        if getattr(base_vla.config, "text_token_gate_pool_instruction_only", False):
            text_token_pool_mask = build_instruction_token_mask(
                processor.tokenizer,
                prompt,
                task_label.lower(),
                filter_stopwords=getattr(base_vla.config, "text_token_gate_filter_stopwords", False),
            ).unsqueeze(0).to(DEVICE)

        # Process additional wrist images if any
        if all_images:
            all_wrist_inputs = [
                processor(prompt, image_wrist).to(DEVICE, dtype=torch.bfloat16) for image_wrist in all_images
            ]
            # Concatenate all images
            primary_pixel_values = inputs["pixel_values"]
            all_wrist_pixel_values = [wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs]
            inputs["pixel_values"] = torch.cat([primary_pixel_values] + all_wrist_pixel_values, dim=1)

        # Process proprioception data if used
        proprio = None
        if cfg.use_proprio:
            proprio = obs["state"]
            proprio_norm_stats = vla.norm_stats[cfg.unnorm_key]["proprio"]
            obs["state"] = normalize_proprio(proprio, proprio_norm_stats)
            proprio = obs["state"]

        # Generate action
        if action_head is None:
            # Standard VLA output (single-image inputs, discrete actions)
            action, _ = vla.predict_action(
                **inputs,
                unnorm_key=cfg.unnorm_key,
                do_sample=False,
                text_token_pool_mask=text_token_pool_mask,
            )
        else:
            # Custom action head for continuous actions
            action, _ = vla.predict_action(
                **inputs,
                unnorm_key=cfg.unnorm_key,
                do_sample=False,
                proprio=proprio,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                action_head=action_head,
                use_film=use_film,
                text_token_pool_mask=text_token_pool_mask,
            )

        if episode_idx is not None and policy_query_idx is not None:
            save_gate_activation_maps(
                cfg=cfg,
                vla=vla,
                processed_images=[primary_image] + all_images,
                processor=processor,
                prompt=prompt,
                model_inputs=inputs,
                task_label=task_label,
                episode_idx=episode_idx,
                policy_query_idx=policy_query_idx,
            )

    # Return action chunk as list of actions
    return [action[i] for i in range(len(action))]


def get_action_from_server(
    observation: Dict[str, Any], server_endpoint: str = "http://0.0.0.0:8777/act"
) -> Dict[str, Any]:
    """
    Get VLA action from remote inference server.

    Args:
        observation: Observation data to send to server
        server_endpoint: URL of the inference server

    Returns:
        Dict[str, Any]: Action response from server
    """
    response = requests.post(
        server_endpoint,
        json=observation,
    )
    return response.json()
