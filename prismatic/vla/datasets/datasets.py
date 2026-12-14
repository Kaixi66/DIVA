"""
datasets.py

Lightweight PyTorch Dataset Definition for wrapping RLDS TFDS Pipeline; just defines transform from RLDS default
format to OpenVLA, IterableDataset shim.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Type

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase

from prismatic.models.backbones.llm.prompting import PromptBuilder
from prismatic.models.backbones.vision import ImageTransform
from prismatic.util.data_utils import tree_map
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import ACTION_DIM, ACTION_PROPRIO_NORMALIZATION_TYPE, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX
from prismatic.vla.datasets.rlds import make_interleaved_dataset, make_single_dataset
from prismatic.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights


TEXT_TOKEN_GATE_STOPWORDS = frozenset({"the", "a", "an", "of", "and", "to", "it"})


def _get_stopword_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans for stopwords in a task instruction."""
    stopword_pattern = "|".join(re.escape(word) for word in sorted(TEXT_TOKEN_GATE_STOPWORDS, key=len, reverse=True))
    return [match.span() for match in re.finditer(rf"\b(?:{stopword_pattern})\b", text.lower())]


def _normalize_token_for_stopword_check(token: str) -> str:
    return token.strip().lower().lstrip("▁Ġ").strip(".,!?;:()[]{}\"'")


def _filter_stopword_tokens(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    instruction: str,
    input_ids: list[int],
    mask: torch.Tensor,
    instruction_start: int,
    add_special_tokens: bool,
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
        tokenized_with_offsets = tokenizer(
            prompt,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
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
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    instruction: str,
    add_special_tokens: bool = True,
    filter_stopwords: bool = False,
) -> torch.Tensor:
    """Return a bool mask that marks only the instruction span in a tokenized prompt."""
    tokenized = tokenizer(prompt, add_special_tokens=add_special_tokens)
    input_ids = tokenized.input_ids
    mask = torch.zeros(len(input_ids), dtype=torch.bool)

    instruction_start = prompt.lower().find(instruction.lower())
    if instruction_start < 0:
        return mask

    instruction_end = instruction_start + len(instruction)

    try:
        tokenized_with_offsets = tokenizer(
            prompt,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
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
                        add_special_tokens,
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
                        add_special_tokens,
                    )
                return mask

    prefix_ids = tokenizer(prompt[:instruction_start], add_special_tokens=add_special_tokens).input_ids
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
            add_special_tokens,
        )

    return mask


@dataclass
class RLDSBatchTransform:
    action_tokenizer: ActionTokenizer
    base_tokenizer: PreTrainedTokenizerBase
    image_transform: ImageTransform
    prompt_builder_fn: Type[PromptBuilder]
    predict_stop_token: bool = True
    use_wrist_image: bool = False
    use_proprio: bool = False
    text_token_gate_filter_stopwords: bool = False

    def __call__(self, rlds_batch: Dict[str, Any]) -> Dict[str, Any]:
        """Converts a RLDS batch to the format expected by the OpenVLA collator/models."""
        dataset_name, current_action = rlds_batch["dataset_name"], rlds_batch["action"][0]
        img = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        lang = rlds_batch["task"]["language_instruction"].decode().lower()
        actions = rlds_batch["action"]

        # Construct Chat-based Prompt =>> Input is default query + language instruction, output are the action tokens
        prompt_builder = self.prompt_builder_fn("openvla")

        # Get future action chunk
        future_actions = rlds_batch["action"][1:]
        future_actions_string = ''.join(self.action_tokenizer(future_actions))

        # Get action chunk string
        current_action_string = self.action_tokenizer(current_action)
        action_chunk_string = current_action_string + future_actions_string
        action_chunk_len = len(action_chunk_string)

        conversation = [
            {"from": "human", "value": f"What action should the robot take to {lang}?"},
            {"from": "gpt", "value": action_chunk_string},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize (w/ `base_tokenizer`)
        prompt = prompt_builder.get_prompt()
        input_ids = self.base_tokenizer(prompt, add_special_tokens=True).input_ids
        text_token_pool_mask = build_instruction_token_mask(
            self.base_tokenizer,
            prompt,
            lang,
            add_special_tokens=True,
            filter_stopwords=self.text_token_gate_filter_stopwords,
        )
        labels = list(input_ids)

        # Tensorize =>> Run Image Transform to get `pixel_values` =>> Return
        #   =>> IMPORTANT :: IF WE'RE USING HF LLM.forward(..., labels=labels), SHIFTING HAPPENS _INSIDE_ MODEL!
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        pixel_values = self.image_transform(img)

        # [CRITICAL] We do not want to take the loss for anything but the predicted action tokens!
        labels[: -(action_chunk_len + 1)] = IGNORE_INDEX
        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX

        return_dict = dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            labels=labels,
            text_token_pool_mask=text_token_pool_mask,
            dataset_name=dataset_name,
            actions=actions,
        )

        # Add additional inputs
        if self.use_wrist_image:
            all_wrist_pixels = []
            for k in rlds_batch["observation"].keys():
                if "wrist" in k:
                    img_wrist = Image.fromarray(rlds_batch["observation"][k][0])
                    pixel_values_wrist = self.image_transform(img_wrist)
                    all_wrist_pixels.append(pixel_values_wrist)
            return_dict["pixel_values_wrist"] = torch.cat(all_wrist_pixels, dim=0)
        if self.use_proprio and "proprio" in rlds_batch["observation"]:
            proprio = rlds_batch["observation"]["proprio"]
            return_dict["proprio"] = proprio

        return return_dict


class RLDSDataset(IterableDataset):
    def __init__(
        self,
        data_root_dir: Path,
        data_mix: str,
        batch_transform: RLDSBatchTransform,
        resize_resolution: Tuple[int, int],
        shuffle_buffer_size: int = 256_000,
        train: bool = True,
        image_aug: bool = False,
    ) -> None:
        """Lightweight wrapper around RLDS TFDS Pipeline for use with PyTorch/OpenVLA Data Loaders."""
        self.data_root_dir, self.data_mix, self.batch_transform = data_root_dir, data_mix, batch_transform

        # Configure RLDS Dataset(s)
        if self.data_mix in OXE_NAMED_MIXTURES:
            mixture_spec = OXE_NAMED_MIXTURES[self.data_mix]
        else:
            # Assume that passed "mixture" name is actually a single dataset -- create single-dataset "mix"
            mixture_spec = [(self.data_mix, 1.0)]

        # fmt: off
        if "aloha" in self.data_mix:
            load_camera_views = ("primary", "left_wrist", "right_wrist")
        else:
            load_camera_views = ("primary", "wrist")

        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            self.data_root_dir,
            mixture_spec,
            load_camera_views=load_camera_views,
            load_depth=False,
            load_proprio=True,
            load_language=True,
            action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
        )
        rlds_config = dict(
            traj_transform_kwargs=dict(
                window_size=1,                                      # If we wanted to feed / predict more than one step
                future_action_window_size=NUM_ACTIONS_CHUNK-1,      # For action chunking
                skip_unlabeled=True,                                # Skip trajectories without language labels
                goal_relabeling_strategy="uniform",                 # Goals are currently unused
            ),
            frame_transform_kwargs=dict(
                resize_size=resize_resolution,
                num_parallel_calls=16,                          # For CPU-intensive ops (decoding, resizing, etc.)
            ),
            dataset_kwargs_list=per_dataset_kwargs,
            shuffle_buffer_size=shuffle_buffer_size,
            sample_weights=weights,
            balance_weights=True,
            traj_transform_threads=len(mixture_spec),
            traj_read_threads=len(mixture_spec),
            train=train,
        )

        # If applicable, enable image augmentations
        if image_aug:
            rlds_config["frame_transform_kwargs"].update({"image_augment_kwargs" : dict(
                random_resized_crop=dict(scale=[0.9, 0.9], ratio=[1.0, 1.0]),
                random_brightness=[0.2],
                random_contrast=[0.8, 1.2],
                random_saturation=[0.8, 1.2],
                random_hue=[0.05],
                augment_order=[
                    "random_resized_crop",
                    "random_brightness",
                    "random_contrast",
                    "random_saturation",
                    "random_hue",
                ],
            )}),
        # fmt: on

        # Initialize RLDS Dataset
        self.dataset, self.dataset_length, self.dataset_statistics = self.make_dataset(rlds_config)

    def make_dataset(self, rlds_config):
        return make_interleaved_dataset(**rlds_config)

    def __iter__(self) -> Dict[str, Any]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            yield self.batch_transform(rlds_batch)

    def __len__(self) -> int:
        return self.dataset_length

    # === Explicitly Unused ===
    def __getitem__(self, idx: int) -> None:
        raise NotImplementedError("IterableDataset does not implement map-style __getitem__; see __iter__ instead!")


class EpisodicRLDSDataset(RLDSDataset):
    """Returns full episodes as list of steps instead of individual transitions (useful for visualizations)."""

    def make_dataset(self, rlds_config):
        per_dataset_kwargs = rlds_config["dataset_kwargs_list"]
        assert len(per_dataset_kwargs) == 1, "Only support single-dataset `mixes` for episodic datasets."

        return make_single_dataset(
            per_dataset_kwargs[0],
            train=rlds_config["train"],
            traj_transform_kwargs=rlds_config["traj_transform_kwargs"],
            frame_transform_kwargs=rlds_config["frame_transform_kwargs"],
        )

    def __iter__(self) -> Dict[str, Any]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            out = [
                self.batch_transform(tree_map(lambda x: x[i], rlds_batch))  # noqa: B023
                for i in range(rlds_batch["action"].shape[0])
            ]
            yield out


class DummyDataset(Dataset):
    def __init__(
        self,
        action_tokenizer: ActionTokenizer,
        base_tokenizer: PreTrainedTokenizerBase,
        image_transform: ImageTransform,
        prompt_builder_fn: Type[PromptBuilder],
    ) -> None:
        self.action_tokenizer = action_tokenizer
        self.base_tokenizer = base_tokenizer
        self.image_transform = image_transform
        self.prompt_builder_fn = prompt_builder_fn

        # Note =>> We expect the dataset to store statistics for action de-normalization. Specifically, we store the
        # per-dimension 1st and 99th action quantile. The values below correspond to "no normalization" for simplicity.
        self.dataset_statistics = {
            "dummy_dataset": {
                "action": {"q01": np.zeros((7,), dtype=np.float32), "q99": np.ones((7,), dtype=np.float32)}
            }
        }

    def __len__(self):
        # TODO =>> Replace with number of elements in your dataset!
        return 10000

    def __getitem__(self, idx):
        # TODO =>> Load image, action and instruction from disk -- we use dummy values
        image = Image.fromarray(np.asarray(np.random.rand(224, 224, 3) * 255.0, dtype=np.uint8))
        action = np.asarray(np.random.rand(7), dtype=np.float32)
        instruction = "do something spectacular"

        # Add instruction to VLA prompt
        prompt_builder = self.prompt_builder_fn("openvla")
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {instruction}?"},
            {"from": "gpt", "value": self.action_tokenizer(action)},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize (w/ `base_tokenizer`)
        input_ids = self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)

        # Tensorize =>> Run Image Transform to get `pixel_values` =>> Return
        #   =>> IMPORTANT :: IF WE'RE USING HF .forward(..., labels=labels), SHIFTING HAPPENS _INSIDE_ MODEL!
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        pixel_values = self.image_transform(image)

        # [CRITICAL] We do not want to take the loss for anything but the predicted action tokens!
        labels[: -(len(action) + 1)] = IGNORE_INDEX

        return dict(pixel_values=pixel_values, input_ids=input_ids, labels=labels)
