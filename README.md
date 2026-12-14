# DIVA

**Dual-Space Intent-Aware Visual Attenuation for Vision-Language-Action Policies**

Kaixi Feng, Guoheng Sun, Ziyao Wang, Yexiao He, Zheyu Shen, Ang Li  
University of Maryland, College Park · AAAI 2027

[Project page](https://kaixi66.github.io/diva-vla/) · [Paper](https://arxiv.org/abs/2610.09144) · [Core implementation](diva_core.py)

DIVA estimates how relevant each visual patch is to the current instruction. The same anchors scale projected patches before the language backbone and attenuate low-relevance visual states inside each decoder block. All patch positions stay in the sequence.

![DIVA architecture](https://kaixi66.github.io/diva-vla/method.png)

## Try the module on CPU

Use Python 3.10+ and PyTorch. No checkpoint, robot or simulator is needed for the tests.

```bash
git clone https://github.com/Kaixi66/DIVA.git
cd DIVA
python -m pip install torch
python -m unittest -v test_diva
```

```python
import torch
from diva_core import DIVA, latent_scale, budget_loss

model = DIVA(llm_dim=64)
patches = torch.randn(2, 32, 64)  # two views with 16 patches each
text = torch.randn(2, 5, 64)
mask = torch.tensor([[True, True, False, True, False]] * 2)
weighted, alpha, weights = model(
    patches, text, language_text_pool_mask=mask, patches_per_image=16
)
scale = latent_scale(alpha)  # apply only to each layer's visual slice
regularizer = 0.01 * budget_loss(alpha, patches_per_image=16)
```

## Train and evaluate on LIBERO

The integration uses [OpenVLA-OFT at e4287e9](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8). This repository contains the changed files. Run the following commands from the DIVA root in a fresh Linux environment with Git, Python 3.10 and CUDA-enabled PyTorch.

```bash
python prepare.py
python -m pip install -e ./oft
```

The preparation script checks out the pinned revision in `oft/` and copies in the DIVA files. It stops if the directory already exists. Follow the upstream [environment instructions](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/SETUP.md) for Flash Attention and the [LIBERO guide](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/LIBERO.md) for the simulator and modified RLDS datasets. Use the prepared checkout for all training and evaluation. Set up access to `openvla/openvla-7b` or set `VLA_PATH` to a writable local copy. The OFT loader syncs model code into checkpoint folders and uses trusted Python model code. Use only trusted checkpoints and keep a separate original copy.

```bash
export DATA_ROOT=/absolute/path/to/modified_libero_rlds
bash run.sh oft
bash run.sh diva
bash run.sh eval
```

1. **OFT** trains on the four suites for 150,000 updates with L1 action regression, two camera views, proprioception and rank-32 LoRA.
2. **DIVA** loads the merged policy, action head and proprioception projector and starts a fresh 10,000-update schedule. AdamW uses a peak learning rate of 5e-4, 1,000 warmup steps, cosine decay toward 5e-5 and gradient clipping at 1.0.
3. **Evaluation** runs Spatial, Object, Goal and Long in sequence on the merged DIVA checkpoint.

Defaults use eight GPUs and eight samples per GPU. Set `GPUS`, `BATCH` and `ACCUM` to adjust the global batch size (their product is 64 in the paper). Logging to W&B is disabled by default. Checkpoints go under `oft/runs/`. Set `RUNS` to an absolute path to change this. To skip stage one, set `OFT_CHECKPOINT` to a merged 150K directory containing `action_head--150000_checkpoint.pt` and `proprio_projector--150000_checkpoint.pt`. Set `DIVA_CHECKPOINT` for evaluation of an existing merged DIVA directory.

## Method settings

| Component | Paper configuration in [run.sh](run.sh) |
|---|---|
| Grounded Text Pooling | Instruction tokens with stopword filtering, visual temperature 0.10, text temperature 0.05 |
| Relevance anchoring | One self-attention block per view, width 512, eight heads, independent sigmoid outputs |
| Input attenuation | Multiply projected visual tokens by their anchors |
| Latent attenuation | Below 0.30, multiply by 1 − 0.50 × (1 − anchor) at each layer |
| Budget | Per-view target 0.40, squared penalty weighted by 0.01 |

Use `--use_diva True --text_pooling grounded --relevance_estimator self_attention` for Grounded Text Pooling and relevance anchoring. The CLI uses `--latent_threshold`, `--latent_strength`, `--relevance_budget` and `--budget_loss_weight`. The OFT adapter retains legacy parameter and configuration keys when reading and writing checkpoints. For continuous actions, the L1 loss is the mean absolute error over batch elements, action steps and action coordinates. Each chunk contributes the sum of absolute errors divided by H × Dₐ. The model hooks live in [modeling_prismatic.py](prismatic/extern/hf/modeling_prismatic.py). [finetune.py](vla-scripts/finetune.py) adds the budget term to the policy loss.

## Scope and verification

This release includes the PyTorch module and LIBERO training and evaluation integration. Checkpoints, datasets, LIBERO-Plus and physical robot deployment are outside this release. CPU tests cover pooling, masking, gradients, thresholding and per-view regularization. Full GPU training and benchmark evaluation have not been rerun on this refactor.

## Citation

```bibtex
@article{feng2026diva,
  title={{DIVA}: Dual-Space Intent-Aware Visual Attenuation for Vision-Language-Action Policies},
  author={Feng, Kaixi and Sun, Guoheng and Wang, Ziyao and He, Yexiao and Shen, Zheyu and Li, Ang},
  journal={arXiv preprint arXiv:2610.09144},
  year={2026}
}
```

## Acknowledgments

Based on [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [OpenVLA](https://github.com/openvla/openvla). The upstream MIT notice is retained in [LICENSE](LICENSE). Model weights and datasets are distributed separately by their respective maintainers.
