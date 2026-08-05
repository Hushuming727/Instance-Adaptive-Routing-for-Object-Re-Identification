# Instance-Adaptive Routing for Object Re-Identification with Heterogeneous Experts

Official implementation of our ICMR 2026 paper. The project provides BLIP-2 attribute extraction, Qwen2.5-VL router training with SFT and GRPO, retrieval-augmented routing, evaluation, and LLaVA/Gemini baselines.

The paper is available [here](paper/instance_adaptive_routing.pdf).

## Pipeline

![Pipeline](pipeline.png)

## Introduction

We present **MLLM-based Auto Router**, a fully automated framework for multimodal person re-identification that dynamically selects the most suitable expert model for each query. Instead of relying on a single unified model, our framework maintains a toolbox of **10 strong ReID experts**, each designed for different modalities and deployment scenarios, and uses a multimodal large language model as a routing policy to choose the best one for retrieval. To make routing reliable and effective, we construct a 14,000-sample multimodal pedestrian dataset with tool-selection annotations obtained through systematic benchmarking, and further optimize the router with supervised fine-tuning and reinforcement learning from retrieval feedback. We also build a 300-entry retrieval-augmented knowledge base to support open-set tool selection at inference time. Extensive experiments on challenging cross-modal and cross-domain benchmarks demonstrate that our framework delivers more accurate and robust retrieval than existing MLLM-based ReID approaches.

## Prepare Datasets

The project uses the following datasets:

- DukeMTMC-ReID
- PKUSketchReID
- VRAI-Dataset
- PRAI
- Occluded-REID
- VeRi
- RSTPReid
- MSVR310
- RGBNT100
- DN-348

After sampling these datasets with `datamanage.py`, organize them into a unified dataset for training and evaluation.

## Structure

- `src/icmr_router`: maintained source code
- `data`: dataset layout and JSON format description
- `tests`: core parsing and routing tests
- `paper`: published paper
- `weights`: placeholder for model adapters
- `outputs`: local training and evaluation outputs

## Installation

```bash
pip install -e ".[training,rag]"
```

Install optional BLIP-2 or Gemini dependencies when required:

```bash
pip install -e ".[blip]"
pip install -e ".[gemini]"
```

## Usage

```bash
icmr-sft --help
icmr-grpo --help
icmr-evaluate --help
icmr-rag --help
```

Dataset formats are described in `data/README.md`. API credentials must be provided through `OPENAI_API_KEY` or `GOOGLE_API_KEY` and must not be committed.

## Data and Weights

Training data, evaluation annotations, and additional model weights will be released separately. Local datasets, checkpoints, and experiment outputs are excluded from version control.

## Citation

```bibtex
@inproceedings{hu2026instance,
  title={Instance-Adaptive Routing for Object Re-Identification with Heterogeneous Experts},
  author={Hu, Shuming and Fu, Chuan and He, Shuting and Ding, Henghui},
  booktitle={Proceedings of the International Conference on Multimedia Retrieval},
  year={2026},
  doi={10.1145/3805622.3810872}
}
```
