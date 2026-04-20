# [ICMR] Instance-Adaptive Routing for Object Re-Identification with Heterogeneous Experts

This work addresses the object re-identification task in complex multimodal scenarios and achieves promising results in evaluation.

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

## Methods

_Coming soon._