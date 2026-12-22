<h1 align="center">Med-OR</h1>
<p align="center">Curriculum Reinforcement Learning for Open-Ended Medical Visual Reasoning<br>Official implementation · ACM MM 2026</p>

This repository provides the official implementation of **Med-OR**.

Paper: [ACM MM](https://dl.acm.org/doi/10.1145/3767308.3835993) · [arXiv](https://arxiv.org/abs/2505.19213)

[Installation](#-installation) · [Datasets](#-datasets) · [Preprocessing](#-dataset-preprocessing) · [Training](#grpo-training-pipeline) · [Inference](#inference) · [Models](#our-models) · [Citation](#citation)

**Workflow:** Install → prepare and refine the datasets → train on close- and open-ended QA → deploy with vLLM and evaluate.

---

## 🔧 Installation

Please refer to the [`verl`](./verl) folder for detailed installation instructions.

---

## 📚 Datasets

We use publicly available datasets for training and evaluation. Below are the links for download:

- [VQA-RAD](https://osf.io/89kps/)
- [SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE)
- [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa)
- [Quilt-VQA](https://huggingface.co/datasets/wisdomik/Quilt_VQA)
- [MedXpertQA](https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA)
- For **PMC-VQA**, **OmniMedVQA**, and **MMMU Health & Medical** track, we use the test set from [Medical_Multimodal_Evaluation_Data](https://huggingface.co/datasets/FreedomIntelligence/Medical_Multimodal_Evaluation_Data).

For any dataset-related issues, feel free to contact us.

---

## 🧹 Dataset Preprocessing

We refine the open-ended VQA consistency in **VQA-RAD**, **SLAKE**, and **PathVQA**, as detailed in our paper.

### Requirements:
- At least **2 GPUs with 80GB VRAM** for `Qwen2.5-VL-72B`
- We use **[vLLM](https://github.com/vllm-project/vllm)** to accelerate inference

### To preprocess:
```bash
cd preprocess
python clean_medvqa.py
```

## GRPO Training Pipeline
- Step 1: Close-ended QA training
```sh
cd verl
bash examples/train_medcco/train_close_qwen2_5_vl-7b.sh
```
- Step 2: Open-ended QA training
```sh
cd verl
bash examples/train_medcco/train_open_qwen2_5_vl-7b.sh
```

## Inference
- Step 1: Deploy the trained model with vLLM
```sh
cd inference
bash deploy_vllm.sh
```
- Step 2: Run inference on test datasets
```sh
cd inference
python eval_vllm_verl_models.py
```
## Our Models
Model checkpoints will be released separately.
- [Med-OR-7B](#)
- [Med-OR-3B](#)

## Our Datasets
Datasets and preprocessing artifacts will be released separately.
- [Med-OR-TrainingDatasets](#)

## Citation

If you find **Med-OR** useful for your research, please cite our paper:

```bibtex
@inproceedings{rui2026med,
  title={{Med-OR}: Curriculum Reinforcement Learning for Open-Ended Medical Visual Reasoning},
  author={Rui, Shaohao and Chen, Kaitao and Ma, Weijie and Wang, Xiaosong},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={8499--8508},
    doi={10.1145/3767308.3835993}, year={2026}
}
```
