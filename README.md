# TALAS-M: Teacher-Anchored Layer Alignment with Muon Optimization for Embedding Distillation

<p align="center">
  <a href="https://doi.org/10.1007/s10618-026-01298-5"><img src="https://img.shields.io/badge/DMKD-2027-red" alt="Data Mining and Knowledge Discovery" /></a>
  <a href="https://aclanthology.org/2026.acl-long.1509/"><img src="https://img.shields.io/badge/ACL-2026-blueviolet" alt="ACL 2026" /></a>
  <img src="https://img.shields.io/badge/status-research-blue" alt="Status" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License" />
  <img src="https://img.shields.io/badge/benchmarks-9-orange" alt="Benchmarks" />
</p>

> **TALAS-M** is an efficient embedding distillation framework that eliminates online teacher inference by training entirely on precomputed teacher embeddings, consistently outperforming strong distillation baselines across nine benchmarks and three teacher–student pairs.
>
> 📄 *Official implementation of [**TALAS-M: teacher-anchored layer alignment with Muon optimization for embedding distillation**](https://doi.org/10.1007/s10618-026-01298-5), published in [**Data Mining and Knowledge Discovery**](https://link.springer.com/journal/10618).*
>
> 💡 *This is the journal extension of our **ACL 2026** paper: [**TALAS: Teacher-Anchored Layer Alignment with Adaptive Sharpness-Aware Minimization for Embedding Distillation**](https://aclanthology.org/2026.acl-long.1509/).*

> Checkpoints are available on Hugging Face: [https://huggingface.co/phongdq/TALAS-M-Ckpts](https://huggingface.co/phongdq/TALAS-M-Ckpts)

## 🔥 News & Updates

- **[Dec 2026]** 🎉 [**TALAS-M**](https://doi.org/10.1007/s10618-026-01298-5) was published in *Data Mining and Knowledge Discovery* (Springer), vol. 41, article 6.
- **[2026]** 🚀 Released **TALAS-M** code, training workflows, and pretrained checkpoints on [Hugging Face](https://huggingface.co/phongdq/TALAS-M-Ckpts).
- **[Jul 2026]** 🎉 Our foundational paper [**TALAS**](https://aclanthology.org/2026.acl-long.1509/) was officially published in the *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026, Long Papers)*.

## ✨ What's new in TALAS-M

TALAS-M keeps the core objectives of TALAS (Teacher-Anchored Multi-Layer Distillation and Layer-Aligned Self-Distillation) and its offline teacher-embedding pipeline, and adds:

- **Adaptive Center-of-Mass (ACM) pooling**, which weights tokens according to the input when building sentence embeddings.
- **Hybrid optimization**, using Muon for 2D weight matrices and AdamW for all other parameters.
- **Extended analysis and experiments**, covering representation diversity, loss curvature, pooling, layer depth, efficiency, and an additional baseline (MoL).

## Quick start

- Colab example for the TALAS training workflow: 
  <a href="https://colab.research.google.com/drive/1-dkAwzS2QlJlhHofRJKwaOP1_Fz5zcs-?usp=sharing">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" />
  </a>

- Colab example for the TALAS-M training workflow: 
  <a href="https://colab.research.google.com/drive/14vF11kvVYzb8rKrkMfLP3H_xQOMCOR-t?usp=sharing">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" />
  </a>

### Environment

1. Install `uv` if needed:

```sh
python -m pip install uv
```

2. Sync dependencies:

```sh
uv sync
```

3. Activate the virtual environment:

```sh
source .venv/bin/activate
```

### Data and Pre-train Model

1. Download the dataset:

```sh
./scripts/download_data.sh
```

2. Download the model:

```sh
./scripts/download_model.sh
```

### Train

```sh
./scripts/train_talas_m_bert.sh
```

### Evaluation

```sh
python eval.py \
    --model_name "ckpt/bert/bert-checkpoint-epoch4" \
    --tokenizer "bert-base-uncased" \
    --batch_size 64 \
    --device "cuda" \
    --seed 42
```

## 📝 Citation

If you find this work useful, please cite:

**TALAS-M (journal version)**

```bibtex
@article{dao-etal-2027-talas-m,
    title = "{TALAS-M}: Teacher-Anchored Layer Alignment with {Muon} Optimization for Embedding Distillation",
    author = "Dao, Quoc Phong  and
      Nguyen, Quoc Nhat Minh  and
      Pham, Khanh Chi  and
      Do, Phan Thuan  and
      Ngo Van, Linh",
    journal = "Data Mining and Knowledge Discovery",
    volume = "41",
    number = "1",
    pages = "6",
    year = "2027",
    publisher = "Springer",
    issn = "1573-756X",
    doi = "10.1007/s10618-026-01298-5",
    url = "https://doi.org/10.1007/s10618-026-01298-5",
}
```

**TALAS (conference version)**

```bibtex
@inproceedings{dao-etal-2026-talas,
    title = "{TALAS}: Teacher-Anchored Layer Alignment with Adaptive Sharpness-Aware Minimization for Embedding Distillation",
    author = "Dao, Quoc Phong  and
      Nguyen, Hoang Son  and
      Chi, Pham Khanh  and
      Van, Linh Ngo  and
      Diep, Nguyen Thi Ngoc  and
      Nguyen, Thien Huu  and
      Le, Trung",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1509/",
    doi = "10.18653/v1/2026.acl-long.1509",
    pages = "32705--32723",
    ISBN = "979-8-89176-390-6",
}
```
