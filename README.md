# Workflow-CI — MSML Rice Classification (Muhammad Yusuf / APC005D6Y0216)

Kriteria 3 (CI + Packaging) — Proyek Akhir MSML (Dicoding).

## Isi

- `MLProject/` — `MLProject` (entry point), `python_env.yaml`, `modelling.py` (Optuna tuning: RF/GBM/LogReg, tracked to DagsHub MLflow).
- `Membangun_model/rice_preprocessing/` — `train.csv` / `test.csv` hasil preprocessing (Kriteria 1).
- `.github/workflows/ci.yml` — `mlflow run MLProject` → build Docker image dari model Production → push ke Docker Hub.
- `Dockerfile.mlflow` — fallback image build jika `mlflow models build-docker` gagal di runner CI.

## Hasil

- Tracking online: https://dagshub.com/yusufmuh/msml-rice-classification.mlflow
- Docker image: `docker.io/yusufbinus/msml-rice-model:latest`
- Repo utama (pipeline lengkap): https://github.com/yusufmuh/msml-rice-classification

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=... DAGSHUB_USERNAME=... DAGSHUB_TOKEN=... DAGSHUB_REPO=...
mlflow run MLProject --env-manager=local -P n_trials=20
```
