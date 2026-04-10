# House Segmentation Service

Minimal Lab 1 update for aerial house segmentation. The old pretrained TTS model has been replaced with a small UNet segmentation model trained from the prepared aerial image masks.

## Secrets Injection

Copy `.env.example` to `.env` and set local values. `.env` is ignored by git.

```bash
APP_API_KEY=replace-me
MODEL_PATH=artifacts/models/house_unet.pt
```

When `APP_API_KEY` is set, `/predict` requires `X-API-Key`.

## Dataset Preparation

`pixel_mask.ipynb` is included as the Week 7 source. The reusable mask-generation code is in `scripts/prepare_dataset.py`.

```bash
python scripts/prepare_dataset.py --output-dir data/processed --max-samples 200
```

This downloads `keremberke/satellite-building-segmentation`, converts building bounding boxes into pixel masks, and writes:

```text
data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv
data/processed/images/
data/processed/masks/
```

## Train and Evaluate

```bash
python scripts/train_segmentation.py --data-dir data/processed --epochs 5
python scripts/evaluate_segmentation.py --data-dir data/processed
```

Evaluation reports IoU and Dice score and saves prediction screenshots to `artifacts/predictions/`.

## API

```bash
python app.py
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: replace-me" \
  -F "image=@sample_aerial.png" \
  --output house_mask.png
```

Endpoints:

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Service info |
| `/health` | GET | Health check and model checkpoint status |
| `/predict` | POST | Returns a PNG house mask for multipart field `image` |

## CI/CD

GitHub Actions config is in `.github/workflows/ci-cd.yml`.

Pipeline stages:

1. Install dependencies and run `pytest`.
2. Build the Docker image.
3. Push to Docker Hub when `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` repository secrets are configured.

## Docker

```bash
docker build -t house-segmentation-service:latest .
docker run --env-file .env -p 5000:5000 house-segmentation-service:latest
```

If port 5000 is already in use on your machine, keep the container port as 5000 and change only the host port:

```bash
docker run --env-file .env -p 5001:5000 house-segmentation-service:latest
```
