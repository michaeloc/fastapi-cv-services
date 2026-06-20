# AI Services API

A FastAPI microservice that exposes computer vision and AI inference capabilities through a versioned REST API. The service handles SKU classification, visual defect detection, object localization, component classification, and LLM-driven QA artifact generation — all running behind a single Docker container with models loaded from an MLflow registry at build time.

## Capabilities

| Domain | Models used |
|---|---|
| **SKU classification** | DINOv2 (feature extraction) + custom ResNet head — 180 product classes |
| **Color / brand / product type** | Fine-tuned ResNet classifiers |
| **Object localization** | YOLOv8 |
| **Defect detection & localization** | YOLOv8 (defect-specific) + bounding-box defect classifier |
| **Product segmentation** | UNet |
| **Component detection & classification** | YOLOv8 + ResNet head |
| **QA artifact generation** | LLM agent via `smolagents` (Alibaba Cloud / OpenAI-compatible) |

## API Endpoints

All routes are prefixed with `/api/v1`. Interactive docs at `http://localhost:8000/docs`.

### SKU Classification — `/skuclassification`

| Method | Path | Description |
|---|---|---|
| POST | `/pipeline/` | Full pipeline: returns super-class, SKU list, color, brand, product type, and confidence scores |
| POST | `/pipeline/color` | Color classification only |
| POST | `/pipeline/brand` | Brand classification only |
| POST | `/pipeline/product_type` | Product type classification only |

All endpoints accept a multipart image upload (`jpg`, `jpeg`, `png`).

**Full pipeline response:**
```json
{
  "status": 200,
  "message": "success",
  "data": {
    "super_class": 42,
    "skus": ["SKU-001", "SKU-002"],
    "confidence": 0.91,
    "color_cls":        { "color": "BRANCO",       "confidence": 0.95 },
    "brand_cls":        { "brand": "BRASTEMP",      "confidence": 0.92 },
    "product_type_cls": { "product_type": "GELADEIRA", "confidence": 0.88 }
  }
}
```

### Object Detection — `/detection`

| Method | Path | Description |
|---|---|---|
| POST | `/` | Localizes the main product in an image (YOLOv8), returns bounding box |

### Defect Detection — `/quality`

| Method | Path | Description |
|---|---|---|
| POST | `/pipeline/` | Detects and classifies defects across multiple images of the same interaction; returns defect counts, total defect area, and an overall quality label (BOM / MEDIO / RUIM) |

### Component Classification — `/component_part_classification`

| Method | Path | Description |
|---|---|---|
| POST | `/` | Classifies the visible component part in an image |

### QA Test Plan Agent — `/test-plan`

LLM-powered agent that generates QA artifacts from a task description in natural language.

| Method | Path | Description |
|---|---|---|
| POST | `/strategy` | Test strategy |
| POST | `/evaluate` | Task evaluation |
| POST | `/acceptance-criteria` | Acceptance criteria |
| POST | `/definition-of-done` | Definition of done |
| POST | `/plan` | Full test plan |
| POST | `/scenarios` | Test scenarios |
| POST | `/deployment-checklist` | Deployment checklist |

## Tech Stack

- **API:** FastAPI + Uvicorn
- **Computer vision:** YOLOv8 (Ultralytics), DINOv2 (via `torch.hub`), ResNet (PyTorch), UNet
- **ML tracking:** MLflow (model registry + artifact download at build time)
- **LLM agent:** `smolagents` + Alibaba Cloud (OpenAI-compatible endpoint)
- **OCR:** EasyOCR
- **Containerization:** Docker + Docker Compose
- **CI/CD:** Bitbucket Pipelines → AWS ECR → ArgoCD

## Project Structure

```
app/
├── main.py                  # FastAPI app factory
├── initializer.py           # Feature-flag-based router registration
├── download_models.py       # Downloads all models from MLflow at build time
├── config.py                # Environment variable loading
├── v1/
│   ├── routers/             # One file per endpoint group
│   ├── services/            # Model loading and inference logic (one class per model)
│   └── utils/
│       ├── image_utils.py   # Transforms, padding, masking
│       ├── bbox_utils.py    # Bounding box coordinate conversion
│       └── doc_utils.py     # Document/OCR helpers
└── tests/
    ├── conftest.py
    └── test_sku_classification.py
```

Each service class loads its model once at startup and exposes a `classification()` or `predict()` method. Router files handle only request parsing and response formatting.

## Setup

### 1. Configure environment

```bash
cp .env.dist .env
# Fill in MLflow credentials and Alibaba Cloud API key
```

| Variable | Description |
|---|---|
| `API_NAME` | Display name in Swagger UI |
| `API_VERSION` | Version string |
| `MLFLOW_USER` | MLflow registry username |
| `MLFLOW_PASSWORD` | MLflow registry password |
| `REMOTE_MLFLOW_SERVER` | MLflow server hostname |
| `MLFLOW_PORT` | MLflow server port |
| `ALB_API_KEY` | Alibaba Cloud API key (for LLM agent) |
| `ALB_BASE_URL` | Alibaba Cloud base URL |
| `ALB_VL_MODEL` | Vision-language model name |

### 2. Run with Docker

```bash
cp docker-compose.yaml.dist docker-compose.yaml
docker compose up --build -d
```

`--build` triggers `download_models.py` inside the image, which pulls all model artifacts from MLflow and saves them to `/data/` in the container. This step can take several minutes on first build.

### 3. Access

- API root: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`

## Enabling / disabling endpoints

`initializer.py` exposes boolean flags for each router group. Set a flag to `False` to exclude that endpoint at startup — useful when running without the corresponding model:

```python
QUALITY_ROUTER = True
SKU_CLASSIFICATION_ROUTER = True
TEST_PLAN_ROUTER = True
COMPONENTS_DETECTION_ROUTER = False   # disabled — model not downloaded
PLATE_LOCALIZATION_ROUTER = False     # disabled
```

## Testing

Tests run **inside the Docker container** where all models are available:

```bash
./run_tests.sh
# or against a specific container:
./run_tests.sh my_container_name
```

The script copies sample images from `test_images/` into the container and runs `pytest`. Tests cover response schema validation, error handling for unsupported file types, and end-to-end inference on all sample images.

## Model download flow

At `docker build` time, `download_models.py` connects to the MLflow registry and downloads each model artifact to `/data/` inside the image. All MLflow credentials are passed as Docker build args and sourced from `.env` — nothing is hardcoded in source.
