import os
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Minimal test app – only mounts the SKU-classification router so that
# heavy models (YOLO, etc.) are NOT loaded during these tests.
# Inside Docker every model referenced by this router is available at /data/.
# ---------------------------------------------------------------------------
from v1.routers.sku_classification import router as sku_router


def _build_app() -> FastAPI:
    app = FastAPI(title="test-app")
    app.include_router(sku_router, prefix="/api/v1")
    return app


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Single TestClient reused for the whole test session (models load once)."""
    return TestClient(_build_app())


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
IMAGES_DIR = os.path.join(os.path.dirname(__file__), "images")


def get_test_image_paths() -> list[str]:
    """Return all .jpg/.jpeg/.png paths found in tests/images/ (recursive)."""
    paths = []
    if os.path.isdir(IMAGES_DIR):
        for root, _, files in os.walk(IMAGES_DIR):
            for fname in sorted(files):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(root, fname))
    return paths


def read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()
