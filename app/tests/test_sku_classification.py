"""
Integration tests for:
  POST /api/v1/skuclassification/pipeline/         → get_sku_classification
  POST /api/v1/skuclassification/pipeline/color    → get_color_classification

Run inside Docker (models must be present at /data/):
  docker exec <container> python -m pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient

from tests.conftest import get_test_image_paths, read_image_bytes

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SKU_URL = "/api/v1/skuclassification/pipeline/"
COLOR_URL = "/api/v1/skuclassification/pipeline/color"


def _post_image(client: TestClient, url: str, image_bytes: bytes, filename: str):
    return client.post(
        url,
        files={"file": (filename, image_bytes, "image/jpeg")},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def image_paths():
    paths = get_test_image_paths()
    if not paths:
        pytest.skip("No images found in tests/images/ – add .jpg/.jpeg/.png files to run these tests.")
    return paths


# ---------------------------------------------------------------------------
# color classification – response schema
# ---------------------------------------------------------------------------

EXPECTED_COLOR_FIELDS = {"color_index", "color", "confidence"}


class TestColorClassification:

    def test_valid_image_returns_200(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        response = _post_image(client, COLOR_URL, img, "test.jpg")
        assert response.status_code == 200

    def test_response_envelope(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        body = _post_image(client, COLOR_URL, img, "test.jpg").json()
        assert body["status"] == 200
        assert body["message"] == "success"
        assert "data" in body

    def test_data_fields_present(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, COLOR_URL, img, "test.jpg").json()["data"]
        assert EXPECTED_COLOR_FIELDS.issubset(data.keys()), (
            f"Missing fields: {EXPECTED_COLOR_FIELDS - data.keys()}"
        )

    def test_confidence_is_float_between_0_and_1(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, COLOR_URL, img, "test.jpg").json()["data"]
        assert isinstance(data["confidence"], float)
        assert 0.0 <= data["confidence"] <= 1.0

    def test_color_is_string(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, COLOR_URL, img, "test.jpg").json()["data"]
        assert isinstance(data["color"], str)

    def test_invalid_extension_returns_400(self, client):
        response = client.post(
            COLOR_URL,
            files={"file": ("document.txt", b"not an image", "text/plain")},
        )
        assert response.status_code == 400

    @pytest.mark.parametrize("ext", ["jpg", "jpeg", "png"])
    def test_accepted_extensions(self, client, image_paths, ext):
        img = read_image_bytes(image_paths[0])
        response = _post_image(client, COLOR_URL, img, f"test.{ext}")
        assert response.status_code == 200

    def test_all_images_return_200(self, client, image_paths):
        """Smoke test: every image in tests/images/ must return 200."""
        for path in image_paths:
            img = read_image_bytes(path)
            fname = path.rsplit("/", 1)[-1]
            response = _post_image(client, COLOR_URL, img, fname)
            assert response.status_code == 200, f"Failed for {fname}"


# ---------------------------------------------------------------------------
# SKU classification – response schema
# ---------------------------------------------------------------------------

EXPECTED_SKU_FIELDS = {
    "super_class",
    "agregated_features",
    "skus",
    "confidence",
    "color_cls",
    "brand_cls",
    "product_type_cls",
}

EXPECTED_COLOR_CLS_FIELDS = {"color_index", "color", "confidence"}
EXPECTED_BRAND_CLS_FIELDS = {"brand_index", "brand", "confidence"}
EXPECTED_PRODUCT_TYPE_CLS_FIELDS = {"product_type_index", "product_type", "confidence"}


class TestSKUClassification:

    def test_valid_image_returns_200(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        response = _post_image(client, SKU_URL, img, "test.jpg")
        assert response.status_code == 200

    def test_response_envelope(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        body = _post_image(client, SKU_URL, img, "test.jpg").json()
        assert body["status"] == 200
        assert body["message"] == "success"
        assert "data" in body

    def test_data_top_level_fields(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert EXPECTED_SKU_FIELDS.issubset(data.keys()), (
            f"Missing fields: {EXPECTED_SKU_FIELDS - data.keys()}"
        )

    def test_confidence_is_float_between_0_and_1(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert isinstance(data["confidence"], float)
        assert 0.0 <= data["confidence"] <= 1.0

    def test_nested_color_cls_schema(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert EXPECTED_COLOR_CLS_FIELDS.issubset(data["color_cls"].keys())

    def test_nested_brand_cls_schema(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert EXPECTED_BRAND_CLS_FIELDS.issubset(data["brand_cls"].keys())

    def test_nested_product_type_cls_schema(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert EXPECTED_PRODUCT_TYPE_CLS_FIELDS.issubset(data["product_type_cls"].keys())

    def test_skus_is_list_or_unknown(self, client, image_paths):
        img = read_image_bytes(image_paths[0])
        data = _post_image(client, SKU_URL, img, "test.jpg").json()["data"]
        assert isinstance(data["skus"], (list, str)), (
            f"Expected list or 'unknown', got {type(data['skus'])}"
        )

    def test_invalid_extension_returns_400(self, client):
        response = client.post(
            SKU_URL,
            files={"file": ("document.txt", b"not an image", "text/plain")},
        )
        assert response.status_code == 400

    def test_all_images_return_200(self, client, image_paths):
        """Smoke test: every image in tests/images/ must return 200."""
        for path in image_paths:
            img = read_image_bytes(path)
            fname = path.rsplit("/", 1)[-1]
            response = _post_image(client, SKU_URL, img, fname)
            assert response.status_code == 200, f"Failed for {fname}"
