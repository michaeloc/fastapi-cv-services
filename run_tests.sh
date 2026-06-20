#!/bin/bash
# Run all tests inside the running Docker container.
# Usage: ./run_tests.sh [container_name]
#
# Default container name is "ai_api" (from docker-compose.yaml.dist).

CONTAINER=${1:-ai_api}

# Copy test images from the host into the container.
# Needed because the volume mount ./app:/app overrides anything
# the Dockerfile copied into /app/tests/images/ at build time.
echo "Copying test images into container..."
docker cp ./test_images/. "$CONTAINER":/app/tests/images/

echo "Running tests..."
docker exec -t "$CONTAINER" python -m pytest tests/ -v --color=yes
