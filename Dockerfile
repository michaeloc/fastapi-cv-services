FROM python:3.11-slim

# Install dependencies
RUN apt-get update && apt-get install -y libgl1 libglib2.0-dev

# Run the command
CMD ["python", "app.py"]

# Set the working directory
WORKDIR /app
COPY ./app /app
COPY ./test_images /app/tests/images

# Copy the application requirements and install
COPY requirements.txt .
COPY ./data /data
COPY .env.dist .
RUN mv .env.dist .env

RUN python -m pip install --upgrade pip setuptools wheel

RUN pip install -r requirements.txt

ARG MLFLOW_USER
ARG MLFLOW_PASSWORD
ARG REMOTE_MLFLOW_SERVER
ARG MLFLOW_PORT
ARG IS_PRODUCTION

ENV MLFLOW_USER_B=$MLFLOW_USER
ENV MLFLOW_PASSWORD_B=$MLFLOW_PASSWORD
ENV REMOTE_MLFLOW_SERVER_B=$REMOTE_MLFLOW_SERVER
ENV MLFLOW_PORT_B=$MLFLOW_PORT
ENV IS_PRODUCTION=$IS_PRODUCTION

# Download the models from MLflow registry
RUN python download_models.py
RUN rm .env

# Expose the port and set the entry point
EXPOSE 8000
ENTRYPOINT ["sh", "-c", "uvicorn main:app --reload --port=8000 --host=0.0.0.0"]
