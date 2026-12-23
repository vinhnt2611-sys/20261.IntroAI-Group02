FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/user/.cache/huggingface \
    DEMO_HOST=0.0.0.0 \
    DEMO_PORT=7860 \
    DEMO_TORCH_THREADS=2

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY demo/requirements.txt demo/requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0 \
    && python -m pip install --no-cache-dir -r demo/requirements.txt

COPY --chown=1000:1000 src src
COPY --chown=1000:1000 demo/app.py demo/app.py
COPY --chown=1000:1000 demo/static demo/static
COPY --chown=1000:1000 data/dataset.csv data/dataset.csv

USER user
RUN python -c "from demo.app import checkpoint_folder; checkpoint_folder()"

EXPOSE 7860
CMD ["python", "demo/app.py"]
