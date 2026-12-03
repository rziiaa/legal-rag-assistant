# Image de l'API LexCommande.
# Par défaut, torch en version CPU : l'image reste plus légère et tourne partout.
# Pour la carte graphique : TORCH_INDEX=cu130 (voir docker-compose.gpu.yml).
FROM python:3.13-slim

ARG TORCH_INDEX=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

RUN useradd --create-home --uid 1000 app && mkdir /models && chown app /models
WORKDIR /app

# Couche la plus lourde en premier : elle n'est reconstruite que si TORCH_INDEX change.
RUN pip install torch --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

# Dépendances du projet, installées avant de copier le code pour profiter du cache.
COPY pyproject.toml ./
RUN mkdir -p src/lra && touch src/lra/__init__.py && pip install -e ".[api,embed]"

COPY src ./src
COPY prompts ./prompts

USER app
EXPOSE 8000

# Les modèles se téléchargent au premier démarrage (plusieurs Go) : délai de grâce long.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "lra.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
