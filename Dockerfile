# Recommender API. The model is trained while the image is built, so the image needs
# Books.csv, Ratings.csv and data/ in the build context and nothing at run time.
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-recsys.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-recsys.txt
COPY recsys recsys
COPY Books.csv Ratings.csv ./
# genres, descriptions and newer books (data/*.csv.gz)
COPY data data
RUN python -m recsys.artifacts --root /app --out /artifacts

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt requirements-recsys.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-recsys.txt
COPY recsys recsys
COPY --from=build /artifacts /app/artifacts
ENV RECSYS_ARTIFACT=/app/artifacts/recommender.joblib
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "recsys.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
