FROM python:3.11-slim

RUN useradd --create-home app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY migrations ./migrations
# Editable, so the code still finds /app/migrations. No GPU or compiler needed.
RUN pip install --no-cache-dir -e '.[rag]' \
    && mkdir -p .cache documents data && chown -R app .cache documents data
USER app
# Keep both model downloads in the one folder that is a volume.
ENV HF_HOME=/app/.cache/huggingface
ENTRYPOINT ["rag"]
CMD ["--help"]
