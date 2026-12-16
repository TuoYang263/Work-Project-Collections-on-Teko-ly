FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements.txt

RUN groupadd --gid 10001 app && \
    useradd \
        --uid 10001 \
        --gid 10001 \
        --no-create-home \
        --shell /usr/sbin/nologin \
        app

COPY app.py \
     serving_client.py \
     geo_data.py \
     map_context.py \
     zone_view.py \
     playback_data.py \
     playback_runner.py \
     playback_ui.py \
     playback_view.py \
     ./

COPY assets/taxi_zones.geojson \
     assets/taxi_zones_metadata.json \
     assets/borough_outlines.json \
     ./assets/

COPY .streamlit/config.toml ./.streamlit/config.toml

USER 10001:10001

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]