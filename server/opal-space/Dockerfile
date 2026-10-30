# llama.cpp's own server, with Python for the small front door that checks keys and picks the brain.
FROM ghcr.io/ggml-org/llama.cpp:server
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip && rm -rf /var/lib/apt/lists/* \
 && pip3 install --no-cache-dir --break-system-packages huggingface_hub
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user
COPY --chown=user start.sh door.py ./
ENTRYPOINT []
CMD ["bash", "start.sh"]
