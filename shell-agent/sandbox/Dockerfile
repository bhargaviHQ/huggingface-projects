# debian:bookworm-slim on 2026-12-23, pinned so that every attempt starts from the same files
FROM debian@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
RUN useradd --create-home --uid 1000 --shell /bin/bash agent
USER agent
WORKDIR /home/agent
