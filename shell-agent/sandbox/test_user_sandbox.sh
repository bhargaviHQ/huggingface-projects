#!/usr/bin/env bash
# Runs the tests with the sandbox for Kaggle, in a container that allows what Kaggle allows: root with docker's
# default capabilities, no docker and no namespaces. Extra arguments go to pytest.
set -euo pipefail
cd "$(dirname "$0")/.."
name=shell-agent-user-$$
trap 'docker rm --force "$name" > /dev/null' EXIT
docker run --detach --init --name "$name" python:3.12-slim-bookworm sleep 1800 > /dev/null
docker exec "$name" pip install --quiet --root-user-action=ignore "pytest>=8" "pytest-xdist>=3"
docker exec "$name" mkdir /project
tar -c --exclude=__pycache__ src tests tasks variants.toml sandbox pyproject.toml | docker cp - "$name:/project"
docker exec --workdir /project --env PYTHONPATH=src --env SHELL_AGENT_SANDBOX=user "$name" \
  python -m pytest -q -p no:cacheprovider "$@" tests/test_{usersandbox,runner,effects,all_tasks,baseline}.py
