import os
import pytest

from shell_agent.sandbox import build_image


@pytest.fixture(scope="session", autouse=True)
def image():
    if os.environ.get("SHELL_AGENT_SANDBOX") != "user":
        build_image()
