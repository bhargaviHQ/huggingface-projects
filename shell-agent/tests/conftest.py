import pytest

from shell_agent.sandbox import build_image


@pytest.fixture(scope="session", autouse=True)
def image():
    build_image()
