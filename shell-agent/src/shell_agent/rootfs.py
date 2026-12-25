"""The files of the sandbox's Debian image without docker: the same image, from Docker Hub, checked by its digest."""

import hashlib
import http.client
import json
import os
import platform
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from .sandbox import DOCKERFILE_DIR

HUB = "https://registry-1.docker.io/v2/library/debian"
TOKEN = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/debian:pull"
TYPES = ", ".join(f"application/vnd.{t}+json" for t in (
    "oci.image.index.v1", "oci.image.manifest.v1", "docker.distribution.manifest.list.v2",
    "docker.distribution.manifest.v2"))
ARCH = {"x86_64": "amd64", "aarch64": "arm64"}
DEVICES = {"null": 3, "zero": 5, "full": 7, "random": 8, "urandom": 9}


def image_digest() -> str:
    return re.search(r"^FROM debian@(sha256:[0-9a-f]{64})$", (DOCKERFILE_DIR / "Dockerfile").read_text(), re.M).group(1)


def fetch(kind: str, digest: str, token: str) -> bytes:
    request = urllib.request.Request(f"{HUB}/{kind}/{digest}", headers={"Accept": TYPES})
    request.add_unredirected_header("Authorization", f"Bearer {token}")  # not for the storage it redirects to
    for last in (False, False, True):
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                data = answer.read()
            break
        except (OSError, http.client.HTTPException):  # the connection broke
            if last:
                raise
            time.sleep(2)
    if f"sha256:{hashlib.sha256(data).hexdigest()}" != digest:
        raise RuntimeError(f"{kind} {digest}: the content does not match the digest")
    return data


def build(folder: Path) -> Path:
    """Unpack the image into a folder named after its digest, once. Needs root."""
    digest = image_digest()
    root = folder / digest[7:19]
    if root.exists():
        return root
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with urllib.request.urlopen(TOKEN, timeout=60) as answer:
        token = json.load(answer)["token"]
    arch = ARCH[platform.machine()]
    manifest = next(m["digest"] for m in json.loads(fetch("manifests", digest, token))["manifests"]
                    if m["platform"]["architecture"] == arch and m["platform"]["os"] == "linux")
    new = Path(tempfile.mkdtemp(dir=folder))
    for layer in json.loads(fetch("manifests", manifest, token))["layers"]:
        subprocess.run(["tar", "-xz", "--numeric-owner", "-C", str(new)], check=True,
                       input=fetch("blobs", layer["digest"], token))
    for name, minor in DEVICES.items():
        device = new / "dev" / name
        device.unlink(missing_ok=True)
        os.mknod(device, 0o020666, os.makedev(1, minor))
        device.chmod(0o666)
    for shared in ("run/lock", "var/tmp"):  # the agent may only write to its home folder and /tmp
        (new / shared).chmod(0o755)
    (new / "etc/resolv.conf").write_text("nameserver 192.0.2.1\n")  # an address that belongs to nobody
    (new / "home/agent").mkdir()
    new.chmod(0o755)
    try:
        new.rename(root)
    except OSError:  # another process was first
        subprocess.run(["rm", "-rf", str(new)], check=True)
    return root
