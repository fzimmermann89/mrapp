"""Stage pinned Pyodide packages and the offline Pyright filesystem for Vite."""

import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

assets = Path("public")
runtime = assets / "torch/runtime"
pyodide = Path("node_modules/pyodide")
for file in (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
):
    shutil.copy(pyodide / file, runtime)
lock = json.loads((runtime / "pyodide-lock.json").read_text())
version = json.loads((pyodide / "package.json").read_text())["version"]
packages = {}


def include(name):
    if name not in packages:
        packages[name] = lock["packages"][name]
        for dep in packages[name]["depends"]:
            include(dep)


for name in [
    "libopenblas",
    "numpy",
    "sympy",
    "networkx",
    "fsspec",
    "jinja2",
    "typing-extensions",
    "requests",
    "setuptools",
    "matplotlib",
    "h5py",
    "pywavelets",
    "scipy",
]:
    include(name)


def download(pkg):
    path = runtime / pkg["file_name"]

    def valid():
        return (
            path.exists()
            and hashlib.sha256(path.read_bytes()).hexdigest() == pkg["sha256"]
        )

    if not valid():
        url = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{path.name}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path, url], check=True)
        if not valid():
            raise ValueError(f"Unexpected checksum for {path.name}")


with ThreadPoolExecutor(5) as pool:
    list(pool.map(download, packages.values()))

for file in Path("node_modules/@typefox/pyright-browser/dist").glob("*.LICENSE.txt"):
    shutil.copy(file, assets)
typeshed = Path("node_modules/pyright/dist/typeshed-fallback")
shutil.copy(typeshed / "LICENSE", assets / "typeshed-LICENSE")
files = {
    "/typeshed/" + str(p.relative_to(typeshed)): p.read_text()
    for p in (typeshed / "stdlib").rglob("*")
    if p.is_file()
}
with ZipFile(assets / "torch/modules.zip") as archive:
    for name in archive.namelist():
        if (name.startswith("mr2/") or name == "modl.py") and name.endswith(".py"):
            files["/workspace/" + name] = archive.read(name).decode()
with ZipFile(runtime / json.loads((runtime / "torch.json").read_text())) as archive:
    for name in archive.namelist():
        if (
            name
            in {
                "torch/__init__.py",
                "torch/_tensor.py",
                "torch/types.py",
                "torch/nn/__init__.py",
            }
            or name.startswith("torch/_C/")
            and name.endswith(".pyi")
        ):
            files["/workspace/" + name] = archive.read(name).decode()
files["/workspace/reconstruction.py"] = (assets / "reconstruction.py").read_text()
(assets / "libraries.json").write_text(json.dumps(files))

# Read the same dataclasses as the worker so the UI can start before PyTorch.
sys.dont_write_bytecode = True
sys.path.insert(0, str(assets.resolve()))
from reconstruction import describe

catalog = [
    describe(path.stem, path.read_text())
    for path in sorted(Path("methods").glob("*.py"))
]
Path("src/algorithms/catalog.json").write_text(json.dumps(catalog))
