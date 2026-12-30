"""Stage pinned Pyodide packages and the offline Pyright filesystem for Vite."""

import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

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


startup = [
    "libopenblas",
    "numpy",
    "sympy",
    "typing-extensions",
    "packaging",
    "requests",
    "pillow",
    "h5py",
    "pywavelets",
    "scipy",
]
for name in startup:
    include(name)
initial = list(packages.values())
# Edited methods may import these packages. Stage them for on-demand loading.
for name in ["networkx", "fsspec", "jinja2", "setuptools", "matplotlib"]:
    include(name)


def download(pkg):
    path = runtime / pkg["file_name"]
    if pkg["name"] == "scipy":
        path = Path("node_modules/.cache") / path.name
        path.parent.mkdir(exist_ok=True)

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


# Keep the editor's source files and runtime code, omit upstream test datasets.
def runtime_archive(source, target):
    with ZipFile(source) as src, ZipFile(target, "w", ZIP_DEFLATED) as dst:
        for info in src.infolist():
            if "tests" in info.filename.split("/"):
                continue
            data = src.read(info)
            if info.filename.endswith(".dist-info/RECORD"):
                data = b"".join(
                    line
                    for line in data.splitlines(True)
                    if b"/tests/" not in line.split(b",", 1)[0]
                )
            dst.writestr(info, data)


runtime_archive(Path("tools/vendor/modules.zip"), assets / "torch/modules.zip")
scipy = packages["scipy"]
wheel = runtime / scipy["file_name"]
runtime_archive(Path("node_modules/.cache") / wheel.name, wheel)
scipy["sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
(runtime / "pyodide-lock.json").write_text(json.dumps(lock))

# File sizes count decoded assets, including cache hits, not network transfer bytes.
torch = json.loads((runtime / "torch.json").read_text())
resources = [p["file_name"] for p in initial] + [
    torch,
    "pyodide.asm.wasm",
    "pyodide.asm.mjs",
    "python_stdlib.zip",
]
manifest = dict(
    packages=startup,
    wheel=torch,
    sizes={file: (runtime / file).stat().st_size for file in resources},
)
(runtime / "startup.json").write_text(json.dumps(manifest))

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
