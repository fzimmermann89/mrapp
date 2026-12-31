"""Stage pinned Pyodide packages and the offline Pyright filesystem for Vite."""

import __future__
import ast
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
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


def download(pkg, url=None):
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
        url = url or f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{path.name}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path, url], check=True)
        if not valid():
            raise ValueError(f"Unexpected checksum for {path.name}")


with ThreadPoolExecutor(5) as pool:
    list(pool.map(download, packages.values()))


# Pulseq trajectories are optional. Pyodide loads this wheel only for .seq inputs.
pulseq = dict(
    name="pypulseq",
    file_name="pypulseq-1.5.0.post1-py3-none-any.whl",
    sha256="235bd463530153db3fd00cd759315db87148c9c3cadb1dca1fc16347039fecdf",
    version="1.5.0.post1",
    depends=["matplotlib", "numpy", "scipy"],
    imports=["pypulseq"],
    install_dir="site",
    package_type="package",
)
download(
    pulseq,
    "https://files.pythonhosted.org/packages/5c/12/554c847fbffd9841e70c23d1736a610aba8208d575036d71f904b7ed005d/"
    + pulseq["file_name"],
)
lock["packages"]["pypulseq"] = pulseq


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

# The build host only needs the settings dataclasses. Defer annotations and
# omit MR2 imports here so building the UI does not require native PyTorch.
def catalog_module(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "mr2.data")
    ]
    module = ModuleType(path.stem)
    sys.modules[path.stem] = module
    code = compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, vars(module))
    return module


reconstruction = catalog_module(assets / "reconstruction.py")
catalog = [
    reconstruction.describe_module(reconstruction.validate(catalog_module(path)))
    for path in sorted(Path("methods").glob("*.py"))
]
Path("src/algorithms/catalog.json").write_text(json.dumps(catalog))
