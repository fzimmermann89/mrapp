"""Write the original complex result and export a standalone reconstruction."""

import ast
import base64
import inspect
import tempfile
from pathlib import Path

import numpy as np
import reconstruction


def export_image(image, format):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"result.{format}"
        if format == "h5":
            image.save_as_mr2(path)
        elif format == "npy":
            np.save(path, image.data.detach().cpu().numpy())
        elif format == "nii":
            image.to_nifti(path)
        else:
            raise ValueError(f"Unknown export format {format}")
        return path.read_bytes()


def script(source, params, filenames, assets):
    """Inline the method's local imports and include the actual settings used."""
    tree = ast.parse(source)
    parts = [
        '''"""Put the input files beside this script and run it with Python 3.12+.
Requires PyTorch and MRtwo (MR2 revision f33a75c7) with the selected method's dependencies.
"""
from dataclasses import dataclass, field
from pathlib import Path
import torch
from mr2.data import IData, KData'''
    ]
    helpers = [
        reconstruction.setting,
        reconstruction.ReconstructionParams,
        reconstruction.read_measurement,
        reconstruction.prepare,
        reconstruction.solve,
    ]
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if "initial_image" in names:
        helpers.append(reconstruction.initial_image)
    parts.extend(inspect.getsource(helper).strip() for helper in helpers)
    lines = source.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "__future__":
            parts.insert(0, ast.unparse(node))
        elif node.module == "modl":
            import modl

            parts.append(inspect.getsource(modl))
        elif node.module != "reconstruction":
            continue
        aliases = [f"{item.asname} = {item.name}" for item in node.names if item.asname]
        replacement = "; ".join(aliases) or ("pass" if node.col_offset else "")
        lines[node.lineno - 1] = " " * node.col_offset + replacement
        for line in range(node.lineno, node.end_lineno):
            lines[line] = ""
    parts.append("\n".join(lines).strip())
    settings = "\n".join(
        f"        {key}={value!r},"
        for key, value in params.items()
        if key != "algorithm"
    )
    inputs = ",\n".join(
        f"        {key}=directory / {name!r}" for key, name in filenames.items()
    )
    run = "    image = run(kdata, settings)"
    if assets:
        data = {
            name: base64.b64encode(Path(name).read_bytes()).decode() for name in assets
        }
        parts.append(f"ASSETS = {data!r}")
        run = """    import base64
    from contextlib import chdir
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder, chdir(folder):
        for filename, encoded in ASSETS.items():
            Path(filename).write_bytes(base64.b64decode(encoded))
        image = run(kdata, settings)"""
    parts.append(f"""@torch.no_grad()
def main():
    directory = Path(__file__).resolve().parent
    output = directory / "reconstruction.h5"
    if output.exists():
        raise FileExistsError(output)
    settings = Params(
{settings}
    )
    if settings.device == "gpu" and not torch.cuda.is_available():
        from dataclasses import replace
        settings = replace(settings, device="cpu")
    kdata = read_measurement(
{inputs},
        trajectory=settings.trajectory_calculator,
    )
{run}
    image.cpu().save_as_mr2(output)


if __name__ == "__main__":
    main()""")
    text = "\n\n\n".join(parts) + "\n"
    compile(text, "reconstruct.py", "exec")
    return text.encode()
