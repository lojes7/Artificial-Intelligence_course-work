"""Create a portable source and results ZIP, without private or raw data."""

import zipfile

from .common import RESULT, ROOT, RUN, SPLIT, WEIGHT
from .verify import verify


LAUNCHERS = ["启动演示.command", "启动演示.bat"]


def sources():
    """Return the portable file list without running verification or writing a ZIP."""
    launchers = [name for name in LAUNCHERS if (ROOT / name).is_file()]
    if not launchers:
        raise FileNotFoundError("缺少启动脚本: " + " / ".join(LAUNCHERS))
    extras = [name for name in ["README.md", "requirements.txt", "Makefile", *launchers]
              if (ROOT / name).is_file()]
    files = [(ROOT / name, name) for name in extras]
    for folder, prefix in [
        (ROOT / "src", "src"),
        (ROOT / "configs", "configs"),
        (ROOT / "tests", "tests"),
        (ROOT / "web", "web"),
        (SPLIT, "data/splits"),
        (WEIGHT, "weights"),
        (RUN, "runs"),
        (RESULT, "results"),
    ]:
        for path in sorted(folder.rglob("*")):
            parts = path.relative_to(folder).parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts):
                continue
            # Only known training outputs are allowed. 'predict' can contain user uploads.
            if prefix == "runs" and (
                len(parts) != 3
                or parts[0] not in list("ABCDE")
                or parts[1] not in ["F0", "F1", "F2", "F3", "F4"]
                or path.suffix not in (".json", ".csv", ".png")
            ):
                continue
            if path.is_file() and path.suffix in (
                ".py",
                ".yaml",
                ".js",
                ".html",
                ".svg",
                ".css",
                ".csv",
                ".json",
                ".pt",
                ".png",
                ".npz",
            ):
                files.append((path, "/".join((prefix, *parts))))
    return files


def package():
    verify()
    files = sources()
    dest = ROOT / "dist/FLAIR-Lab.zip"
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, "FLAIR-Lab/" + name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
    print(len(files), "files,", dest.stat().st_size, "bytes", dest)


if __name__ == "__main__":
    package()
