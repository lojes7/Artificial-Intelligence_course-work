"""Command line: prepare, train, validate, freeze, evaluate, export, verify, doctor, package, predict and serve."""

import argparse
import sys
from pathlib import Path

from .common import RUN, config


def main():
    parser = argparse.ArgumentParser(prog="python -m src", description=__doc__)
    parser.add_argument("--config")
    commands = parser.add_subparsers(dest="job", required=True)
    for job in (
        "prepare", "validate", "freeze", "evaluate", "export",
        "verify", "doctor", "package",
    ):
        commands.add_parser(job)
    train = commands.add_parser("train")
    train.add_argument("--group", choices=["all", *"ABCDE"], default="all")
    train.add_argument("--fold", type=int, choices=range(5), default=0)
    train.add_argument("--debug", action="store_true")
    train.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    predict = commands.add_parser("predict")
    predict.add_argument("image", type=Path)
    # Keep existing CLI invocations bound to the first-round release.
    predict.add_argument("--model", choices=["original", "R2"], default="original")
    predict.add_argument("--output", type=Path, default=RUN / "prediction")
    predict.add_argument("--kind", choices=["auto", "flair", "kaggle"], default="auto")
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    c = config(args.config)
    if args.job == "prepare":
        from .data import prepare

        prepare(c)
    elif args.job == "train":
        from .train import train as fit

        if args.debug and (args.group != "C" or args.fold):
            parser.error("Debug with --group C --fold 0")
        fit(c, args.group, args.fold, args.device, args.debug)
    elif args.job == "export":
        from .export import export

        export()
    elif args.job == "predict":
        import torch

        from .inference import Predictor

        torch.set_num_threads(3)
        model = Predictor.published(round2=args.model == "R2")
        meta, images = model.single(args.image.read_bytes(), args.kind)
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in images.items():
            (args.output / (name + ".png")).write_bytes(data)
        print(meta)
    elif args.job == "serve":
        import uvicorn

        from .api import app_factory

        uvicorn.run(app_factory(), host="127.0.0.1", port=args.port, access_log=False)
    elif args.job == "verify":
        from .verify import verify

        verify()
    elif args.job == "doctor":
        from .doctor import doctor

        raise SystemExit(doctor())
    elif args.job == "package":
        from .package import package

        package()
    else:
        from . import study

        getattr(study, args.job)(c)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        print(f"无法继续：{error}", file=sys.stderr)
        print("可先运行 python -m src doctor 查看当前就绪项。", file=sys.stderr)
        raise SystemExit(1) from error
