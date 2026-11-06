"""A stand-in two-head model so the bench harness can run before we have a real one.

Run as ``python -m oh_deer.bench.dummy OUT_DIR`` to write ``dummy.pt`` (TorchScript),
``dummy.onnx`` and ``models.json`` describing them. The bench runs this in a subprocess so the
parent process never imports torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import torch
from torch import nn


class DummyDeerNet(nn.Module):
    """Plain conv net with an antlers head and an age head (2 logits each)."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 256, 512)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for out_ch in widths:
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.antlers = nn.Linear(in_ch, 2)
        self.age = nn.Linear(in_ch, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.pool(self.features(x)).flatten(1)
        return self.antlers(z), self.age(z)


def export(out_dir: Path, input_size: int = 448) -> dict:
    """Write TorchScript and ONNX copies of a randomly initialised DummyDeerNet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = DummyDeerNet().eval()
    example = torch.randn(1, 3, input_size, input_size)

    pt_path = out_dir / "dummy.pt"
    with torch.inference_mode():
        torch.jit.trace(model, example).save(str(pt_path))

    onnx_path = out_dir / "dummy.onnx"
    names = {"input_names": ["image"], "output_names": ["antlers", "age"]}
    try:
        # The legacy exporter takes under a second here; the dynamo one takes ~10 s, which
        # would eat most of the smoke test's 30 s budget. Fall back once legacy is removed.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (example,), str(onnx_path), dynamo=False, opset_version=18,
                              dynamic_axes={"image": {0: "batch"}}, **names)
    except Exception:
        batch = torch.export.Dim("batch", min=1, max=1024)
        torch.onnx.export(model, (example,), str(onnx_path), dynamo=True, verbose=False,
                          dynamic_shapes={"x": {0: batch}}, external_data=False, **names)
    info = {
        "torch_model": str(pt_path),
        "onnx_model": str(onnx_path),
        "params": sum(p.numel() for p in model.parameters()),
        "input_size": input_size,
    }
    # A file, not stdout: the ONNX exporter prints progress to stdout.
    (out_dir / "models.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--input-size", type=int, default=448)
    args = parser.parse_args(argv)
    export(args.out_dir, args.input_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
