"""Synthetic throughput probe. No validation/test data or exported weights."""

import time

import torch

from .model import UNet, loss


def probe():
    # Warm up graph compilation before measuring steady-state training.
    torch.set_num_threads(3)
    for n, w, b in [(256, 32, 8), (128, 16, 16), (96, 16, 32), (96, 8, 32), (80, 16, 32)]:
        model = UNet(w).to("mps", memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=True)
        x = torch.rand(b, 1, n, n, device="mps")
        for i in range(14):
            if i == 4:
                torch.mps.synchronize()
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss(model(x), x, 0.5).backward()
            opt.step()
        torch.mps.synchronize()
        dt = (time.perf_counter() - start) / 10
        print(n, w, b, round(dt, 4), "s/step", round(2700 * dt / b, 2), "s/epoch", flush=True)


if __name__ == "__main__":
    probe()
