"""Run the diagnostic separately before starting the nine configured runs."""

from .common import config
from .train import train

if __name__ == "__main__":
    train(config(), "C", device="mps", debug=True)
    train(config(), device="mps")
