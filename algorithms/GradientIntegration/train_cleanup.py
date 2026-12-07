"""Compatibility entry point; prefer algorithms.GradientIntegration.train."""

from .train import main, run

if __name__ == "__main__":
    main()
