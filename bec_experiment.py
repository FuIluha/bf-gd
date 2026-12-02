"""Fixed-frame Monte Carlo experiments for the binary erasure channel."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ldpc_common.alist import Alist
from ldpc_py.bec_decoder import ERASURE, BecDecoder


def run_bec_experiment(config, *, config_path=None):
    """Run the configured epsilon grid and return the path of its results table."""
    experiment = config["experiment"]
    simulation = config["simulation"]
    epsilon_grid = np.asarray(simulation["epsilon"])
    if (
        epsilon_grid.ndim != 1
        or not epsilon_grid.size
        or epsilon_grid.dtype.kind not in "iuf"
        or not np.all((epsilon_grid >= 0) & (epsilon_grid <= 1))
    ):
        raise ValueError("simulation.epsilon must be a nonempty list of probabilities in [0, 1]")

    frames = simulation["frames"]
    if type(frames) is not int or frames < 1:
        raise ValueError("simulation.frames must be a positive integer")

    iterations = experiment.get("n_iterations", 50)
    if type(iterations) is not int or iterations < 0:
        raise ValueError("experiment.n_iterations must be a nonnegative integer")
    seed = simulation.get("seed", 1)
    if type(seed) is not int or seed < 0:
        raise ValueError("simulation.seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)

    parity_check = Path(experiment["pcm"])
    output = Path(simulation["output"])
    inputs = (parity_check,) if config_path is None else (parity_check, Path(config_path))
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("simulation.output must differ from the input files")
    matrix = Alist.read(parity_check)
    decoder = BecDecoder(matrix)
    bits_per_frame = matrix.shape[1]
    received = np.zeros(bits_per_frame, dtype=np.int8)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged_output = Path(staging) / output.name
        with staged_output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow((
                "epsilon", "bits_per_frame", "frames", "channel_erasures",
                "residual_erasures", "frames_with_residual_erasures",
                "residual_erasure_rate", "frame_erasure_rate",
            ))
            for epsilon in epsilon_grid:
                channel_erasures = residual_erasures = frames_with_erasures = 0
                for _ in range(frames):
                    # The all-zero codeword is valid for every binary parity-check matrix.
                    erased = rng.random(bits_per_frame) < epsilon
                    received.fill(0)
                    received[erased] = ERASURE
                    decoded = decoder.decode(received, max_iterations=iterations)
                    remaining = np.count_nonzero(decoded == ERASURE)
                    channel_erasures += np.count_nonzero(erased)
                    residual_erasures += remaining
                    frames_with_erasures += int(remaining > 0)
                writer.writerow((
                    float(epsilon), bits_per_frame, frames, channel_erasures,
                    residual_erasures, frames_with_erasures,
                    residual_erasures / (frames * bits_per_frame),
                    frames_with_erasures / frames,
                ))
        staged_output.replace(output)
    return output
