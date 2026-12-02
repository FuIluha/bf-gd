# LDPC simulator for AWGN and BEC

## AWGN usage
This module utilizes a parallel simulator submodule. To run the experiment, specify the `experiment` section in the experiment JSON file.
Required parameters are:
- `src_dir` source dir containing code description
- `code` JSON filename specifying code
- `modulation` in text format. In accordance with simulation submodue implementations, supported values are `BPSK `, `QPSK`, `PAM-4`, and `QAM-16`.
- `algorithm` is the decoding algorithm. Supported values are registered in `ldpc_py/decoder_factory.py`.
- `llr_scale` is applicable to the min-sum decoding algorithms.
- `n_iterations` is the number of decoding iterations

For Gallager A, set `type` to `BinaryLdpcCodec` and `algorithm` to `gallager a`
in `experiment.codec`. The decoder uses the sign of the channel LLR and needs
no `decoder_params`. A zero LLR, including a punctured position, is initialized
as bit 0, following the hard-decision convention used by bit-flipping.

Run the Gallager A experiment locally from the repository root.

```console
python3 ldpc_5g.py --k 120 --rate 0.2 --BG 2
python3 main.py -c experiments/experiment_gallager_a.json --no-run-plots
```

For the erasure-add probabilistic momentum gradient descent bit-flipping decoder,
use the algorithm name `erasure add probabilistic momentum gradient descent
bit-flipping`. Its decoder parameters are:

- `delta` defines the energy interval for ordinary bit flipping.
- `delta_e` defines the upper energy interval for introducing new erasures. It
	must be greater than `delta` to create a non-empty erasure interval.
- `alpha` weights the channel LLR contribution in the energy function.
- `p` is the probability of applying a selected flip or erasure update.
- `rho` and `L` define the momentum/history penalty; `len(rho)` must equal `L`.
- `zeros_in_init` controls initialization. When `false`, the initial hard
	decision uses only `-1` and `+1`. When `true`, LLR values between `-0.5` and
	`0.5` are initialized as erasures (`0`).

During each iteration, existing erasures are processed first. A bit is restored
from a degree-one check when possible. Otherwise, checks containing exactly one
erasure provide votes, and the majority value is used. If no value can be
determined, the bit is restored to its value at the beginning of the iteration.
Then ordinary candidates are flipped and a separate energy interval introduces
new erasures. New erasures are kept for the next iteration. Any erasures that
remain after the final iteration are replaced with their values from the start
of that final iteration before being written to `llr_out`.

The JSON file specifying code contains the following parameters:
- `pcm` is a parity check matrix (alist format)
- `generator` is a text file containing the generator matrix (in space-separated format, see `numpy.savetxt`). If the generator matrix is not specified, then simulations will use zero-codewords 
- `punc_idx` a list of punctured indices in the string format, like `0:15`. If this parameter is absent, no puncturing is assumed.
- `inf_bits` specifies indices of information bits. If this parameter is missing, then the output bit error rate will be evaluated using a whole codeword.

See [example.sh](example.sh) for more details.

## Binary erasure channel (BEC)

Run a BEC experiment from the repository root:

```console
python3 ldpc_qc_matrix.py -c ldpc_savin_4_8_12_24.txt --Zc 54
python3 main.py -c experiments/experiment_bec.json
```

The [BEC configuration](experiments/experiment_bec.json) specifies a binary
ALIST matrix, the iteration limit, an epsilon grid, the number of frames per
point, a seed, and the output path. Each frame transmits the all-zero codeword
without puncturing. The channel independently erases each bit with probability
`epsilon`. Flooding belief propagation uses the same iteration convention as
the BEC decoder in `ldpc-density-evolution`.

The experiment writes a tab-separated table to `data/bec_savin.txt`. Use
`residual_erasure_rate` to compare with density evolution. It counts unresolved
bits among all transmitted bits. The expected BER with an independent fair
guess for each unresolved bit is half that rate. `frame_erasure_rate` is the
fraction of frames with at least one unresolved bit. BEC runs use a fixed
number of frames per point and write the table directly.

## Interactive decision-energy explorer

The standalone Dash application in
[`visualisation/error_by_energy_visualisation`](visualisation/error_by_energy_visualisation)
provides reproducible, step-by-step FTGDBF and PMGDBF inspection. It displays
decision-energy distributions, BER/FER, immutable state and parameter history,
and supports session/export/comparison workflows. See the module
[`README.md`](visualisation/error_by_energy_visualisation/README.md) for local
and server launch commands.

Example EAFPMGDBF configuration:

```json
"algorithm": "erasure add probabilistic momentum gradient descent bit-flipping",
"decoder_params": {
	"delta": 1.0,
	"delta_e": 1.3,
	"alpha": 1.7,
	"p": 0.9,
	"zeros_in_init": false,
	"rho": [2, 2, 2, 2, 2, 1, 1],
	"L": 7
}
```

## One-command Slurm run with a standalone dashboard

Run the launcher directly on the login server (do not prefix it with `sbatch`):

```console
./run.sh experiments/experiment_pmgdbf.json
```

It starts or reuses the dashboard on port 8888 and submits the simulation to
Slurm. The command prints the fixed dashboard URL to open from the institute's
local network. The dashboard reads results from the shared `data` directory and
continues running when the Slurm job finishes.

The experiment JSON is a positional argument. To select another config or port:

```console
DASHBOARD_PORT=8890 ./run.sh experiments/experiment.json
```

## EPMGDBF hyperparameter search

Search the scalar EPMGDBF parameters at SNR 0.5 dB:

```console
python3 -m tuning.tune_epmgdbf
```

Every time a better set is found, it is printed and saved to `params.txt` in
the repository root. By default, every parameter set is evaluated at SNR 0.5
dB until 10 frame errors are collected. The upper limit is 10,000,000 frames.
All candidates use the same random seeds. Use `--max-errors`, `--trials`,
`--workers`, and the parameter-list options shown by `--help` to control the
search. For example, a quick smoke test is:

```console
python3 -m tuning.tune_epmgdbf --trials 10 --workers 1 --max-configs 1
```

Submit the full search to Slurm with 64 CPUs:

```console
sbatch tuning/tune_epmgdbf.sh
```

Additional search arguments are forwarded to Python, for example:

```console
sbatch tuning/tune_epmgdbf.sh --trials 10000 --max-configs 10
```

## Tools
### 5G LDPC constructor
See [ldpc_5g.py](ldpc_5g.py) script.

## Limitations
This software was tested on Ubuntu Linux and MacOS
