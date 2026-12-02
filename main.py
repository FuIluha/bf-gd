"""
Main function
"""
# Numpy is required for single_run function only
import numpy as np

from lbc_encoder.lbc_encoder import lib_compile as lbc_compile
from ldpc_soft_py.bin_ldpc_soft import lib_compile as ldpc_compile
from ldpc_py.cpp_bin_ldpc_gdms import lib_compile as gdms_compile
from ldpc_py.cpp_bin_ldpc_egdbf import lib_compile as egdbf_compile
from ldpc_py.cpp_bin_ldpc_gf import lib_compile as gf_compile
from simulator_awgn_python.channel import lib_compile as chan_compile
from ldpc_experiment import LdpcExperimentInstance, LdpcExperimentSettings, LdpcDataEntry
from simulator_awgn_python.tools import load_json

def compile_all():
    """
    Compile all libraries involved
    """
    chan_compile()
    ldpc_compile()  # LDPC codec
    gdms_compile()  # C++ gradient-descent min-sum decoder
    egdbf_compile()  # C++ edge-wise gradient descent bit-flipping decoder
    gf_compile()  # C++ gradient flow decoder
    lbc_compile()  # Low-complexity encoder


def single_run(config_filename='experiment.json', snr_db=-8.0):
    """
    This function instantiates the experiment and performs a single test.
    When creating a new experiment, check that this run is succesful
    """
    # Works only with single experiment (do not specify lists of parameters)
    config = load_json(config_filename)
    # Create experiment settings
    exp_settings = LdpcExperimentSettings(**config['experiment'])
    # Create experiment instance
    exp_instance = LdpcExperimentInstance(exp_settings)
    # Perform single run and print the output
    data = exp_instance.run(snr_db, np.random.default_rng(seed=1))
    print(data)


def main():
    from simulator_awgn_python.simulator import cmdline_argparser, run_all_experiments

    args = cmdline_argparser()
    config = load_json(args.config)
    channel = config.get('channel', 'awgn')
    if channel == 'bec':
        from bec_experiment import run_bec_experiment

        try:
            output = run_bec_experiment(config, config_path=args.config)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise SystemExit(f'BEC experiment failed: {exc}') from exc
        print(f'BEC results: {output}')
        return
    if channel != 'awgn':
        raise SystemExit(f'Unsupported channel: {channel!r}')

    compile_all()
    run_all_experiments(LdpcExperimentSettings, LdpcExperimentInstance, LdpcDataEntry, args=args)


if __name__ == '__main__':
    main()
