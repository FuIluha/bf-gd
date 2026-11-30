from .bin_ldpc_bf import BinLdpcBfDecoder
from .bin_ldpc_gallager_a import BinLdpcGallagerADecoder
from .bin_ldpc_ms import BinLdpcMsDecoder
from .bin_ldpc_mgdbf import BinLdpcMgdbfDecoder
from .bin_ldpc_sigmoid1 import BinLdpcSigmoid1Decoder
from .bin_ldpc_pmgdbf import BinLdpcPmgdbfDecoder
from .bin_ldpc_epmgdbf import BinLdpcEpmgdbfDecoder
from .bin_ldpc_eafpmgdbf import BinLdpcEafpmgdbfDecoder
from .bin_ldpc_ftgdbf import BinLdpcFtgdbfDecoder
from .bin_ldpc_egdbf import BinLdpcEgdbfDecoder
from .cpp_bin_ldpc_egdbf import CppBinLdpcEgdbfDecoder
from .bin_ldpc_egdbf_v2 import BinLdpcEgdbfV2Decoder
from .cpp_bin_ldpc_egdbf_v2 import CppBinLdpcEgdbfV2Decoder
from .bin_ldpc_egdbf_v3 import BinLdpcEgdbfV3Decoder
from .cpp_bin_ldpc_egdbf_v3 import CppBinLdpcEgdbfV3Decoder
from .bin_ldpc_egdbf_v4 import BinLdpcEgdbfV4Decoder
from .cpp_bin_ldpc_egdbf_v4 import CppBinLdpcEgdbfV4Decoder
from .bin_ldpc_gdms import BinLdpcGdmsDecoder
from .bin_ldpc_mgdms import BinLdpcMgdmsDecoder
from .cpp_bin_ldpc_gdms import CppBinLdpcGdmsDecoder
from .bin_ldpc_tgdbf import BinLdpcTgdbfDecoder
from .cpp_bin_ldpc_mgdms import CppBinLdpcMgdmsDecoder
from .bin_ldpc_gf import BinLdpcGfDecoder
from .cpp_bin_ldpc_gf import CppBinLdpcGfDecoder

_DECODER_TYPES = {
    "bit-flipping": BinLdpcBfDecoder,
    "gallager a": BinLdpcGallagerADecoder,
    "min-sum": BinLdpcMsDecoder,
    "multi gradient descent bit-flipping": BinLdpcMgdbfDecoder,
    "sigmoid1 probabilistic momentum gradient descent bit-flipping": BinLdpcSigmoid1Decoder,
    "probabilistic momentum gradient descent bit-flipping": BinLdpcPmgdbfDecoder,
    "erasure probabilistic momentum gradient descent bit-flipping": BinLdpcEpmgdbfDecoder,
    "erasure add probabilistic momentum gradient descent bit-flipping": BinLdpcEafpmgdbfDecoder,
    "fixed threshold gradient descent bit-flipping": BinLdpcFtgdbfDecoder,
    "edge-wise gradient descent bit-flipping": BinLdpcEgdbfDecoder,
    "cpp edge-wise gradient descent bit-flipping": CppBinLdpcEgdbfDecoder,
    "edge-wise gradient descent bit-flipping v2": BinLdpcEgdbfV2Decoder,
    "cpp edge-wise gradient descent bit-flipping v2": CppBinLdpcEgdbfV2Decoder,
    "edge-wise gradient descent bit-flipping v3": BinLdpcEgdbfV3Decoder,
    "cpp edge-wise gradient descent bit-flipping v3": CppBinLdpcEgdbfV3Decoder,
    "edge-wise gradient descent bit-flipping v4": BinLdpcEgdbfV4Decoder,
    "cpp edge-wise gradient descent bit-flipping v4": CppBinLdpcEgdbfV4Decoder,
    "gradient descent min-sum": BinLdpcGdmsDecoder,
    "momentum gradient descent min-sum": BinLdpcMgdmsDecoder,
    "cpp momentum gradient descent min-sum": CppBinLdpcMgdmsDecoder,
    "soft gradient descent bit-flipping": BinLdpcGdmsDecoder,
    "cpp gradient descent min-sum": CppBinLdpcGdmsDecoder,
    "cpp soft gradient descent bit-flipping": CppBinLdpcGdmsDecoder,
    "test gradient descent bit-flipping": BinLdpcTgdbfDecoder,
    "gf": BinLdpcGfDecoder,
    "cpp gf": CppBinLdpcGfDecoder,
}

def create_decoder(algorithm, alist_filename, **kwargs):
    try:
        decoder_type = _DECODER_TYPES[algorithm]
    except KeyError as exc:
        supported = ", ".join(_DECODER_TYPES.keys())
        raise ValueError(
            f"Unknown algorithm {algorithm!r}. "
            f"Supported algorithms: {supported}"
        ) from exc

    return decoder_type(alist_filename, **kwargs)
