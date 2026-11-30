"""Gallager A hard-decision decoding with flooding updates."""

import numpy as np

from .bin_ldpc import BinLdpcDecoderBase


class BinLdpcGallagerADecoder(BinLdpcDecoderBase):
    def __init__(self, alist_filename, *, is_azcw=False, **kwargs):
        super().__init__(alist_filename, **kwargs)
        self.is_azcw = is_azcw
        self.edge_cn, self.edge_vn = np.nonzero(self.pcm)
        self.variable_degrees = np.bincount(
            self.edge_vn, minlength=self.block_length
        )
        self.other_degrees = self.variable_degrees[self.edge_vn] - 1

    @staticmethod
    def _update_bits(channel_bits, disagreements, degrees):
        """Flip the channel bit on nonempty, unanimous disagreement."""
        return channel_bits ^ ((degrees > 0) & (disagreements == degrees))

    def _converged(self, bits):
        if self.is_azcw:
            # The simulator assumes zero BER on early exit in AZCW mode.
            return not np.any(bits)
        return not np.any(self.syndrome(bits))

    def decode(self, llr_in, llr_out, rng=None):
        channel_bits = llr_in < 0
        decoded_bits = channel_bits
        edge_channel_bits = channel_bits[self.edge_vn]
        vn_to_cn = edge_channel_bits

        for iteration in range(self.n_iterations):
            if self._converged(decoded_bits):
                break

            # Each check sends the XOR of all bits except the recipient's.
            check_ones = np.bincount(self.edge_cn[vn_to_cn], minlength=self.n_checks)
            check_parity = (check_ones % 2).astype(bool)
            cn_to_vn = check_parity[self.edge_cn] ^ vn_to_cn

            disagrees = cn_to_vn ^ edge_channel_bits
            disagreements = np.bincount(
                self.edge_vn[disagrees], minlength=self.block_length
            )
            decoded_bits = self._update_bits(
                channel_bits, disagreements, self.variable_degrees
            )

            # Outgoing variable messages exclude the check receiving them.
            other_disagreements = disagreements[self.edge_vn] - disagrees
            vn_to_cn = self._update_bits(
                edge_channel_bits, other_disagreements, self.other_degrees
            )
        else:
            iteration = self.n_iterations

        llr_out[:] = 1.0 - 2.0 * decoded_bits
        return iteration
