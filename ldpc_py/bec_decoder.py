"""Flooding belief propagation for the binary erasure channel."""

import numpy as np


ERASURE = -1


class BecDecoder:
    """Decode binary words with erasures using a binary parity-check matrix."""

    def __init__(self, parity_check):
        matrix = np.asarray(parity_check)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("Parity-check matrix must be a nonempty two-dimensional array")
        if matrix.dtype.kind not in "biuf" or not np.all((matrix == 0) | (matrix == 1)):
            raise ValueError("Parity-check matrix must contain only 0 and 1")
        self._num_checks, self._num_bits = matrix.shape
        self._edge_checks, self._edge_bits = matrix.nonzero()

    def decode(self, received, max_iterations=50):
        """Return the decoded word, leaving any unresolved positions as -1."""
        channel = np.asarray(received)
        if (
            channel.shape != (self._num_bits,)
            or channel.dtype.kind not in "biuf"
            or not np.isin(channel, [ERASURE, 0, 1]).all()
        ):
            raise ValueError("Received word must contain one value (0, 1, or -1) per bit")
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, (int, np.integer))
            or max_iterations < 0
        ):
            raise ValueError("max_iterations must be a nonnegative integer")

        channel = channel.astype(np.int8)
        decoded = channel.copy()
        bit_to_check = channel[self._edge_bits]
        for _ in range(max_iterations):
            check_to_bit = self._check_messages(bit_to_check)
            decoded, known_count = self._bit_decisions(channel, check_to_bit)
            if np.all(decoded != ERASURE):
                break

            # An outgoing message excludes the recipient's incoming message.
            other_known = known_count[self._edge_bits] - (check_to_bit != ERASURE)
            next_bit_to_check = np.where(other_known > 0, decoded[self._edge_bits], ERASURE)
            if np.array_equal(next_bit_to_check, bit_to_check):
                break
            bit_to_check = next_bit_to_check

        missing, parity = self._check_inputs(decoded[self._edge_bits])
        if np.any((missing == 0) & (parity != 0)):
            raise ValueError("Known bits violate a parity check")
        return decoded

    def _check_inputs(self, messages):
        missing = np.bincount(self._edge_checks[messages == ERASURE], minlength=self._num_checks)
        ones = np.bincount(self._edge_checks[messages == 1], minlength=self._num_checks)
        return missing, ones % 2

    def _check_messages(self, bit_to_check):
        missing, parity = self._check_inputs(bit_to_check)
        # A check can supply the XOR of the other bits when all of them are known.
        other_missing = missing[self._edge_checks] - (bit_to_check == ERASURE)
        other_parity = parity[self._edge_checks] ^ (bit_to_check == 1)
        return np.where(other_missing == 0, other_parity, ERASURE)

    def _bit_decisions(self, channel, check_to_bit):
        zeros = np.bincount(self._edge_bits[check_to_bit == 0], minlength=self._num_bits)
        ones = np.bincount(self._edge_bits[check_to_bit == 1], minlength=self._num_bits)
        zeros += channel == 0
        ones += channel == 1
        if np.any((zeros > 0) & (ones > 0)):
            raise ValueError("Conflicting values for the same bit")

        decoded = np.full(self._num_bits, ERASURE, dtype=np.int8)
        decoded[zeros > 0] = 0
        decoded[ones > 0] = 1
        return decoded, zeros + ones
