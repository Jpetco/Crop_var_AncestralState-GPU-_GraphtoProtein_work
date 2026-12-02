"""Regression checks for unwrapped FASTA lines at the bounded-read boundary."""

from io import BytesIO

import pytest

from est_sfs_accel.phylo_input import _fasta_lines


@pytest.mark.parametrize("length", [65534, 65535, 65536, 131071])
@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
def test_fasta_fragment_boundary(length, ending):
    line = b"A" * length + ending
    assert list(_fasta_lines(BytesIO(line))) == [(0, None, length, len(line))]


def test_embedded_cr_at_fragment_boundary_is_invalid():
    stream = BytesIO(b"A" * 65535 + b"\rA\n")
    with pytest.raises(ValueError, match="Invalid aligned DNA"):
        list(_fasta_lines(stream))
