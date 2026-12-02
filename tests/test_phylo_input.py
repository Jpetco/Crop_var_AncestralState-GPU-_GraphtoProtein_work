"""Coordinate, topology, missingness and memory tests at the inference input boundary."""

import tracemalloc

import numpy as np
import pysam
import pytest

pytest.importorskip("Bio")
from est_sfs_accel.phylo_input import iter_tiles, open_alignment, read_tree


def save(path, text):
    path.write_text(text)
    return path


def test_tree_sibling_order_labels_and_dates(tmp_path):
    path = tmp_path / "tree.nwk"
    a = read_tree(save(path, "[&R] ((A:1,'O''Brien':.5):0,C:2)Root;"))
    b = read_tree(save(path, "(C:2,('O''Brien':.5,A:1):0)Root;"))
    assert a == b
    assert tuple(a.ids[i] for i in a.tips) == ("A", "C", "O'Brien")
    chain = list(a.ancestors(a.index["A"]))
    assert len(chain) == 3 and a.ids[chain[-1]] == "Root" and a.parent[0] == -1
    ages = save(tmp_path / "ages", "node\tage\tunit\nA\t0\tMa\nRoot\t4\tMa\n")
    dated = read_tree(path, ages)
    assert dated.age[chain[0]] == 0 and dated.age[chain[1]] is None and dated.age_unit == "Ma"
    with pytest.raises(ValueError, match="older"):
        read_tree(path, save(ages, "node\tage\nRoot\t0\nA\t1\n"))
    with pytest.raises(ValueError, match="same unit"):
        read_tree(path, save(ages, "node\tage\tunit\nRoot\t100\tMa\nA\t1\tKa\n"))


@pytest.mark.parametrize("nwk", ["(A,A:1)R;", "(A:1,A:2)R;", "(A:-1,B:0)R;",
                                  "(A:1,B:nan);", "(A:1,B:0)R", "(,A:0);",
                                  "(A:1..5,B:1);", "(A B:2,C:0);", "[&U](A:1,B:2,C:1);", "(A:1,B:2);(C:1,D:2);"])
def test_invalid_tree_rejected(tmp_path, nwk):
    with pytest.raises(ValueError):
        read_tree(save(tmp_path / "tree", nwk))


def test_deep_tree(tmp_path):
    last = "A:0"
    for i in range(1400):
        last = f"({last},t{i}:0):0"
    tree = read_tree(save(tmp_path / "tree", last + ";"))
    assert len(tree.tips) == 1401
    assert len(list(tree.ancestors(tree.index["A"]))) == 1401


def test_numeric_internal_id_and_zero_length(tmp_path):
    tree = read_tree(save(tmp_path / "tree", "(('A B':0,X:.1)001:0,C:1)Root;"))
    assert tree.length[tree.index["001"]] == 0
    assert tree.ids[tree.parent[tree.index["A B"]]] == "001"


@pytest.mark.parametrize("compress", [False, True])
def test_indexed_fasta_iupac_and_every_column(tmp_path, compress):
    tree = read_tree(save(tmp_path / "tree.nwk", "(A:0,B:0,C:0);"))
    source = save(tmp_path / "a.fa", ">B\nACGTRySWKMBDHVN-?\n>A description\nATTTAGG-GTNNCAAT?\n")
    if compress:
        path = tmp_path / "a.fa.gz"
        pysam.tabix_compress(str(source), str(path))
    else:
        path = source
    pysam.faidx(str(path))
    with open_alignment(path, tree) as (indexed, width):
        tiles = list(iter_tiles(indexed, width, ["A", "B", "C"], 5))
    assert [tile[0] for tile in tiles] == [0, 5, 10, 15]
    codes = np.concatenate([tile[1] for tile in tiles])
    assert codes[:, 1].tobytes() == b"ACGTRySWKMBDHVN-?"
    assert codes[:, 2].tobytes() == b"?" * 17
    masks = np.concatenate([tile[2] for tile in tiles])
    assert masks[:, 1].tolist() == [1, 2, 4, 8, 5, 10, 6, 9, 12, 3, 14, 13, 11, 7, 15, 0, 0]


@pytest.mark.parametrize("data", [">A\nACG\n>A\nAGC\n", ">A\nACG\n>B\nAG\n",
                                  ">A\nACG\n>B\nAC.\n", ">outside\nAC\n"])
def test_malformed_indexed_fasta_is_rejected(tmp_path, data):
    tree = read_tree(save(tmp_path / "tree", "(A:0,B:0);"))
    path = save(tmp_path / "bad.fa", data)
    pysam.faidx(str(path))
    with pytest.raises(ValueError):
        with open_alignment(path, tree) as (indexed, width):
            list(iter_tiles(indexed, width, ["A", "B"], 1))


def test_wrong_fai_offset_is_rejected(tmp_path):
    tree = read_tree(save(tmp_path / "tree", "(A:0,B:0);"))
    path = save(tmp_path / "indexed.fa", ">A\nAC\n>B\nGT\n")
    pysam.faidx(str(path))
    index = path.with_suffix(".fa.fai")
    entry = index.read_text().splitlines()
    fields = entry[0].split("\t")
    fields[2] = str(int(fields[2]) + 1)
    entry[0] = "\t".join(fields)
    index.write_text("\n".join(entry) + "\n")
    with pytest.raises(ValueError, match="index"):
        with open_alignment(path, tree):
            pass


def test_wrong_bgzf_block_offset_is_rejected(tmp_path):
    tree = read_tree(save(tmp_path / "tree", "(A:0,B:0);"))
    source = save(tmp_path / "aligned.fa", ">A\n" + "ACGT" * 20_000 + "\n>B\n" + "CGTA" * 20_000 + "\n")
    path = tmp_path / "aligned.fa.gz"
    pysam.tabix_compress(str(source), str(path))
    pysam.faidx(str(path))
    index = path.with_suffix(".gz.gzi")
    data = bytearray(index.read_bytes())
    assert len(data) > 8
    with open_alignment(path, tree) as (indexed, length):
        assert length == 80_000 and indexed.fetch("A", 65_280, 65_284) == "ACGT"
    data[8] ^= 1  # Mutate the first compressed offset to a different byte.
    index.write_bytes(data)
    with pytest.raises(ValueError, match="BGZF|index"):
        with open_alignment(path, tree):
            pass


def test_indexed_fasta_disk_slices_bound_memory(tmp_path):
    # One 1 MiB unwrapped line per tip. Only a 512-column tile is requested.
    tips = [f"T{i}" for i in range(16)]
    tree = read_tree(save(tmp_path / "tree", "(" + ",".join(t + ":1" for t in tips) + ");"))
    path = tmp_path / "long.fa"
    size = 2**20
    with path.open("wb") as out:
        for tip in tips:
            out.write(f">{tip}\n".encode())
            out.write(b"A" * size + b"\n")
    pysam.faidx(str(path))
    tracemalloc.start()
    try:
        with open_alignment(path, tree) as (indexed, width):
            start, codes, masks = next(iter_tiles(indexed, width, tips, 512))
        assert start == 0 and codes.shape == masks.shape == (512, 16)
        assert width == size and masks[0].tolist() == [1] * len(tips)
        assert tracemalloc.get_traced_memory()[1] < 12 * 2**20
    finally:
        tracemalloc.stop()


