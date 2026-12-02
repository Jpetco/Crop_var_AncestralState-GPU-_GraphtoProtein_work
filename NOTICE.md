# Attribution and redistribution

FastESTSFS Mini inherits its population statistical driver, optimizer and substitution routines from Peter D. Keightley's EST-SFS 2.04. Peter D. Keightley and Benjamin C. Jackson described the method in *Genetics* 209, 897–906 (2018). [Publication](https://doi.org/10.1534/genetics.118.301120)

The unmodified upstream archive appears in `reference/est-sfs-release-2.04.tar.gz`. Its manual grants the GNU General Public License without a numbered version. The build combines the checksum-pinned source with FastESTSFS contributors' adaptation and the accelerated fitter. FastESTSFS offers its code under GPL version 3 or later. [Original release](https://sourceforge.net/projects/est-usfs/) · [License](LICENSE) · [Complete GPLv3](COPYING)

Jacob Pacheco authored `VCF_to_ESTSFS.py` and `ESTSFS_to_ancestral.py` in MorrellLAB/File_Conversions. Those scripts supplied conversion conventions for the full FastESTSFS release. Mini accepts prepared files. [Historical conversion sources at the audited commit](https://github.com/MorrellLAB/File_Conversions/tree/829efbf1d73f41e1483aa7fdce5ceb7c62ac1e6c)

The fixed-tree mode implements Felsenstein pruning and four-state marginal reconstruction conditional on a supplied tree and nucleotide model. FastESTSFS engineering contributions are the compact shared CPU/CUDA traversal, numerical safeguards, exact repeat reuse, and prepared-input storage workflow. IQ-TREE supplied independent numerical controls. [Methods and sources](METHODS.md) · [Bibliography](REFERENCES.bib)
