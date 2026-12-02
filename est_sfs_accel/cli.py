"""Population count-file and aligned-FASTA entry points."""

import argparse
import sys

from . import __version__, phylo, population


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fastestsfs", description=__doc__)
    parser.add_argument("--version", action="version", version=f"FastESTSFS Mini {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    population.add_parser(commands)
    phylo.add_parser(commands)
    args = parser.parse_args(argv)
    try:
        runner = population.run if args.command == "infer" else phylo.run
        runner(args)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        print(f"fastestsfs: {exc}", file=sys.stderr)
        return 1
    return 0
