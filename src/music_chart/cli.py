"""Small CLI with lazy imports so preparation does not require a GPU/model."""
import argparse
import importlib
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"prepare": "preprocess", "cache-audio": "audio", "train": "train", "evaluate": "evaluate", "retrieve": "retrieve", "baseline": "baselines", "onset": "onset", "compare": "comparison"}
    parser = argparse.ArgumentParser(description="Whole-song music/chart contrastive pipeline")
    parser.add_argument("command", choices=commands)
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return
    args = parser.parse_args(argv[:1])
    importlib.import_module("music_chart." + commands[args.command]).main(argv[1:])

