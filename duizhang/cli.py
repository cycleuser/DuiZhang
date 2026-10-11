"""CLI entry point routing for DuiZhang."""

import argparse
import sys

from .core.config import Config
from .core.constants import APP_NAME, APP_VERSION, DIRECTIONS

CLI_COMMANDS = {"eval", "pdf", "kb", "config", "run", "models"}


def main():
    """Main entry point - routes between CLI and web modes."""
    if len(sys.argv) > 1 and sys.argv[1] in CLI_COMMANDS:
        from .cli_app import cli_main
        cli_main()
        return

    parser = argparse.ArgumentParser(
        prog="duizhang",
        description=f"{APP_NAME} v{APP_VERSION} - LLM Chinese Couplet Evaluation Framework",
    )
    parser.add_argument("-V", "--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    parser.add_argument("--data-dir", type=str, default=None, help="Data directory path")
    parser.add_argument("--json", action="store_true", help="Output in JSON format")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args, remaining = parser.parse_known_args()

    config = Config()
    if args.data_dir:
        config.paths._data_dir = args.data_dir
        config.ensure_directories()

    if not remaining:
        parser.print_help()
        return

    from .cli_app import cli_main
    cli_main(args=remaining, config=config)


if __name__ == "__main__":
    main()
