"""Offline scoring for final orders from any model or method."""
import argparse
from pathlib import Path

from .protocol import CONDITIONS, DATASETS, Selection
from .reference import METHODS, write_resources
from .score import headline, save, score


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m amendmentbench")
    commands = parser.add_subparsers(dest="command", required=True)
    assets = commands.add_parser(
        "prompts", help="Save all five system prompts, menu and native tool schemas"
    )
    assets.add_argument(
        "--output", type=Path, required=True, help="New directory for prompt resources"
    )
    for name, help_text in [
        ("export", "Export eligible inputs and menu"),
        ("score", "Score JSONL predictions"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--dataset",
            choices=DATASETS,
            help="Default: targeted, or clarification with its prompt",
        )
        cmd.add_argument(
            "--condition",
            choices=CONDITIONS,
            help="Information available to your system (default: standard)",
        )
        cmd.add_argument(
            "--broad-file", type=Path, help="Verified historical or filtered broad file"
        )
        cmd.add_argument(
            "--output", type=Path, required=name == "export", help="New directory for outputs"
        )
        if name == "export":
            cmd.add_argument(
                "--prompt", choices=METHODS, help="Prepare messages using this paper method"
            )
        if name == "score":
            cmd.add_argument("--model", help="Optional model label for summary.json")
            cmd.add_argument("--method", help="Optional method label for summary.json")
            cmd.add_argument(
                "--predictions",
                type=Path,
                nargs="+",
                required=True,
                help="One JSONL file per independent run of the same system",
            )
    args = parser.parse_args()
    try:
        if args.command == "prompts":
            write_resources(args.output)
            print(f"Open {args.output}/README.md to choose a prompt")
            return
        prompt = getattr(args, "prompt", None)
        condition = args.condition or (METHODS[prompt][1] if prompt else "standard")
        dataset = args.dataset or ("clarification" if condition == "clarification" else "targeted")
        selection = Selection(dataset, condition, args.broad_file)
        if args.command == "export":
            selection.export(args.output, prompt)
            print(f"{dataset} / {condition} · {len(selection.rows)} inputs in {args.output}")
            print(
                "Use messages.jsonl for prepared requests or inputs.jsonl and prompts/menu.json for custom prompts."
            )
        else:
            result, failures = score(selection, args.predictions)
            result.update(model=args.model, method=args.method)
            if args.output:
                save(args.output, result, failures)
            print(headline(result))
    except FileExistsError as exc:
        parser.error(f"Output already exists. Choose a new path: {exc.filename}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
