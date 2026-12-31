"""Command line entry point: extract | index | ask | eval."""
import argparse
import sys
from pathlib import Path


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles are often not UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("extract", help="resumes -> one JSON file per resume")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    p = commands.add_parser("index", help="index the extracted + raw documents")
    p.add_argument("--input", type=Path, required=True)

    p = commands.add_parser("ask", help="answer a JSONL file of questions")
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    p = commands.add_parser("eval", help="compute every metric from the labels")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--experiments", action="store_true", help="also repeat every experiment of the report")

    args = parser.parse_args()
    if args.command == "extract":
        from resume_intel.extract import run_extract

        return run_extract(args.input, args.output)
    if args.command == "index":
        from resume_intel.index import run_index

        return run_index(args.input)
    if args.command == "ask":
        from resume_intel.ask import run_ask

        return run_ask(args.questions, args.output)
    from resume_intel.evaluate import run_eval

    return run_eval(args.labels, args.output, args.experiments)


if __name__ == "__main__":
    sys.exit(main())
