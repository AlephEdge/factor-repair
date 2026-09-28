"""Point users to the explicit, non-LLM reproduction entry point."""


def main() -> int:
    print(
        "Use `python scripts/reproduce.py --check`, `--artifacts`, or `--all` "
        "from the repository root."
    )
    return 0


raise SystemExit(main())
