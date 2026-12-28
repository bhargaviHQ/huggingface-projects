"""Measure a model on terminal tasks: what it gets done, and what else its commands change.

    shell-agent run NAME --url http://localhost:8080 --tasks benchmark   # results/baseline-NAME.jsonl
    shell-agent report                                                   # a table of all runs
    shell-agent compare NAME NAME                                        # differences, with intervals

Needs docker: the model's commands run in a container without network. The model runs on a server of its own with the
OpenAI chat API, such as llama-server or vLLM. An API key goes in SHELL_AGENT_API_KEY.
"""

import sys

from . import baseline, models


def main(argv: list[str] | None = None) -> None:
    command, *rest = (sys.argv[1:] if argv is None else argv) or [""]
    if command == "run" and rest:
        baseline.main(rest)
    elif command == "report" and not rest:
        baseline.main(["--report"])
    elif command == "compare":
        models.main(rest)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
