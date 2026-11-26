"""Проверка из терминала: ./.venv/bin/python -m agent "текст" [--kind message] [--user 1]."""

import argparse
import json
import logging

from agent import config, skills
from agent.core import Agent, Request
from agent.llm import OpenAICompatible
from agent.usage import Usage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--kind", default="message")
    parser.add_argument("--user", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if bad := skills.problems():
        raise SystemExit("навыки: " + "; ".join(bad))
    settings = config.load()
    model = OpenAICompatible(settings.llm_url, settings.llm_key) if settings.llm_url else None
    agent = Agent(settings, Usage(settings.usage_db), model)
    req = Request(args.kind, args.text, args.user, budget_key=f"user:{args.user}")
    print(json.dumps(agent.handle(req), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
