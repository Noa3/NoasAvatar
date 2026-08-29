from __future__ import annotations

import argparse
import sys

from .config import AgentConfig
from .memory import MemoryStore
from .models import AgentInput
from .runtime import AvatarAgent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Noa's text avatar agent.")
    parser.add_argument("--message", help="Process one message and exit.")
    parser.add_argument("--session", default="default", help="Conversation session identifier.")
    parser.add_argument("--user", default="default", help="Logical user identifier.")
    parser.add_argument("--source", default="text", help="Input adapter name.")
    parser.add_argument("--memory", help="SQLite path; overrides NOAS_AVATAR_MEMORY.")
    parser.add_argument(
        "--provider",
        choices=("offline", "openai-compatible"),
        help="Provider; defaults to NOAS_AVATAR_PROVIDER or offline.",
    )
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL.")
    parser.add_argument("--model", help="Model name for an OpenAI-compatible endpoint.")
    parser.add_argument("--name", help="Persona name.")
    return parser


def _build_agent(args: argparse.Namespace) -> AvatarAgent:
    config = AgentConfig.from_env()
    overrides = {
        "memory_path": args.memory,
        "provider": args.provider,
        "endpoint": args.endpoint,
        "model": args.model,
    }
    values = {key: value for key, value in overrides.items() if value is not None}
    if args.name is not None:
        from .models import Persona

        values["persona"] = Persona(name=args.name)
    config = _replace_config(config, values)
    return AvatarAgent(config.persona, MemoryStore(config.memory_path), config.create_provider())


def _replace_config(config: AgentConfig, values: dict[str, object]) -> AgentConfig:
    """Replace frozen, slotted config fields without adding a dependency."""

    fields = {
        "memory_path": config.memory_path,
        "provider": config.provider,
        "endpoint": config.endpoint,
        "model": config.model,
        "api_key": config.api_key,
        "persona": config.persona,
    }
    fields.update(values)
    return AgentConfig(**fields)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        agent = _build_agent(args)
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.message is not None:
            print(
                agent.respond(
                    AgentInput(
                        args.message,
                        session_id=args.session,
                        source=args.source,
                        user_id=args.user,
                    )
                ).content
            )
            return 0

        print("Noa is ready. Type /quit to exit.")
        while True:
            try:
                content = input("you> ")
            except EOFError:
                print()
                return 0
            if content.strip().lower() in {"/quit", "/exit"}:
                return 0
            if not content.strip():
                continue
            try:
                reply = agent.respond(
                    AgentInput(
                        content,
                        session_id=args.session,
                        source=args.source,
                        user_id=args.user,
                    )
                )
            except Exception as exc:  # Keep the REPL alive for transient provider failures.
                print(f"noa error: {exc}", file=sys.stderr)
                continue
            print(f"noa> {reply.content}")
    finally:
        agent.memory.close()


if __name__ == "__main__":
    raise SystemExit(main())
