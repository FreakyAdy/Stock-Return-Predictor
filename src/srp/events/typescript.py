"""Generate frontend event contracts from the Pydantic event payload models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from srp.events.schema import EVENT_PAYLOAD_MODELS, EventType


def _interface_name(event_type: EventType) -> str:
    return "".join(part.title() for part in event_type.value.split("_")) + "Payload"


def _ts_type(schema: dict[str, Any], definitions: dict[str, Any]) -> str:
    if "$ref" in schema:
        return _ts_type(definitions[schema["$ref"].rsplit("/", 1)[-1]], definitions)
    if "anyOf" in schema:
        return (
            " | ".join(
                sorted(
                    {
                        _ts_type(item, definitions)
                        for item in schema["anyOf"]
                        if item.get("type") != "null"
                    }
                )
            )
            or "null"
        )
    if "enum" in schema:
        return " | ".join(json.dumps(value) for value in schema["enum"])
    schema_type = schema.get("type")
    if schema_type == "string":
        return "string"
    if schema_type in {"number", "integer"}:
        return "number"
    if schema_type == "boolean":
        return "boolean"
    if schema_type == "array":
        return f"Array<{_ts_type(schema.get('items', {}), definitions)}>"
    if schema_type == "object":
        if isinstance(schema.get("additionalProperties"), dict):
            return f"Record<string, {_ts_type(schema['additionalProperties'], definitions)}>"
        properties = schema.get("properties", {})
        if not properties:
            return "Record<string, unknown>"
        return (
            "{ "
            + "; ".join(
                f"{name}: {_ts_type(prop, definitions)}" for name, prop in properties.items()
            )
            + " }"
        )
    return "unknown"


def typescript_source() -> str:
    """Return the exact generated source for the TypeScript event contract."""
    lines = [
        "/* eslint-disable */",
        "// Generated from `src/srp/events/schema.py`; run `srp types --check` in CI.",
        "",
        "export type EventType =",
    ]
    event_values = list(EventType)
    lines.extend(
        f'  | "{event.value}"{";" if index == len(event_values) - 1 else ""}'
        for index, event in enumerate(event_values)
    )
    lines.extend(["", "export interface EventPayloadMap {"])
    for event_type, model in EVENT_PAYLOAD_MODELS.items():
        schema = model.model_json_schema()
        definitions = schema.get("$defs", {})
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        lines.append(f'  "{event_type.value}": {{')
        for name, value in properties.items():
            optional = "" if name in required else "?"
            lines.append(f"    {name}{optional}: {_ts_type(value, definitions)};")
        lines.append("    [key: string]: unknown;")
        lines.append("  };")
    lines.extend(
        [
            "}",
            "",
            "export interface EventEnvelopeBase {",
            "  schema_version: number;",
            "  timestamp: string;",
            "  run_id: string;",
            "  stage: string;",
            "  sequence: number | null;",
            "}",
            "",
            "export type PipelineEvent = {",
            "  [K in EventType]: EventEnvelopeBase & {",
            "    type: K;",
            "    payload: EventPayloadMap[K];",
            "  };",
            "}[EventType];",
            "",
        ]
    )
    return "\n".join(lines)


def check_typescript(destination: str | Path = "web/src/types/events.ts") -> bool:
    """Compare the committed frontend contract with current Pydantic schemas."""
    path = Path(destination)
    expected = typescript_source()
    return path.is_file() and path.read_text(encoding="utf-8") == expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail instead of writing if stale")
    parser.add_argument("--output", default="web/src/types/events.ts")
    args = parser.parse_args()
    path = Path(args.output)
    if args.check:
        if not check_typescript(path):
            raise SystemExit(f"Generated TypeScript event types are stale: {path}")
        print(f"Generated TypeScript event types are current: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(typescript_source(), encoding="utf-8")
        print(f"Generated TypeScript event types: {path}")


if __name__ == "__main__":
    main()
