"""Lightweight, zero-dependency strict JSON Schema validator (Draft-7 / 2020-12 subset)."""
from __future__ import annotations

import re
from typing import Any


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_json_schema(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """
    Validate `instance` strictly against `schema`.
    Returns a list of human-readable error strings (empty list means valid).
    """
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    # type check (supports single string or union list like ["string", "null"])
    if "type" in schema:
        t = schema["type"]
        allowed = [t] if isinstance(t, str) else list(t)
        if not any(_matches_type(instance, a) for a in allowed):
            errors.append(f"{path}: expected type {t}, got {type(instance).__name__}")
            return errors

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            if re.search(schema["pattern"], instance) is None:
                errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for i, elem in enumerate(instance):
                errors.extend(validate_json_schema(elem, item_schema, f"{path}[{i}]"))
        elif "prefixItems" in schema and isinstance(schema["prefixItems"], list):
            for i, sub in enumerate(schema["prefixItems"]):
                if i < len(instance):
                    errors.extend(validate_json_schema(instance[i], sub, f"{path}[{i}]"))

    if isinstance(instance, dict):
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in instance:
                errors.append(f"{path}: missing required property {k!r}")
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                errors.extend(validate_json_schema(v, addl, f"{path}.{k}"))

    return errors
