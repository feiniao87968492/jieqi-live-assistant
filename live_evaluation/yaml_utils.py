"""Minimal YAML subset parser for optional external candidate config files."""

from __future__ import annotations


def _strip_comment(line: str) -> str:
    in_quote = False
    for index, char in enumerate(line):
        if char == '"':
            in_quote = not in_quote
        elif char == "#" and not in_quote:
            return line[:index]
    return line


def parse_simple_yaml(text: str):
    """Parse the small indentation-based YAML subset used by candidate configs."""
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        code = _strip_comment(raw)
        if not code.strip():
            continue
        lines.append((len(code) - len(code.lstrip(" ")), code.strip()))

    def parse_block(index: int, indent: int):
        mapping: dict = {}
        while index < len(lines) and lines[index][0] == indent and not lines[index][1].startswith("- "):
            key, separator, value = lines[index][1].partition(":")
            if not separator:
                raise ValueError(f"expected key: value, got {lines[index][1]}")
            key = key.strip()
            value = value.strip()
            if value == "":
                if index + 1 < len(lines) and lines[index + 1][0] > indent:
                    if lines[index + 1][1].startswith("- "):
                        child, index = parse_list(index + 1, lines[index + 1][0])
                    else:
                        child, index = parse_block(index + 1, lines[index + 1][0])
                    mapping[key] = child
                else:
                    mapping[key] = ""
                    index += 1
            else:
                mapping[key] = value
                index += 1
        return mapping, index

    def parse_list(index: int, indent: int):
        items = []
        while index < len(lines) and lines[index][0] == indent and lines[index][1].startswith("- "):
            content = lines[index][1][2:].strip()
            key, separator, value = content.partition(":")
            if not separator:
                items.append(content)
                index += 1
                continue
            item: dict = {}
            if value.strip():
                item[key.strip()] = value.strip()
                index += 1
                if index < len(lines) and lines[index][0] > indent and not lines[index][1].startswith("- "):
                    extra, index = parse_block(index, lines[index][0])
                    item.update(extra)
            else:
                index += 1
                if index < len(lines) and lines[index][0] > indent:
                    child, index = parse_block(index, lines[index][0])
                    item[key.strip()] = child
                else:
                    item[key.strip()] = ""
            items.append(item)
        return items, index

    parsed, index = parse_block(0, lines[0][0] if lines else 0)
    if index != len(lines):
        raise ValueError(f"unparsed YAML near {lines[index][1]}")
    return parsed
