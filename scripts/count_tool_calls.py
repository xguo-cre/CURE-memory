import argparse
import json
import re
from collections import Counter
from pathlib import Path


TOOL_CALL_PATTERN = re.compile(r'\|\s+INFO\s+\|\s+([a-zA-Z0-9_]+):\s+\{')


def count_tool_calls_in_log(log_path: Path) -> Counter:
    counts: Counter[str] = Counter()
    with log_path.open('r', encoding='utf-8') as f:
        for line in f:
            match = TOOL_CALL_PATTERN.search(line)
            if match:
                counts[match.group(1)] += 1
    return counts


def count_tool_calls_in_case(case_dir: Path) -> Counter:
    counts: Counter[str] = Counter()
    for log_path in sorted(case_dir.glob('*_tool_call_node.log')):
        counts.update(count_tool_calls_in_log(log_path))
    return counts


def count_tool_calls_by_case(root_dir: Path) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for case_dir in sorted(path for path in root_dir.iterdir() if path.is_dir()):
        counts = count_tool_calls_in_case(case_dir)
        result[case_dir.name] = dict(sorted(counts.items()))
    return result


def print_table(results: dict[str, dict[str, int]]) -> None:
    tool_names = sorted({tool for counts in results.values() for tool in counts})
    header = ['case_dir', *tool_names, 'total']
    rows = []
    for case_dir, counts in results.items():
        total = sum(counts.values())
        rows.append([case_dir, *[str(counts.get(tool, 0)) for tool in tool_names], str(total)])

    widths = [len(column) for column in header]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]

    def fmt(row: list[str]) -> str:
        return '  '.join(cell.ljust(width) for cell, width in zip(row, widths))

    print(fmt(header))
    print(fmt(['-' * width for width in widths]))
    for row in rows:
        print(fmt(row))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Count per-tool tool_call occurrences for each case subdirectory.'
    )
    parser.add_argument(
        'log_root',
        nargs='?',
        default='./log/memory_ChestX-Reasoner_MIMIC-CXR-VQA-eval',
        help='Root directory whose immediate subdirectories contain case logs.',
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Print the result as JSON instead of a table.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root_dir = Path(args.log_root)
    if not root_dir.exists():
        raise FileNotFoundError(f'Log directory does not exist: {root_dir}')
    if not root_dir.is_dir():
        raise NotADirectoryError(f'Log path is not a directory: {root_dir}')

    results = count_tool_calls_by_case(root_dir)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print_table(results)


if __name__ == '__main__':
    main()
