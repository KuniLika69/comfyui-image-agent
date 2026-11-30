"""Measure tool routing on a fixed corpus without generating images."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from image_agent.agent import (DEFAULT_MODEL_URL, SOURCE_TOOLS, TOOL_NAMES, RoutingError, image_tools,
                               model_endpoint, model_tools, route)


def load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        cases = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read evaluation cases from {path}: {exc}') from exc
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a nonempty JSON array.')
    case_ids: set[str] = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get('id'), str)
                or not isinstance(case.get('prompt'), str) or not case['prompt'].strip()
                or case.get('expected_tool') not in TOOL_NAMES or not isinstance(case.get('has_image'), bool)):
            raise ValueError('Each case needs id, prompt, expected_tool, and a Boolean has_image.')
        if case['id'] in case_ids:
            raise ValueError(f'Multiple cases have id {case["id"]!r}.')
        if case['expected_tool'] in SOURCE_TOOLS and not case['has_image']:
            raise ValueError(f'Case {case["id"]!r} expects an edit without a source image.')
        case_ids.add(case['id'])
    return cases


async def evaluate(args: argparse.Namespace, cases: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    # The demo session advertises the same schemas as ComfyUI mode. Tools are never invoked here.
    with TemporaryDirectory(prefix='image-agent-eval-') as temp:
        async with image_tools('demo', Path(temp), None, args.model_timeout) as session:
            tools = await model_tools(session)
            for case in cases:
                start = perf_counter()
                try:
                    actual, _ = await asyncio.to_thread(
                        route, args.model_url, args.model, case['prompt'], tools,
                        has_image=case['has_image'], timeout=args.model_timeout,
                    )
                    error = None
                except RoutingError as exc:
                    actual, error = None, str(exc)
                rows.append({
                    'id': case['id'],
                    'expected_tool': case['expected_tool'],
                    'actual_tool': actual,
                    'correct': actual == case['expected_tool'],
                    'seconds': round(perf_counter() - start, 3),
                    'error': error,
                })
    return {
        'model': args.model,
        'method': 'single-request tool routing; images and tool execution excluded',
        'cases': len(rows),
        'correct': sum(row['correct'] for row in rows),
        'errors': sum(row['error'] is not None for row in rows),
        'accuracy': round(mean(row['correct'] for row in rows), 4),
        'mean_seconds': round(mean(row['seconds'] for row in rows), 3),
        'results': rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Model identifier on a local OpenAI-compatible server')
    parser.add_argument('--model-url', default=os.getenv('IMAGE_AGENT_MODEL_URL', DEFAULT_MODEL_URL))
    parser.add_argument('--model-timeout', type=float, default=120)
    parser.add_argument('--cases', type=Path, default=Path('evals/routing_cases.json'))
    parser.add_argument('--report', type=Path, help='Optional path to save the JSON report')
    args = parser.parse_args()
    if not math.isfinite(args.model_timeout) or args.model_timeout <= 0:
        parser.error('Timeout must be positive and finite.')
    try:
        model_endpoint(args.model_url)
        report = asyncio.run(evaluate(args, load_cases(args.cases)))
        output = json.dumps(report, indent=2) + '\n'
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(output, encoding='utf-8')
    except (RoutingError, OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(output, end='')
    return int(report['errors'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
