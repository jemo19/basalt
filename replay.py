"""Replay the two measured requests against a fresh, local Basalt server."""
import argparse
import gzip
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
TARGETS = (520144, 262144)


def fixture(target):
    return json.loads(gzip.decompress((ROOT / 'requests' / f'{target}.json.gz').read_bytes()))


def expected(body):
    prompt = body['messages'][0]['content']
    codes = dict(re.findall(r'code assigned to station (\w+) is (\d{6})\.', prompt))
    order = prompt.rsplit('Follow this requested order: ', 1)[1].rstrip('.').split(', ')
    if len(codes) != 15 or set(order) != set(codes) or len(order) != 15:
        raise ValueError('Invalid dispatch ledger')
    return [(name, int(codes[name])) for name in order]


def grade(text, key):
    return [(k, int(v)) for k, v in re.findall(r'([A-Za-z]+)\s*=\s*(\d{6})', text)] == key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}/v1/chat/completions'

    def post(body):
        request = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        return urlopen(request, timeout=420)

    model = fixture(TARGETS[0])['model']
    with post({'model': model, 'messages': [{'role': 'user', 'content': 'Say ready.'}],
               'max_tokens': 16, 'temperature': 0, 'reasoning_effort': 'none'}) as response:
        if json.load(response)['model'] != model:
            raise ValueError('Warm-up reached a different model')
    for target in TARGETS:
        body = fixture(target)
        answer, timing, usage = [], {}, {}
        first = finish = None
        start = time.monotonic()
        with post(body) as response:
            for line in response:
                if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                    continue
                event = json.loads(line[5:])
                if 'error' in event:
                    raise RuntimeError(event['error'])
                for choice in event.get('choices', []):
                    content = choice['delta'].get('content') or ''
                    if content and first is None:
                        first = time.monotonic() - start
                    answer.append(content)
                    finish = choice.get('finish_reason') or finish
                timing.update(event.get('timings') or {})
                usage.update(event.get('usage') or {})
        total = time.monotonic() - start
        text = ''.join(answer)
        cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', timing.get('cache_n'))
        row = dict(input=usage['prompt_tokens'], reused=cached, output=usage['completion_tokens'],
                   ordered_exact=grade(text, expected(body)), finish=finish, first_token_s=first,
                   total_s=total, prefill_tps=timing['prompt_per_second'],
                   decode_tps=timing['predicted_per_second'], answer_text=text)
        print(json.dumps(row), flush=True)
        if target == 520144:
            body.pop('stream_options')
            body.update(stream=False, max_tokens=16384)
            try:
                with post(body):
                    raise ValueError('Expected a context-overflow error')
            except HTTPError as error:
                if error.code != 400 or b'context' not in error.read().lower():
                    raise


if __name__ == '__main__':
    main()
