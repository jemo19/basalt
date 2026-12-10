"""Verify recorded grades, pairing and medians offline using the Python standard library."""
import json
import math
from statistics import median
from replay import ROOT, TARGETS, expected, fixture, grade

ORDER = ('A1', 'B1', 'B2', 'A2', 'A3', 'B3')


def load(name):
    return json.loads((ROOT / name).read_text())


def summarize(name, observations):
    a, b = [[observations[f'{arm}{i}'] for i in range(1, 4)] for arm in 'AB']
    gains = [100 * (y / x - 1) for x, y in zip(a, b)]
    print(f'{name:24} {median(a):10,.2f} {median(b):10,.2f} {median(gains):+7.2f}%'
          f'  [{min(gains):+.2f}%, {max(gains):+.2f}%]')


def main():
    print(f'{"metric":24} {"median A":>10} {"median B":>10}  paired median and range')
    for target, name, tokens in zip(TARGETS, ('long', '262k'), (519647, 261526)):
        key = expected(fixture(target))
        rows = {case: load(f'http/{case}.json')[name] for case in ORDER}
        for case, row in rows.items():
            assert row['input'] == tokens and row['reused'] == 0 and row['finish'] == 'stop'
            assert row['ordered_exact'] and row['correct_codes'] == 15
            assert grade(row['answer_text'], key) and [list(v) for v in key] == row['expected_station_codes']
            route = (ROOT / 'http' / f'{case}.log').read_text()
            observed = [line for line in route.splitlines() if f'{tokens - 5} tokens' in line]
            marker = 'read on CUDA0' if case.startswith('A') else 'on CUDA1, layers 20-39)'
            assert any(marker in line for line in observed)
            if name == 'long':
                assert row['over_limit_http'] == 400
        for field in ('prefill_tps', 'first_token_s'):
            summarize(f'{tokens} {field}', {case: row[field] for case, row in rows.items()})
    results = {case: load(f'native/{case}.json') for case in ORDER}
    for test in ('tg conv', 'tg struct', 'tg prose', 'pooled', 'pp16384', 'pp28063', 'pp65536'):
        values = {}
        for case, raw in results.items():
            assert raw['engine_version'] == '0.7.2' and raw['commit'] == 'c696074aa1'
            assert all(gpu['power_limit_w'] == 250 for gpu in raw['gpus'])
            if test == 'pooled':
                decode = [row for row in raw['results'] if row['test'].startswith('tg ')]
                values[case] = sum(row['tokens'] for row in decode) * 1000 / sum(row['decode_ms'] for row in decode)
            else:
                row = next(r for r in raw['results'] if r['test'] == test)
                values[case] = row['engine_tok_s'] if test.startswith('pp') else row['tok_s']
            assert math.isfinite(values[case]) and values[case] > 0
        summarize(test, values)


if __name__ == '__main__':
    main()
