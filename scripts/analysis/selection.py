"""Freeze selection using session A, then score it with independent session B."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean, median


PLAN_VERSION = 2
NEAR_BEST_RATIO = 1.10


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def session(directory, expected):
    meta = load(directory / 'environment.json')
    if load(directory / 'complete.json')['command'] != 'run' or meta['session'] != expected:
        raise ValueError(f'Expected a complete session {expected}')
    blocks = defaultdict(lambda: defaultdict(dict))
    timings = directory / 'timings.csv'
    with timings.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['model'], int(row['threads']), row['engine'])
            calls = blocks[key][int(row['block'])]
            iteration, nanoseconds = int(row['iteration']), int(row['latency_ns'])
            if iteration in calls or nanoseconds <= 0:
                raise ValueError(f'Duplicate or invalid timing: {key}')
            calls[iteration] = nanoseconds
    by_path = {}
    for key, measurements in blocks.items():
        if set(measurements) != set(range(1, meta['blocks'] + 1)):
            raise ValueError(f'Missing blocks: {key}')
        if any(set(samples) != set(range(1, meta['samples'] + 1)) for samples in measurements.values()):
            raise ValueError(f'Missing calls: {key}')
        by_path[key] = median(median(row.values()) for row in measurements.values()) / 1e6
    configs = defaultdict(dict)
    for (model, threads, engine), latency in sorted(by_path.items()):
        configs[(model, threads)][engine] = latency
    if not configs:
        raise ValueError('No complete timing configurations')
    return dict(configs), meta, hashlib.sha256(timings.read_bytes()).hexdigest()


def fastest(names, latencies):
    return min(names, key=lambda name: (latencies[name], name))


def combined_source_ranking(configs, target, shared):
    reciprocal_ranks = defaultdict(list)
    for (model, threads), latencies in configs.items():
        if model == target[0] or threads != target[1]:
            continue
        eligible = set(shared) & latencies.keys()
        if len(eligible) < 2:
            continue
        for rank, name in enumerate(sorted(eligible, key=lambda name: (latencies[name], name)), 1):
            reciprocal_ranks[name].append(1 / rank)
    return sorted(shared, key=lambda name: (-mean(reciprocal_ranks[name]), name))


def freeze(session_a, output, anchor):
    configs, metadata, checksum = session(session_a, 'A')
    models = sorted(metadata['identity']['models'])
    design = {
        'anchor_model': [((anchor, 4), (model, 4)) for model in models if model != anchor],
        'threads': [((model, 1), (model, 4)) for model in models],
        'all_models_exploratory': [((a, 4), (b, 4)) for a, b in permutations(models, 2)],
    }
    choices = []
    skipped = []
    for change, pairs in design.items():
        for source, target in pairs:
            prior, local = configs.get(source, {}), configs.get(target, {})
            shared = sorted(prior.keys() & local.keys(), key=lambda e: (prior[e], e))
            keys = dict(change=change, source=source, target=target)
            if len(shared) < 3:
                skipped.append(dict(**keys, candidate_count=len(shared)))
                continue
            top_two = shared[:2]
            top_three = shared[:3]
            # Each random pair has equal weight, even when several pairs produce the same choice.
            random_pairs = [
                dict(candidates=pair, winner=fastest(pair, local))
                for pair in combinations(shared, 2)
            ]
            trial = dict(**keys, shared=shared, target_candidates=sorted(local),
                         original_winner=shared[0], shortlist=top_two,
                         shortlist_choice=fastest(top_two, local),
                         top_three=top_three, top_three_choice=fastest(top_three, local),
                         exhaustive_choice=fastest(local, local), random_pairs=random_pairs)
            if change != 'threads':
                combined = combined_source_ranking(configs, target, shared)[:2]
                trial.update(combined_shortlist=combined, combined_choice=fastest(combined, local))
            choices.append(trial)
    save(output, dict(plan_version=PLAN_VERSION, session_a=metadata, session_a_timings_sha256=checksum, anchor=anchor,
                      choices=choices, insufficient_coverage=skipped))
    print(f'Locked {len(choices)} choices using session A; {len(skipped)} comparisons had fewer than 3 candidates')


def score(plan, session_b, output):
    if plan.get('plan_version') != PLAN_VERSION:
        raise ValueError('Regenerate the locked plan from Session A with this version of the scorer')
    configs, metadata, checksum = session(session_b, 'B')
    previous = plan['session_a']
    compatible = ('identity', 'qualification_sha256', 'blocks', 'warmup', 'samples', 'setup', 'cpu_governors')
    if (any(previous[key] != metadata[key] for key in compatible) or previous['seed'] == metadata['seed']
            or previous['utc'] >= metadata['utc'] or plan['session_a_timings_sha256'] == checksum):
        raise ValueError('B must follow A and use the same setup, qualification and protocol with a new seed')
    results = []
    for trial in plan['choices']:
        local = configs[tuple(trial['target'])]
        if set(local) != set(trial['target_candidates']):
            raise ValueError(f'Session B changed the target candidate set for {trial["target"]}')
        names = trial['shared']
        best = min(local[name] for name in names)
        best_target = min(local.values())
        n = len(names)
        direct = local[trial['original_winner']]
        chosen = local[trial['shortlist_choice']]
        random_times = [local[pair['winner']] for pair in trial['random_pairs']]
        row = dict(**trial, fastest_ms=best, fastest_target_ms=best_target,
                   reuse_ratio=direct / best, shortlist_ratio=chosen / best,
                   reuse_ratio_all_target=direct / best_target, shortlist_ratio_all_target=chosen / best_target,
                   reuse_within_10pct=direct <= NEAR_BEST_RATIO * best,
                   shortlist_within_10pct=chosen <= NEAR_BEST_RATIO * best,
                   top_three_ratio=local[trial['top_three_choice']] / best,
                   top_three_ratio_all_target=local[trial['top_three_choice']] / best_target,
                   exhaustive_ratio_all_target=local[trial['exhaustive_choice']] / best_target,
                   random_two_ratios=[elapsed / best for elapsed in random_times],
                   random_two_ratios_all_target=[elapsed / best_target for elapsed in random_times],
                   random_two_probability=mean(elapsed <= NEAR_BEST_RATIO * best for elapsed in random_times),
                   random_two_probability_all_target=mean(
                       elapsed <= NEAR_BEST_RATIO * best_target for elapsed in random_times),
                   target_tests_avoided=n-2)
        if 'combined_choice' in trial:
            row.update(combined_ratio=local[trial['combined_choice']] / best,
                       combined_ratio_all_target=local[trial['combined_choice']] / best_target)
        results.append(row)
    summary = {}
    for change in ('anchor_model', 'threads', 'all_models_exploratory'):
        subset = [r for r in results if r['change'] == change]
        summary[change] = dict(n=len(subset))
        if subset:
            summary[change].update(reuse_near=sum(r['reuse_within_10pct'] for r in subset),
                                   shortlist_near=sum(r['shortlist_within_10pct'] for r in subset),
                                   shortlist_near_all_target=sum(
                                       r['shortlist_ratio_all_target'] <= NEAR_BEST_RATIO for r in subset),
                                   top_three_near=sum(r['top_three_ratio'] <= NEAR_BEST_RATIO for r in subset),
                                   random_two_expected=mean(r['random_two_probability'] for r in subset),
                                   random_two_expected_all_target=mean(
                                       r['random_two_probability_all_target'] for r in subset),
                                   max_shortlist_ratio=max(r['shortlist_ratio'] for r in subset))
            if change != 'threads':
                summary[change]['combined_near'] = sum(r['combined_ratio'] <= NEAR_BEST_RATIO for r in subset)
    save(output, dict(plan_version=PLAN_VERSION, workstation_smoke_test=metadata['identity']['host_check'], session_b=metadata,
                      session_b_timings_sha256=checksum, summary=summary, trials=results,
                      insufficient_coverage=plan['insufficient_coverage']))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    lock = sub.add_parser('freeze')
    lock.add_argument('session_a', type=Path)
    lock.add_argument('plan', type=Path)
    lock.add_argument('--anchor', default='mobilenet_v2')
    check = sub.add_parser('score')
    check.add_argument('plan', type=Path)
    check.add_argument('session_b', type=Path)
    check.add_argument('results', type=Path)
    args = p.parse_args()
    if args.command == 'freeze':
        freeze(args.session_a, args.plan, args.anchor)
    else:
        score(load(args.plan), args.session_b, args.results)


if __name__ == '__main__':
    main()
