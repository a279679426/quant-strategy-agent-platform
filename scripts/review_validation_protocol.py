"""Freeze the supplementary review protocol before aggregate checks or new evaluation."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/strategy-research-experiments'
OUT = ROOT / 'docs/review-validation-20261124'


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def freeze():
    path = OUT / 'protocol.json'
    if path.exists():
        spec = read(path)
        for row in spec['input_files']:
            assert sha(ROOT / row['path']) == row['sha256'], row['path']
        return spec
    files = [SOURCE/'protocol.json'] + sorted(SOURCE.glob('tasks/*/evaluation.json'))
    files += sorted(SOURCE.glob('tasks/*/selection.json')) + sorted(SOURCE.glob('tasks/*/calls/*.json'))
    files += [ROOT/'backend/app/services/backtest.py', ROOT/'backend/app/services/hs300_dataset.py',
              ROOT/'scripts/run_hs300_formal_experiments.py',
              ROOT/'backend/data/hs300_formal_2024_2026/manifest.json',
              ROOT/'backend/data/hs300_formal_2024_2026/membership_snapshots.csv']
    selections = sorted(SOURCE.glob('tasks/R3_*/selection.json'))
    assert len(selections) == 54, len(selections)
    spec = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'version': 'frozen-supplementary-review',
        'scope': 'Retrospective output audit and frozen-parameter chronological extension. No new strategy optimization.',
        'input_files': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for p in files],
        'original_protocol': read(SOURCE/'protocol.json')['fingerprint'],
        'quality_cohort': {'modes': ['full', 'single'], 'pairs': 27, 'selection': 'All 3 strategies x 3 folds x 3 repeats; no cherry-picking'},
        'quality_checks': {
            'candidate_contract': 'Raw candidates before normalization; actual prompt allowed fields, sets, window ordering and weight sum.',
            'selected_contract': 'Final selected parameters; unchanged original defaults outside the candidate grid are labelled separately, not as model errors.',
            'explicit_risk_constraints': 'Only unambiguous numeric inequalities over parameter field names in generated hard_constraints; compare allowed grid feasibility and selected parameters. Generated constraints are not user requirements.',
            'review_numeric_claims': 'Only explicitly labelled metric numbers in structured review text. Comparison universe is incumbent and the displayed evaluated candidates in the same round; rank-specific claims require semantic review.',
            'review_execution': 'Replay accepted rank, decision, strict objective improvement and next-round state.',
            'semantic_review': 'Produce method-blinded packets for independent assessment. Any automated model assessment is exploratory assistance, not a human gold standard.',
            'cost': 'Successful response tokens and counts per task; provider latency is not end-to-end wall time or human time.'},
        'holdout': {'start': '2026-07-01', 'end': '2026-10-31', 'warmup_calendar_days': 400,
                    'parameter_sources': [str(p.relative_to(ROOT)) for p in selections],
                    'modes': ['base', 'full', 'single', 'no_review', 'random', 'grid'],
                    'records': 54, 'deduplicate_identical_parameters': True,
                    'engine': 'unchanged Backtrader engine from original experiment',
                    'commission': 0.0003, 'slippage': 0.0005, 'fresh_cash': 1000000,
                    'membership': 'Original historical snapshots for warmup plus monthly queried 2026-07 to 2026-10 snapshots; never use future snapshot for earlier dates.',
                    'data_vintage': 'Download the entire warmup and evaluation price series in one new vintage; do not splice differently adjusted price vintages.',
                    'reporting': 'Four-month cumulative return, not half-year return; report each strategy and each configuration, including negatives.',
                    'interpretation': 'Retrospective frozen-parameter temporal extension. Selected parameters were generated in September 2026; July-October is NOT a prospectively preregistered blind experiment. Prior developer knowledge cannot be ruled out.',
                    'failure_policy': 'No synthetic or silently truncated market data; record exact unavailable stage; do not choose another period after inspecting returns.'},
        'resource_budget': {'new_strategy_llm_calls': 0, 'holdout_workers': 2,
                            'semantic_model_calls_max': 27, 'semantic_total_token_ceiling': 150000,
                            'semantic_max_output_tokens': 2048,
                            'semantic_note': 'Separate blinded reviewer, if available, with cited evidence spans; never substitutes for independent human adjudication.'},
        'prohibited': ['parameter changes based on extension returns', 'promoting auxiliary judging to human labels',
                       'calling repeated records independent market samples', 'deleting negative results', 'claiming human-time savings without a timed comparator']}
    spec['fingerprint'] = hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    dump(path, spec)
    return spec


if __name__ == '__main__':
    spec = freeze()
    print(json.dumps({'protocol': str(OUT/'protocol.json'), 'fingerprint': spec['fingerprint'],
                      'quality_pairs': 27, 'extension_records': 54, 'new_strategy_calls': 0}, ensure_ascii=False))
