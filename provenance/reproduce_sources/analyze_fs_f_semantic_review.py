"""Verify frozen public review, reveal A rewards, and rebuild tables/case cards.

No training, model inference, environment calls or relabelling. Qualitative
judgements are frozen inputs, not independently reproducible human judgements.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'analysis/failure_group_review_materials_20261127'
OUT = ROOT / 'analysis/fs_f_semantic_review_20261128'
EPS = 1e-7
SALT = 'fs-f-public-review-v1'
LABELS = {
    'aligned_only': '仅同向', 'discordant_only': '仅反向',
    'mixed': '同向反向并存', 'no_order': '未形成公开偏好',
    'public_order_reward_tied_only': '公开可比较、奖励仅同分',
}


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def save(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
def lines(p): return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]


def classify(edges):
    c = Counter(e['relation'] for e in edges)
    if c['aligned'] and c['discordant']: return 'mixed'
    if c['aligned']: return 'aligned_only'
    if c['discordant']: return 'discordant_only'
    if edges: return 'public_order_reward_tied_only'
    return 'no_order'


def aggregate(groups, mode='base'):
    gc, pc = Counter(), Counter()
    for g in groups:
        es = [e for e in g['edges']
              if (mode not in ('hard_conflict_only', 'hard_and_at_least_10') or e['type'] == 'explicit_conflict')
              and (mode not in ('quantity_at_least_10', 'hard_and_at_least_10') or g['review_id'] != 'G08')]
        gc[classify(es)] += 1
        pc.update(e['relation'] for e in es)
    assert sum(gc.values()) == 12
    pc['unranked'] = 72 - sum(pc.values())
    return {'groups': {k: gc[k] for k in LABELS},
            'pairs': {k: pc[k] for k in ['aligned', 'discordant', 'reward_tied', 'unranked']}}


def main():
    lock, frozen = read(OUT / 'review_lock.json'), read(OUT / 'freeze.json')
    assert sha(OUT / 'public_reviews.json') == lock['public_reviews_sha256']
    assert sha(OUT / 'freeze.json') == lock['freeze_sha256']
    assert sha(OUT / 'protocol.md') == frozen['protocol_sha256']
    assert sha(OUT / 'sample_private.json') == frozen['sample_sha256']
    for name, expected in frozen['packet_hashes'].items(): assert sha(OUT / 'packets' / name) == expected
    for name, meta in read(OUT / 'source_manifest.json').items(): assert sha(ROOT / name) == meta['sha256']

    sample = read(OUT / 'sample_private.json')
    reviews = {r['review_id']: r for r in read(OUT / 'public_reviews.json')['groups']}
    caches, population, reward_sources = {}, {}, {}
    for stage in ['A_351_500', 'A_651_800']:
        gs = lines(BASE / stage / 'groups.jsonl')
        pool = [g for g in gs if g['eligible_FS_F_review_candidate']]
        ranked = sorted(pool, key=lambda g: digest(f"{SALT}|{stage}|{g['update']}|{g['uid']}"))[:6]
        actual = [g for g in sample if g['stage'] == stage]
        assert [(g['update'], g['uid']) for g in actual] == [(g['update'], g['uid']) for g in ranked]
        population[stage] = {'eligible_groups': len(pool), 'sampled_groups': len(actual)}
        q = BASE / stage / 'advantages.jsonl'
        rs = lines(q); caches[stage] = {r['instance_id']: r for r in rs}
        assert len(caches[stage]) == len(rs)
        reward_sources[str(q.relative_to(ROOT)).replace('\\', '/')] = {'sha256': sha(q), 'bytes': q.stat().st_size}

    result = []
    for s in sample:
        gid = s['review_id']; r = reviews[gid]; packet = read(OUT / 'packets' / (gid + '.json'))
        assert len(s['trajectory_mapping']) == 4
        expected_ids = sorted(s['trajectory_mapping'].values(), key=lambda i: digest(f'{SALT}|trajectory|{gid}|{i}'))
        assert list(s['trajectory_mapping'].values()) == expected_ids
        rows = {}
        for tid, instance in s['trajectory_mapping'].items():
            a = caches[s['stage']][instance]
            assert a['kind'] == 'F' and a['composition'] == 'FS' and a['reward_valid']
            assert a['native_purchase_success'] is False
            assert a['update'] == s['update'] and a['uid'] == s['uid']
            steps = packet['trajectories'][tid]['steps']
            assert [x['event_id'] for x in steps] == [f'{gid}.{tid}.E{i:02d}' for i in range(1, len(steps)+1)]
            assert steps[-1]['public_observation'] is None
            assert all(x['public_observation'] is not None for x in steps[:-1])
            rows[tid] = {k: a[k] for k in ['instance_id', 'terminal_utility', 'group_mean_utility',
                        'original_advantage', 'advantage_origin', 'advantage_sign', 'reward_type', 'native_purchase_success']}
            rows[tid]['action_count'] = len(steps)
        mean = sum(a['terminal_utility'] for a in rows.values()) / 4
        assert max(a['terminal_utility'] for a in rows.values()) - min(a['terminal_utility'] for a in rows.values()) > EPS
        for a in rows.values():
            assert math.isclose(a['group_mean_utility'], mean, abs_tol=1e-10)
            assert math.isclose(a['original_advantage'], a['terminal_utility'] - mean, abs_tol=1e-10)
        assert abs(sum(a['original_advantage'] for a in rows.values())) < 1e-10
        edges, edge_map = [], {}
        for edge in r['edges']:
            d = rows[edge['preferred']]['terminal_utility'] - rows[edge['other']]['terminal_utility']
            e = {**edge, 'utility_difference_preferred_minus_other': d,
                 'relation': 'reward_tied' if abs(d) <= EPS else ('aligned' if d > 0 else 'discordant')}
            key = tuple(sorted([e['preferred'], e['other']]))
            assert key not in edge_map
            edge_map[key] = e; edges.append(e)
        pairs = []
        for t1, t2 in combinations(sorted(rows), 2):
            edge = edge_map.get((t1, t2))
            d = rows[t1]['terminal_utility'] - rows[t2]['terminal_utility']
            pairs.append({'trajectory_1': t1, 'trajectory_2': t2, 'utility_difference_1_minus_2': d,
                          'reward_tied': abs(d) <= EPS,
                          'public_preferred': edge['preferred'] if edge else None,
                          'relation': edge['relation'] if edge else 'unranked'})
        result.append({**s, 'query': packet['query'], 'rows': rows, 'edges': edges, 'pairs': pairs,
                       'group_class': classify(edges)})

    stats = {mode: aggregate(result, mode) for mode in ['base', 'hard_conflict_only', 'quantity_at_least_10', 'hard_and_at_least_10']}
    all_rows = [a for g in result for a in g['rows'].values()]
    totals = {'groups': len(result), 'unique_tasks': len({g['task_id'] for g in result}),
              'trajectories': len(all_rows), 'all_pairs': sum(len(g['pairs']) for g in result),
              'positive_advantage_trajectories': sum(a['original_advantage'] > EPS for a in all_rows),
              'negative_advantage_trajectories': sum(a['original_advantage'] < -EPS for a in all_rows),
              'zero_advantage_trajectories': sum(abs(a['original_advantage']) <= EPS for a in all_rows),
              'positive_advantage_terminal_types': dict(Counter(a['reward_type'] for a in all_rows if a['original_advantage'] > EPS)),
              'all_pair_reward_ties': sum(p['reward_tied'] for g in result for p in g['pairs']),
              'unranked_pair_reward_ties': sum(p['reward_tied'] for g in result for p in g['pairs'] if p['relation'] == 'unranked')}
    assert totals['groups'] == 12 and totals['trajectories'] == 48 and totals['all_pairs'] == 72
    assert sum(stats['base']['pairs'].values()) == 72
    save(OUT / 'revealed_results.json', {'population': population, 'totals': totals, 'sensitivities': stats, 'groups': result})
    save(OUT / 'reward_reveal_manifest.json', {'public_review_lock_sha256': sha(OUT / 'review_lock.json'),
         'public_reviews_sha256': sha(OUT / 'public_reviews.json'), 'reward_sources': reward_sources,
         'post_reveal_amendment_sha256': sha(OUT / 'protocol_amendment_after_reveal.md'),
         'analysis_script_sha256': sha(Path(__file__)), 'results_sha256': sha(OUT / 'revealed_results.json'),
         'note': 'review_lock records the pre-reveal milestone, not the current reveal status'})
    cards = OUT / 'cases'; cards.mkdir(exist_ok=True)
    for g in result:
        gid = g['review_id']; r = reviews[gid]
        md = [f"# {gid}：{g['stage']} / step {g['update']} / task {g['task_id']}", '', g['query'], '',
              '## 奖励揭示前的公开审阅', '', '约束：' + '；'.join(r['constraints']) + '。', '']
        for tid, t in r['trajectories'].items():
            md += [f'### {tid}', '', f"公开支持：{t['supported']}", '', f"冲突或冲突判定限制：{t['violated']}", '',
                   f"未知：{t['unknown']}", '', '事件：' + '、'.join(t['events']) + '。', '']
        md += ['部分偏好（仅这些对可比较）：', '']
        md += [f"- {e['preferred']} > {e['other']}（{e['type']}）：{e['reason']}" for e in r['edges']] or ['无。']
        md += ['', '未排序说明：' + r['no_order_reason'], '', '## 奖励揭示', '',
               '|轨迹|utility|组均值|R减组均值|终止类型|动作数|', '|---|---:|---:|---:|---|---:|']
        for tid, a in g['rows'].items():
            md.append(f"|{tid}|{a['terminal_utility']:.9f}|{a['group_mean_utility']:.9f}|{a['original_advantage']:+.9f}|{a['reward_type']}|{a['action_count']}|")
        md += ['', '上述优势由已存utility重建，不是导出的Actor优势张量；四条均为native失败。', '',
               '|轨迹对|公开偏好|utility(左减右)|对照结果|', '|---|---|---:|---|']
        for pair in g['pairs']:
            md.append(f"|{pair['trajectory_1']} / {pair['trajectory_2']}|{pair['public_preferred'] or '不排序'}|{pair['utility_difference_1_minus_2']:+.9f}|{pair['relation']}|")
        md += ['', '组级归类：' + LABELS[g['group_class']] + '。', '',
               f'[奖励遮蔽的公开轨迹摘要](../packets/{gid}.md) · [含全部公开观察的JSON](../packets/{gid}.json)', '']
        (cards / (gid + '.md')).write_text('\n'.join(md), encoding='utf-8', newline='\n')
    summary = ['# 计算汇总', '', '|组|窗口|步数|任务|正优势条数|公开偏好对|同向/反向/同分|组级归类|',
               '|---|---|---:|---:|---:|---:|---|---|']
    for g in result:
        c = Counter(e['relation'] for e in g['edges'])
        summary.append(f"|[{g['review_id']}](cases/{g['review_id']}.md)|{g['stage']}|{g['update']}|{g['task_id']}|{sum(a['original_advantage'] > EPS for a in g['rows'].values())}|{len(g['edges'])}|{c['aligned']}/{c['discordant']}/{c['reward_tied']}|{LABELS[g['group_class']]}|")
    summary += ['', '|审阅口径|同向对|反向对|公开可比但奖励同分|未排序对|', '|---|---:|---:|---:|---:|']
    for mode, st in stats.items():
        c = st['pairs']; summary.append(f"|{mode}|{c['aligned']}|{c['discordant']}|{c['reward_tied']}|{c['unranked']}|")
    summary += ['', '未排序不表示同等质量；同分不表示奖励错误。详细未舍入数值见revealed_results.json。', '']
    (OUT / '计算汇总.md').write_text('\n'.join(summary), encoding='utf-8', newline='\n')
    print(json.dumps({'totals': totals, 'sensitivities': stats}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
