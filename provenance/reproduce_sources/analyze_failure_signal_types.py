"""Scheme 2: symmetric descriptive audit of nine consumed training windows.

Standard library for data audit, matplotlib for static figures. No training,
sampling, environment replay, new semantic judgement or reward relabelling.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'analysis/failure_group_review_materials_20261127'
OUT = ROOT / 'analysis/failure_signal_types_20261128'
WINDOWS = [(351, 500), (501, 650), (651, 800)]
STAGES = [f'{arm}_{lo}_{hi}' for arm in 'ABC' for lo, hi in WINDOWS]
EPS = 1e-7
TYPES = ['partial_alternative_purchase', 'repeat_loop', 'max_steps', 'wrong_purchase']
SCOPES = ['FS_F', 'FF_F', 'all_F', 'S_groups', 'all_consumed']
GAMMA = {'A': 1, 'B': 2, 'C': 4}


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def iter_jsonl(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def save(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
def sign(a): return 'positive' if a > EPS else 'negative' if a < -EPS else 'numerical_zero'
def ratio(n, d): return n / d if d else None
def pct(n, d): return f'{100*n/d:.2f}%' if d else 'NA'


def distribution(xs):
    if not xs: return {'n': 0, 'min': None, 'median': None, 'max': None, 'mean': None}
    return {'n': len(xs), 'min': min(xs), 'median': statistics.median(xs),
            'max': max(xs), 'mean': statistics.mean(xs)}


def summarize(rows, groups):
    counts = Counter(sign(a['original_advantage']) for a in rows)
    pos = [a for a in rows if sign(a['original_advantage']) == 'positive']
    neg = [a for a in rows if sign(a['original_advantage']) == 'negative']
    # This is deliberately scalar and unweighted. It is NOT gradient magnitude.
    mass = sum(a['original_advantage'] for a in pos)
    type_data = {}
    for typ in sorted({a['reward_type'] for a in rows} | set(TYPES)):
        rr = [a for a in rows if a['reward_type'] == typ]
        cc = Counter(sign(a['original_advantage']) for a in rr)
        pp = [a for a in rr if sign(a['original_advantage']) == 'positive']
        nn = [a for a in rr if sign(a['original_advantage']) == 'negative']
        pm = sum(a['original_advantage'] for a in pp)
        type_data[typ] = {
            'occurrences': len(rr), 'positive': cc['positive'], 'negative': cc['negative'], 'numerical_zero': cc['numerical_zero'],
            'positive_share_within_type': ratio(cc['positive'], len(rr)),
            'positive_count_share': ratio(cc['positive'], len(pos)),
            'positive_scalar_advantage_sum': pm, 'positive_scalar_advantage_share': ratio(pm, mass),
            'negative_scalar_advantage_abs_sum': -sum(a['original_advantage'] for a in nn),
            'positive_utility': distribution([a['terminal_utility'] for a in pp]),
            'positive_advantage': distribution([a['original_advantage'] for a in pp]),
        }
    by_group = defaultdict(list)
    for a in rows: by_group[(a['stage'], a['update'], a['uid'])].append(a)
    contain = Counter()
    for rr in by_group.values():
        for typ in sorted({a['reward_type'] for a in rr if sign(a['original_advantage']) == 'positive'}): contain[typ] += 1
    positive_instance_ids = {a['instance_id'] for a in pos}
    return {
        'groups': len(groups), 'trajectories': len(rows),
        'unique_task_ids': len({a['task_id'] for a in rows}),
        'positive': counts['positive'], 'negative': counts['negative'], 'numerical_zero': counts['numerical_zero'],
        'positive_scalar_advantage_sum': mass,
        'negative_scalar_advantage_abs_sum': -sum(a['original_advantage'] for a in neg),
        'positive_utility_below_zero': sum(a['terminal_utility'] < -EPS for a in pos),
        'positive_native_success': sum(a['native_purchase_success'] for a in pos),
        'groups_with_positive_type': dict(contain), 'types': type_data,
        'group_utility_spread': distribution([max(g['utilities'])-min(g['utilities']) for g in groups]),
        'groups_without_positive_advantage': sum(not (set(g['instance_ids']) & positive_instance_ids) for g in groups),
    }


def in_scope(a, scope):
    return (scope == 'all_consumed' or
            scope == 'all_F' and a['kind'] == 'F' or
            scope == 'FS_F' and a['kind'] == 'F' and a['composition'] == 'FS' or
            scope == 'FF_F' and a['kind'] == 'F' and a['composition'] == 'FF' or
            scope == 'S_groups' and a['kind'] == 'S')


def audit_stage(stage):
    p = BASE / stage
    gs = list(iter_jsonl(p / 'groups.jsonl'))
    aa = list(iter_jsonl(p / 'advantages.jsonl'))
    manifest = read(p / 'manifest.json')
    assert len(gs) == 300 and len(aa) == 1200
    assert manifest['gamma'] == GAMMA[stage[0]]
    byid = {a['instance_id']: a for a in aa}; assert len(byid) == 1200
    byg = {(g['update'], g['uid']): g for g in gs}; assert len(byg) == 300
    lo, hi = map(int, stage.split('_')[1:])
    assert {g['update'] for g in gs} == set(range(lo, hi+1))
    assert Counter(g['update'] for g in gs) == {i: 2 for i in range(lo, hi+1)}
    assert Counter(i for g in gs for i in g['instance_ids']) == Counter(byid.keys())
    grouped = defaultdict(list)
    max_mean_error = max_adv_error = 0.0
    for a in aa:
        assert a['reward_valid'] and math.isfinite(a['terminal_utility']) and math.isfinite(a['original_advantage'])
        g = byg[(a['update'], a['uid'])]
        assert a['kind'] == g['kind'] and a['composition'] == g['composition'] and a['task_id'] == g['task_id']
        assert sign(a['original_advantage']) == a['advantage_sign']
        grouped[(a['update'], a['uid'])].append(a)
        a['stage'] = stage
    for g in gs:
        rr = grouped[(g['update'], g['uid'])]
        assert len(rr) == 4 and g['trajectory_count'] == 4 and g['consumed_by_optimizer'] and g['all_reward_valid']
        success = sum(a['native_purchase_success'] for a in rr)
        assert success == g['native_success_count'] and g['kind'] == ('S' if success else 'F')
        mean = statistics.mean(a['terminal_utility'] for a in rr)
        for a in rr:
            max_mean_error = max(max_mean_error, abs(mean-a['group_mean_utility']))
            max_adv_error = max(max_adv_error, abs(a['terminal_utility']-mean-a['original_advantage']))
        assert abs(sum(a['original_advantage'] for a in rr)) < 1e-10
        g['stage'] = stage; g['utilities'] = [a['terminal_utility'] for a in rr]
        assert max(g['utilities'])-min(g['utilities']) > EPS
    assert max_mean_error < 1e-10 and max_adv_error < 1e-10
    compositions = Counter()
    for step in range(lo, hi+1):
        gg = [g for g in gs if g['update'] == step]
        comp = ''.join(sorted(g['kind'] for g in gg))
        assert all(g['composition'] == comp for g in gg)
        compositions[comp] += 1
    assert dict(compositions) == manifest['composition']

    # Independent cross-check: exact positional identity against optimizer events,
    # not generation batches, skipped attempts, or physical rollback histories.
    seen_steps, raw_types, source_events = set(), Counter(), Counter()
    for ev in iter_jsonl(p / 'training_diagnostics.jsonl'):
        source_events[ev['event']] += 1
        if ev['event'] != 'optimizer_step': continue
        step = ev['global_step']; assert lo <= step <= hi and step not in seen_steps
        seen_steps.add(step)
        assert ev['metrics']['training/optimizer_updated'] == 1
        assert len(ev['rollouts']) == 8
        for pos, t in enumerate(ev['rollouts']):
            identity = f"{stage}:{step}:{t['uid']}:{pos}"
            a = byid[identity]
            assert t['task_id'] == a['task_id'] and t['reward_type'] == a['reward_type']
            assert t['reward_valid'] == a['reward_valid'] and not t.get('sampling_invalid', False)
            assert bool(t['reward']['purchase_success']) == a['native_purchase_success']
            assert math.isclose(t['reward']['terminal_utility'], a['terminal_utility'], abs_tol=1e-10)
            raw_types[t['reward_type']] += 1
    assert seen_steps == set(range(lo, hi+1))
    assert raw_types == Counter(a['reward_type'] for a in aa)
    certs = list(iter_jsonl(p / 'certification.jsonl'))
    assert len(certs) == 1200 and {c['instance_id'] for c in certs} == set(byid)
    certified_ids = {c['instance_id'] for c in certs if c['certified']}
    for g in gs:
        assert g['certified_public_trajectory_count'] == len(set(g['instance_ids']) & certified_ids)
    scopes = {s: summarize([a for a in aa if in_scope(a, s)], [g for g in gs if in_scope(g, s)]) for s in SCOPES}
    assert set(a['reward_type'] for a in aa if a['kind'] == 'F') <= set(TYPES)
    for scope, st in scopes.items():
        assert st['positive']+st['negative']+st['numerical_zero'] == st['trajectories']
        assert math.isclose(st['positive_scalar_advantage_sum'], st['negative_scalar_advantage_abs_sum'], abs_tol=1e-8)
    diagnostics = {'optimizer_updates': 150, 'groups': 300, 'trajectories': 1200,
                   'source_events': dict(source_events), 'max_mean_error': max_mean_error,
                   'max_advantage_error': max_adv_error, 'raw_optimizer_joined_rows': 1200,
                   'certified_rows': len(certified_ids),
                   'eligible_FS_F_review_groups': sum(g['eligible_FS_F_review_candidate'] for g in gs),
                   'advantage_origins': dict(Counter(a['advantage_origin'] for a in aa))}
    return aa, gs, {'stage': stage, 'gamma': GAMMA[stage[0]], 'updates': 150,
                    'composition': dict(compositions), 'scopes': scopes, 'validation': diagnostics}


def write_figures(stages):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'failure-signal-types-v1'})
    colors = {'partial_alternative_purchase': '#3975a8', 'repeat_loop': '#d58336', 'max_steps': '#8a62a1', 'wrong_purchase': '#af5555'}
    labels = {'partial_alternative_purchase': 'partial_alternative_purchase', 'repeat_loop': 'repeat_loop', 'max_steps': 'max_steps', 'wrong_purchase': 'wrong_purchase'}
    fig, ax = plt.subplots(figsize=(12, 6.2))
    bottoms = [0.0]*9; x = list(range(9))
    for typ in TYPES:
        vals = [s['scopes']['FS_F']['types'][typ]['positive']/s['scopes']['FS_F']['positive'] for s in stages]
        ax.bar(x, vals, bottom=bottoms, label=labels[typ], color=colors[typ], width=.72)
        bottoms = [a+b for a,b in zip(bottoms,vals)]
    for i,s in enumerate(stages):
        n = s['scopes']['FS_F']['positive']; ax.text(i, 1.025, f'n={n}', ha='center', fontsize=9)
    ax.set_xticks(x, [s['stage'].replace('_','\n',1).replace('_','–') for s in stages])
    ax.set_ylim(0,1.12); ax.set_yticks([0,.25,.5,.75,1]); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel('Share of positive-advantage trajectory occurrences')
    ax.set_title('FS updates: positive scalar advantages inside the all-failure F group', pad=23)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.015,.015,'A / B / C: γ=1 / 2 / 4. Labels come from the reward engine; counts are not gradient contributions.',fontsize=9)
    fig.subplots_adjust(bottom=.26,top=.85,left=.08,right=.98)
    for ext in ['png','svg']: fig.savefig(OUT/'figures'/f'positive_types_FS_F.{ext}',dpi=180, **({'metadata': {'Date': None}} if ext == 'svg' else {}))
    plt.close(fig)

    fig, axs = plt.subplots(1,2,figsize=(13,5.6))
    vals = {k:[s['composition'].get(k,0)/150 for s in stages] for k in ['FS','FF','SS']}
    bottoms = [0.0]*9
    for typ,col in [('FS','#3975a8'),('FF','#d58336'),('SS','#bbc8d3')]:
        axs[0].bar(x,vals[typ],bottom=bottoms,label=typ,color=col,width=.72)
        bottoms=[a+b for a,b in zip(bottoms,vals[typ])]
    axs[0].set_title('Actual optimizer update composition (150 each)')
    axs[0].set_ylim(0,1); axs[0].yaxis.set_major_formatter(PercentFormatter(1)); axs[0].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.2))
    axs[0].set_ylabel('Share of updates')
    for i,s in enumerate(stages):
        st=s['scopes']['FS_F']; total=st['positive']; pm=st['positive_scalar_advantage_sum']
        count=st['types']['repeat_loop']['positive']+st['types']['max_steps']['positive']
        mass=st['types']['repeat_loop']['positive_scalar_advantage_sum']+st['types']['max_steps']['positive_scalar_advantage_sum']
        axs[1].bar(i-.18,count/total,width=.34,color='#d58336',label='Occurrence share' if i==0 else None)
        axs[1].bar(i+.18,mass/pm,width=.34,color='#8a62a1',label='Unweighted scalar advantage share' if i==0 else None)
    axs[1].set_title('repeat_loop + max_steps among positive FS/F signals')
    axs[1].yaxis.set_major_formatter(PercentFormatter(1)); axs[1].set_ylabel('Share within positive FS/F signals')
    axs[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=8)
    for ax in axs:
        ax.set_xticks(x,[s['stage'].replace('_','\n',1).replace('_','–') for s in stages],fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.text(.015,.015,'Scalar sums use max(R − group mean, 0), one value per trajectory; no token, coefficient, clipping or gradient weighting.',fontsize=9)
    fig.subplots_adjust(bottom=.28,top=.88,left=.07,right=.98,wspace=.25)
    for ext in ['png','svg']: fig.savefig(OUT/'figures'/f'composition_and_scalar_shares.{ext}',dpi=180, **({'metadata': {'Date': None}} if ext == 'svg' else {}))
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    inputs={}
    for stage in STAGES:
        for name in ['groups.jsonl','advantages.jsonl','training_diagnostics.jsonl','certification.jsonl','manifest.json'] + (['canonical_chain.json'] if (BASE/stage/'canonical_chain.json').is_file() else []):
            p=BASE/stage/name; assert p.is_file()
            inputs[str(p.relative_to(ROOT)).replace('\\','/')]={'sha256':sha(p),'bytes':p.stat().st_size}
    if (OUT/'source_manifest.json').exists(): assert read(OUT/'source_manifest.json') == inputs, 'Inputs changed; do not silently overwrite a frozen study'
    else: save(OUT/'source_manifest.json',inputs)
    all_rows,all_groups,stages=[],[],[]
    for stage in STAGES:
        aa,gs,st=audit_stage(stage); all_rows+=aa; all_groups+=gs; stages.append(st)
    assert len(all_rows)==10800 and len(all_groups)==2700
    aggs={}
    for key in ['all','A','B','C','351_500','501_650','651_800']:
        use=lambda x: key=='all' or x['stage'][0]==key or x['stage'][2:]==key
        rr=[a for a in all_rows if use(a)]; gg=[g for g in all_groups if use(g)]
        aggs[key]={s:summarize([a for a in rr if in_scope(a,s)],[g for g in gg if in_scope(g,s)]) for s in SCOPES}
    for stage in stages:
        st=stage['scopes']['FS_F']
        assert st['groups']==stage['composition']['FS'] and st['trajectories']==st['groups']*4
        assert st['positive_native_success']==0
    # Preserve all positive loop/max_steps occurrences and all four group rewards.
    # These are numerical examples, not semantic case reviews or action blame.
    lookup={(g['stage'],g['update'],g['uid']):g for g in all_groups}
    rowgroups=defaultdict(list)
    for a in all_rows: rowgroups[(a['stage'],a['update'],a['uid'])].append(a)
    cases=[]
    for key,rr in sorted(rowgroups.items()):
        if not in_scope(rr[0],'FS_F'): continue
        selected=[a['instance_id'] for a in rr if a['original_advantage']>EPS and a['reward_type'] in ['repeat_loop','max_steps']]
        if not selected: continue
        if any(a['reward_type']=='repeat_loop' and a['original_advantage']>EPS for a in rr):
            assert any(a['reward_type']=='wrong_purchase' for a in rr)
        cases.append({'stage':key[0],'update':key[1],'uid':key[2],'task_id':lookup[key]['task_id'],
                      'positive_loop_or_max_steps_instance_ids':selected,'trajectories':rr})
    save(OUT/'positive_loop_max_steps_groups.json',cases)
    save(OUT/'trajectory_sign_index.json',all_rows)
    result={'epsilon':EPS,'stage_order':STAGES,'stages':stages,'aggregates':aggs,
            'total_actual_updates':1350,'total_consumed_groups':2700,'total_consumed_trajectories':10800,
            'loop_max_positive_FS_F_groups':len(cases)}
    save(OUT/'results.json',result)
    save(OUT/'validation.json',{'status':'passed','stages':{s['stage']:s['validation'] for s in stages},
         'raw_optimizer_joined_rows':10800,'all_groups_checked':2700,'all_trajectories_checked':10800,
         'source_manifest_sha256':sha(OUT/'source_manifest.json'),
         'script_sha256':sha(Path(__file__))})
    md=['# 方案二完整计算表','', '所有计数均为实际参与更新的轨迹出现次数；不是独立任务数或梯度贡献。', '',
        '## 九阶段批次组成与FS/F正优势类型','',
        '|阶段|FS/FF/SS更新数|FS/F轨迹数|正优势总数|partial|repeat_loop|max_steps|wrong|loop+max占正优势条数|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in stages:
        st=s['scopes']['FS_F']; t=st['types']; c=s['composition']
        md.append(f"|{s['stage']}|{c['FS']}/{c['FF']}/{c['SS']}|{st['trajectories']}|{st['positive']}|{t[TYPES[0]]['positive']}|{t[TYPES[1]]['positive']}|{t[TYPES[2]]['positive']}|{t[TYPES[3]]['positive']}|{pct(t[TYPES[1]]['positive']+t[TYPES[2]]['positive'],st['positive'])}|")
    for scope,title in [('FS_F','FS批次的F组（主分析）'),('FF_F','FF批次的F组（对照）'),('all_F','全部F组')]:
        md += ['', '## '+title,'', '|终止类型|总条数|正优势|负优势|数值零|类型内部正优势占比|占全部正优势条数|占未加权正优势标量和|',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        st=aggs['all'][scope]
        for typ in TYPES:
            t=st['types'][typ]
            md.append(f"|{typ}|{t['occurrences']}|{t['positive']}|{t['negative']}|{t['numerical_zero']}|{pct(t['positive'],t['occurrences'])}|{pct(t['positive'],st['positive'])}|{pct(t['positive_scalar_advantage_sum'],st['positive_scalar_advantage_sum'])}|")
    md += ['','## 每阶段主分析的标量和及正负覆盖','',
           '|阶段|FS/F正优势|FS/F负优势|正优势且utility<0|loop正/负|未加权正优势和|loop+max标量和占比|至少含一条loop/max正优势的F组|',
           '|---|---:|---:|---:|---|---:|---:|---:|']
    for s in stages:
        st=s['scopes']['FS_F']; t=st['types']; m=t['repeat_loop']['positive_scalar_advantage_sum']+t['max_steps']['positive_scalar_advantage_sum']
        ng=sum(c['stage']==s['stage'] for c in cases)
        md.append(f"|{s['stage']}|{st['positive']}|{st['negative']}|{st['positive_utility_below_zero']}|{t['repeat_loop']['positive']}/{t['repeat_loop']['negative']}|{st['positive_scalar_advantage_sum']:.9f}|{pct(m,st['positive_scalar_advantage_sum'])}|{ng}|")
    md += ['','## 各实验组汇总（每组450次实际更新）','',
           '|实验组|FS/F组数|FS/F正优势|partial|loop|max|loop+max条数占比|loop+max标量和占比|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in 'ABC':
        st=aggs[arm]['FS_F']; t=st['types']; n=t['repeat_loop']['positive']+t['max_steps']['positive']; m=t['repeat_loop']['positive_scalar_advantage_sum']+t['max_steps']['positive_scalar_advantage_sum']
        md.append(f"|{arm}|{st['groups']}|{st['positive']}|{t[TYPES[0]]['positive']}|{t[TYPES[1]]['positive']}|{t[TYPES[2]]['positive']}|{pct(n,st['positive'])}|{pct(m,st['positive_scalar_advantage_sum'])}|")
    (OUT/'完整计算表.md').write_text('\n'.join(md)+'\n',encoding='utf-8',newline='\n')
    write_figures(stages)
    output_hashes={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ['artifact_manifest.json','方案二_九阶段全失败组信号类型分析报告.md','README.md','protocol.md']}
    save(OUT/'artifact_manifest.json',{'script_sha256':sha(Path(__file__)),'outputs':output_hashes})
    print(json.dumps({'totals':{k:result[k] for k in ['total_actual_updates','total_consumed_groups','total_consumed_trajectories','loop_max_positive_FS_F_groups']},
                      'main':aggs['all']['FS_F'],'all_F':aggs['all']['all_F'],
                      'arm_counts':{a:{'groups':aggs[a]['FS_F']['groups'],'positive':aggs[a]['FS_F']['positive']} for a in 'ABC'}},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
