"""MT01 step 1b: the v5ad graph cache for the multisource roles (train, validation, test), views D, DM, DU and DMU as of
Day 60, and the packs.

The builder is FR01's (12_full_rebuild/rebuild.py), imported and pointed at this folder's cache; nothing in it changes.
Stages (resumable; each refuses to overwrite a finished object):
  plan     cache/plan.json.gz, cache/variants/{01_D,04_DM,05_DU,06_DMU}/index.json, cache/plan_lock.json from data/entries.json.gz.
           Uses the FR01 processing identity. The record day is the NVD publication day, raised to 2021-12-06 (AD01
           timeline start) for the 97 train CVEs published earlier. Days after the timeline's last change get its last names.
  link     hard-links a KV01/FR01 object only when all of these match:
             - the content key (same CVE, split, text, spans and processing identity);
             - the record day in its graph receipt;
             - the encoder identity.
           These are 808 multisource train CVEs that are also Reddit train CVEs with the same description.
  graphs   rebuild.stage_graphs (CPU workers)
  embed    rebuild.stage_embed: frozen SecureBERT 2.0, cuda, 8 threads; must equal FR01's encoder identity
  verify   rebuild.stage_verify with embeddings
  pack     data/{D,DM,DU,DMU}/ in TF01/FR01's packed format (prepare_train), all roles. The edge-label vocabularies are
           counted on TRAIN objects only; unseen labels fall into the 'other' slot. The label/type mapping is checked on all objects.
  topics   GN01 TOPIC overlay (pack_topics.one: mean token vector of the matching lemma) -> topics/v5_{view}_{rows,vec}.npy

    python -B -W ignore build_ms.py plan
    python -B -W ignore build_ms.py link
    python -B -W ignore build_ms.py graphs --workers 40
    python -B -W ignore build_ms.py embed --device cuda
    python -B -W ignore build_ms.py verify --workers 40
    python -B -W ignore build_ms.py pack --workers 40
    python -B -W ignore build_ms.py topics --workers 40
"""
import argparse, json, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/12_full_rebuild'))
import rebuild as RB
from tpg_combined_v1.common import read, sha, digest, require, check_files, VARIANTS

SCHEMA = 'mt01_v5ad_compact_v1'
CACHE = HERE / 'cache'
FR = ROOT / 'experiments/12_full_rebuild/cache'
KV = ROOT / 'experiments/20_kev_classification/cache'          # FR01 objects + KV01's new Reddit objects
MSPROD = ROOT / 'EPSS_TPG/01_tpg/05_workspace/02_previous_multisource/01_combined_securebert2_v3/full'
VIEWS = {'D': '01_D', 'DM': '04_DM', 'DU': '05_DU', 'DMU': '06_DMU'}
REL_KEEP = ['HAS_VERSION', 'MENTION_OF', 'OTHER']
RB.CACHE, RB.HERE, RB.VIEWS = CACHE, HERE, list(VIEWS.values())       # FR01 stages now work on this cache

# The production validator (tpg_combined_v2.validation.validate_entry) starts with a no-test guard. This study scores
# the test split in the same run as training (it is never used for any choice), so the guard is lifted here only:
# a test entry is checked as if its split were 'validation'; every text/span/hash check runs unchanged. The split never
# enters the graph (metadata holds text, spans and processing identity), so graphs do not depend on it. EPSS_TPG unchanged.
from tpg_combined_v2 import validation as _VAL
_production_validate_entry = _VAL.validate_entry


def _validate_entry_mt01(entry):
    _production_validate_entry({**entry, 'split': 'validation'} if entry.get('split') == 'test' else entry)


_VAL.validate_entry = _validate_entry_mt01


def load_plan():
    check_files(CACHE, read(CACHE / 'plan_lock.json')['files'])
    plan = read(CACHE / 'plan.json.gz')
    require(plan['schema'] == SCHEMA and plan['processing'] == RB.processing(), 'Graph code or inputs changed: use a new cache')
    return plan


RB.load_plan = load_plan


def stage_plan():
    E = read(HERE / 'data/entries.json.gz'); roles = read(HERE / 'data/roles.json')
    proc = RB.processing(); pid = digest(proc); require(E['processing_identity'] == pid, 'entries made with another processing identity')
    prod = read(MSPROD / 'plan.json.gz')['entries']; prod_pid = {e['processing_identity'] for e in prod.values()}
    require(len(prod_pid) == 1, 'production plan identity'); prod_pid = prod_pid.pop()
    role = {c: s for s in roles for c in roles[s]}
    entries, parent, variants = {}, {}, {}
    for view, folder in VIEWS.items():
        rows = {}
        for c in sorted(role):
            e = E['entries'][view][c]; require(e['cve'] == c and e['split'] == role[c] and e['processing_identity'] == pid, f'entry {c}')
            k = digest(e); entries[k] = e
            pk = digest({**e, 'processing_identity': prod_pid}); parent[k] = pk if pk in prod else None
            mask = {s: any(sp['source'] == s for sp in e['spans']) for s in 'DMGN'}
            rows[c] = {'object_key': k, 'source_mask': mask, 'split': role[c], 'all_requested_sources_present': all(mask[s] for s in VARIANTS[view])}
        variants[folder] = rows
    days = {c: E['record_days'][c] for c in sorted(role)}
    plan = {'schema': SCHEMA, 'processing': proc, 'entries': entries, 'parent_keys': parent, 'record_days': days,
            'records': sorted(role), 'views': list(VIEWS.values()), 'roles': {s: len(v) for s, v in roles.items()},
            'record_day_rule': 'NVD publication day, raised to 2021-12-06 (AD01 timeline start) when earlier',
            'asof_rule': ('only text available by Day 60 (publication + 60 days): posts dated before Day 60; a G/N summary only '
                          'if every URL of that kind was in NVD by Day 60 and it has usable content (nocontent.py; prepare_ms.py)')}
    payload = {'plan.json.gz': plan, **{f'variants/{f}/index.json': rows for f, rows in variants.items()}}
    if (CACHE / 'plan_lock.json').exists():
        require(load_plan() == plan, 'Existing plan differs'); print('plan reproduced:', CACHE); return
    for name, value in payload.items():
        if (CACHE / name).exists(): require(read(CACHE / name) == value, f'Conflicting partial plan file {name}')
        else: RB.create(CACHE / name, value)
    RB.create(CACHE / 'plan_lock.json', {'files': {n: sha(CACHE / n) for n in payload}})
    reuse = sum(1 for k in entries if (KV / 'objects' / k).exists())
    print(f'plan: {len(role):,} records, {len(entries):,} objects ({reuse:,} with a KV01/FR01 object of the same key, '
          f'{sum(v is not None for v in parent.values()):,} equal to a production multisource v3 entry); {CACHE}')


def stage_link():
    plan = load_plan(); pid_sha = digest(plan['processing']); ident = read(FR / 'encoder_identity.json')
    require(read(KV / 'encoder_identity.json') == ident, 'KV01 encoder identity differs from FR01')
    ip = CACHE / 'encoder_identity.json'
    if ip.exists(): require(read(ip) == ident, 'encoder identity differs from FR01')
    else: RB.create(ip, ident)
    n = skip = other_day = 0
    for k in sorted(plan['entries']):
        src, dst = KV / 'objects' / k, CACHE / 'objects' / k
        if not src.exists(): continue
        if dst.exists(): skip += 1; continue
        g = read(src / 'graph_receipt.json')
        require(g['entry_sha256'] == k and g['processing_sha256'] == pid_sha and (src / 'embedding_receipt.json').exists(), f'KV01 object {k}')
        if g['record_day'] != plan['record_days'][plan['entries'][k]['cve']]: other_day += 1; continue   # built with another dictionary day
        check_files(src, g['files'])
        tmp = CACHE / '.staging' / f'link-{k}'; tmp.mkdir(parents=True)
        for f in src.iterdir(): os.link(f, tmp / f.name)
        dst.parent.mkdir(parents=True, exist_ok=True); tmp.rename(dst); n += 1
    print(f'linked {n:,} KV01/FR01 objects ({skip:,} already linked, {other_day:,} same key but another record day: rebuilt)')


def stage_pack(workers):
    sys.path.insert(0, str(ROOT / 'experiments/06_tpg_fixed'))
    import prepare as TF
    TF.CACHE = str(CACHE)
    roles = read(HERE / 'data/roles.json'); role = {c: s for s in roles for c in roles[s]}
    for view, folder in VIEWS.items():
        idx = read(CACHE / f'variants/{folder}/index.json'); keys = {c: idx[c]['object_key'] for c in sorted(role)}
        out = HERE / f'data/{view}'; os.makedirs(out, exist_ok=True)
        uniq = sorted(set(keys.values())); train_obj = {keys[c] for c in roles['train']}
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex: res = list(ex.map(TF.one, uniq, chunksize=16))
        nptr = np.cumsum([0] + [len(r['x']) for r in res]); eptr = np.cumsum([0] + [r['ei'].shape[1] for r in res])
        print(view, 'objects', len(res), 'nodes', nptr[-1], 'edges', eptr[-1], f'{(time.time() - t0) / 60:.1f} min', flush=True)
        np.save(out / 'x.npy', np.concatenate([r['x'] for r in res]))
        for name in ('subtype', 'token', 'emb', 'src', 'et'): np.save(out / f'{name}.npy', np.concatenate([r[name] for r in res]))
        np.save(out / 'ei.npy', np.concatenate([r['ei'] for r in res], axis=1)); np.save(out / 'f88.npy', np.concatenate([r['f88'] for r in res]))
        cols = list(zip(*[l for r in res for l in r['labels']]))
        cols_tr = list(zip(*[l for r in res if r['key'] in train_obj for l in r['labels']]))
        vocab = {}
        for j, name in enumerate(('label', 'dep', 'srl', 'rst', 'prep', 'rel', 'vop', 'pol', 'mod')):
            keep = [k for k, _ in Counter(cols_tr[j]).most_common() if k is not None]
            if name == 'prep': keep = keep[:30]
            if name == 'rel': keep = REL_KEEP
            vocab[name] = keep
            m = {k: i + 1 for i, k in enumerate(keep)}            # 0 = absent
            vals = [m.get(c, m.get('OTHER', len(keep) + 1) if (name == 'rel' and c is not None) else (len(keep) + 1 if c is not None else 0)) for c in cols[j]]
            np.save(out / f'lab_{name}.npy', np.asarray(vals, np.int16))
        np.save(out / 'lab_agent.npy', np.asarray(cols[9], np.int8))
        json.dump({'objects': [r['key'] for r in res], 'node_ptr': nptr.tolist(), 'edge_ptr': eptr.tolist(), 'vocab': vocab,
                   'vocab_fitted_on': f'train objects only ({len(train_obj):,})', 'cve_to_object': keys,
                   'cache': 'experiments/24_mt01_multisource_tpg/cache'}, open(out / 'index.json', 'w'))
        pairs = Counter(zip(cols[0], np.concatenate([r['et'] for r in res]).tolist())); by = {}
        for (lab, t), n in pairs.items(): by.setdefault(lab, set()).add(t)
        require(all(len(s) == 1 for s in by.values()), f'edge label/type mapping not one-to-one: {by}')
        json.dump({k: next(iter(s)) for k, s in by.items()}, open(out / 'label_to_type.json', 'w'))
        unseen = {n: sum(1 for c in set(cols[j]) if c is not None and c not in vocab[n]) for j, n in enumerate(('label', 'dep', 'srl', 'rst', 'prep', 'vop', 'pol', 'mod'))}
        print(view, 'vocab sizes', {k: len(v) for k, v in vocab.items()}, 'label values outside the train vocabulary', unseen, flush=True)
        del res


def stage_topics(workers):
    sys.path.insert(0, str(ROOT / 'experiments/14_gnn_redesign'))
    import pack_topics as PT
    os.makedirs(HERE / 'topics', exist_ok=True); out = []
    for view in VIEWS:
        d = HERE / f'data/{view}'; idx = json.load(open(d / 'index.json'))
        PT.JOB.update(pack=str(d), root=str(CACHE), keys=idx['objects'], nptr=idx['node_ptr'])
        with ProcessPoolExecutor(workers) as ex: res = list(ex.map(PT.one, range(len(idx['objects'])), chunksize=32))
        rows = np.asarray([r for x in res for r in x[0]], np.int64); vecs = np.asarray([v for x in res for v in x[1]], np.float32).reshape(-1, 768)
        s = dict(view=view, topic_nodes=int(sum(x[2] + x[3] + x[4] for x in res)), matched_same_document=int(sum(x[2] for x in res)),
                 matched_other_document=int(sum(x[3] for x in res)), unmatched=int(sum(x[4] for x in res)))
        np.save(HERE / f'topics/v5_{view}_rows.npy', rows); np.save(HERE / f'topics/v5_{view}_vec.npy', vecs)
        x = np.load(d / 'x.npy', mmap_mode='r'); require((np.asarray(x[np.sort(rows)], np.float32)[:, 12] == 1).all(), 'overlay rows are not TOPIC nodes')
        print(s, flush=True); out.append(s)
    json.dump(out, open(HERE / 'topics/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'link', 'graphs', 'embed', 'verify', 'pack', 'topics'])
    ap.add_argument('--workers', type=int, default=40); ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    if a.stage == 'plan': stage_plan()
    elif a.stage == 'link': stage_link()
    elif a.stage == 'graphs': RB.stage_graphs(a.workers, a.limit)
    elif a.stage == 'embed':
        require(a.device == 'cuda' and a.threads == 8, 'FR01 encoder identity is cuda with 8 threads')
        RB.stage_embed(a.device, a.threads, a.limit)
    elif a.stage == 'verify': RB.stage_verify(True, a.workers)
    elif a.stage == 'pack': stage_pack(a.workers)
    else: stage_topics(a.workers)
