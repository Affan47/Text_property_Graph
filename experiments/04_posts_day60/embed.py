"""LA03 step 1: re-encode multisource training texts with frozen SecureBERT 2.0, three matched variants.

Texts come from the project's model inputs (04_data/05_shared_architecture_inputs/02_previous_multisource_v1/
predictor_inputs.json.gz): the description document (D) and the accepted post documents (M), in their saved order.
Each M document is matched to its dated post in the base file. Variants:
  D          description only
  DM_all     description + all accepted posts
  DM_day60   description + accepted posts dated strictly before publication + 60 days
Encoding (identical for all variants): documents joined with a blank line, tokenized without special tokens, cut into
consecutive windows of 1,022 tokens, each wrapped in [CLS] ... [SEP]; the vector is the mean of the last hidden states
of all content tokens. This is a matched re-encoding, not the project's spaCy-token pooling.
Writes vectors.npz and post_audit.csv into this folder. Training-role CVEs only; no validation or test text.
"""
import json, gzip, os, collections
from datetime import date, timedelta
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
INPUTS = ROOT + '/EPSS_TPG/04_data/05_shared_architecture_inputs/02_previous_multisource_v1/predictor_inputs.json.gz'
BASE = ROOT + '/SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json'
SNAP = os.path.expanduser('~/.cache/huggingface/hub/models--cisco-ai--SecureBERT2.0-base/snapshots/7f7c16d1b2316c5046759667ed97f527aa1b7709')
WIN = 1022


def texts():
    raw = {r['cve']: r for r in json.load(open(BASE))}
    out, audit = {}, []
    for x in json.load(gzip.open(INPUTS)):
        if x['split'] != 'train': continue
        r = raw[x['cve']]; pub = date.fromisoformat(r['published_date'])
        by = collections.defaultdict(list)
        for p in r.get('social_media_posts') or []: by[(p.get('post') or '').strip()].append(p)
        d = [doc['text'] for doc in x['documents'] if doc['source'] == 'D']
        m_all, m_early = [], []
        for doc in x['documents']:
            if doc['source'] != 'M': continue
            p = by[(doc['text'] or '').strip()][0]
            off = (date.fromisoformat(p['date'][:10]) - pub).days
            m_all.append(doc['text'])
            if off < 60: m_early.append(doc['text'])
            audit.append(dict(cve=x['cve'], platform=p['platform'], date=p['date'][:10], offset=off, kept=off < 60, chars=len(doc['text'])))
        out[x['cve']] = {'D': d, 'DM_all': d + m_all, 'DM_day60': d + m_early, 'n_m_all': len(m_all), 'n_m_day60': len(m_early)}
    return out, pd.DataFrame(audit)


@torch.no_grad()
def encode(model, tok, docs, device):
    ids = tok('\n\n'.join(docs), add_special_tokens=False)['input_ids']
    if not ids: return np.zeros(768, np.float32), 0
    total, count = torch.zeros(768, dtype=torch.float64, device=device), 0
    for i in range(0, len(ids), WIN):
        w = [tok.cls_token_id] + ids[i:i + WIN] + [tok.sep_token_id]
        h = model(input_ids=torch.tensor([w], device=device)).last_hidden_state[0, 1:-1]
        total += h.double().sum(0); count += h.shape[0]
    return (total / count).float().cpu().numpy(), len(ids)


def main():
    t, audit = texts(); audit.to_csv(f'{HERE}/post_audit.csv', index=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModel.from_pretrained(SNAP, local_files_only=True, attn_implementation='eager').to(device).eval()
    cves = sorted(t); vec = {k: np.zeros((len(cves), 768), np.float32) for k in ('D', 'DM_all', 'DM_day60')}; ntok = {k: [] for k in vec}
    cache = {}
    for i, c in enumerate(cves):
        for k in vec:
            key = tuple(t[c][k])
            if key not in cache: cache[key] = encode(model, tok, t[c][k], device)
            vec[k][i], n = cache[key]; ntok[k].append(n)
        if i % 500 == 0: print(f'{i}/{len(cves)} encoded', flush=True)
    np.savez(f'{HERE}/vectors.npz', cve=np.array(cves), **vec, n_m_all=np.array([t[c]['n_m_all'] for c in cves]),
             n_m_day60=np.array([t[c]['n_m_day60'] for c in cves]), **{f'tokens_{k}': np.array(v) for k, v in ntok.items()})
    print('CVEs', len(cves), '| tokens D/DM_all/DM_day60:', {k: int(np.sum(v)) for k, v in ntok.items()},
          '| CVEs keeping >=1 post:', int((np.array([t[c]['n_m_day60'] for c in cves]) > 0).sum()), 'of', int((np.array([t[c]['n_m_all'] for c in cves]) > 0).sum()))


if __name__ == '__main__':
    main()
