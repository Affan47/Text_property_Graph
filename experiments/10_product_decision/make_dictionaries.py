"""PD01 product dictionaries, each built only from CVEs earlier than the CVEs it is applied to (rolling origin).

  dict_f1   product names from the NVD CPE lines of fold-1 assessment CVEs  -> applied to fold 2 (development)
                                                                              and, in sample, to fold 1 (self-inclusion check)
  dict_f12  the same from folds 1 and 2                                      -> applied to fold 3 (confirmation)

A name is kept when at least half of the training descriptions that contain it (word-bounded, case-insensitive) list it
among their CPEs (answer_key.build_dictionary). Fold 1's assessment CVEs lie in fold 2's optimization/selection roles and
folds 1-2's in fold 3's, so each dictionary precedes the fold it is tested on. No test-split record is involved.

    python -B -W ignore make_dictionaries.py
"""
import gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK


def main():
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    cves = sorted(key); texts = AK.descriptions(cves)
    os.makedirs(f'{HERE}/dictionaries', exist_ok=True)
    for name, folds in (('dict_f1', (1,)), ('dict_f12', (1, 2))):
        train = [c for c in cves if key[c]['fold'] in folds]
        names, stats = AK.build_dictionary(key, texts, train)
        dropped = sorted(((n, s) for n, s in stats.items() if s[1] < 0.5), key=lambda x: -x[1][0])
        json.dump({'built_from_folds': folds, 'n_train_cves': len(train), 'names': names, 'n_candidates_seen_in_text': len(stats),
                   'dropped_examples': dropped[:60]}, open(f'{HERE}/dictionaries/{name}.json', 'w'), indent=1)
        print(name, 'folds', folds, len(train), 'CVEs:', len(names), 'names kept of', len(stats), '; top dropped', dropped[:8])
    old = json.load(open(f'{B4}/dictionary.json'))['names']
    new = json.load(open(f'{HERE}/dictionaries/dict_f12.json'))['names']
    print('dict_f12 identical to 07_tpg_v4/dictionary.json:', old == new)


if __name__ == '__main__':
    main()
