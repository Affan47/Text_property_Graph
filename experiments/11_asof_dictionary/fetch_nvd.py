"""AD01 source data: NVD change history and CVE records up to the last record to be built (2023-01-02).

Two public NVD API 2.0 endpoints, no API key, one request at a time, at least 6.5 s between request starts (NVD's public
limit is 5 requests per rolling 30 s):
  history  /rest/json/cvehistory/2.0  every change event created 2007-01-01 .. 2023-01-02 (all event types; the CPE lines
           are filtered locally), windows of at most 120 days, 5,000 events per page
  cves     /rest/json/cves/2.0        every CVE published 1988-01-01 .. 2023-01-02 (descriptions; current configurations
           for CVEs analysed before the history starts), windows of at most 120 days, 2,000 CVEs per page

Nothing dated after 2023-01-02 is requested, so no record of the official validation (2024) or test (2025-2026) periods
is downloaded. Each page is stored gzip-compressed with a receipt (URL, HTTP status, SHA-256 of the raw body, UTC times,
totalResults). Rerunning skips pages that already have a good receipt, so the fetch can be resumed.

    python -B -W ignore fetch_nvd.py [history|cves|all]
"""
import datetime as dt, gzip, hashlib, json, os, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'nvd')
END = dt.datetime(2023, 1, 2, 23, 59, 59, 999000)
SPACING, TIMEOUT, AGENT = 6.5, 240, 'research-client'
KINDS = {
    'history': ('https://services.nvd.nist.gov/rest/json/cvehistory/2.0', 'changeStartDate', 'changeEndDate', 5000,
                dt.datetime(2007, 1, 1), 'cveChanges'),
    'cves': ('https://services.nvd.nist.gov/rest/json/cves/2.0', 'pubStartDate', 'pubEndDate', 2000,
             dt.datetime(1988, 1, 1), 'vulnerabilities'),
}
_last = [0.0]


def fmt(t): return t.strftime('%Y-%m-%dT%H:%M:%S.') + f'{t.microsecond // 1000:03d}'
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()


def windows(start):
    a = start
    while a <= END:
        b = min(a + dt.timedelta(days=120) - dt.timedelta(milliseconds=1), END)
        yield a, b
        a = b + dt.timedelta(milliseconds=1)


def get(url):
    for attempt in range(8):
        wait = SPACING - (time.time() - _last[0])
        if wait > 0: time.sleep(wait)
        _last[0] = time.time(); started = now()
        try:
            req = urllib.request.Request(url, headers={'User-Agent': AGENT, 'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                body = r.read(); status = r.status
            json.loads(body)
            return body, status, started, attempt
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, OSError) as e:
            status = getattr(e, 'code', None)
            delay = min(30 * 2 ** attempt, 600)
            print(f'  retry {attempt + 1} after {type(e).__name__} {status}: sleeping {delay}s', flush=True)
            time.sleep(delay)
    raise RuntimeError(f'failed after 8 attempts: {url}')


def fetch(kind):
    base, p0, p1, per, start, items = KINDS[kind]
    d = os.path.join(OUT, kind); os.makedirs(d, exist_ok=True)
    total_items = 0
    for a, b in windows(start):
        index, total = 0, None
        while total is None or index < total:
            stem = f'{a:%Y%m%d}_{index:07d}'
            rec_path, body_path = f'{d}/{stem}.receipt.json', f'{d}/{stem}.json.gz'
            if os.path.exists(rec_path) and os.path.exists(body_path):
                rec = json.load(open(rec_path))
                if rec['http_status'] == 200:
                    total = rec['totalResults']; index += rec['n_items']; total_items += rec['n_items']
                    if rec['n_items'] == 0: break
                    continue
            url = f'{base}?{p0}={fmt(a)}&{p1}={fmt(b)}&resultsPerPage={per}&startIndex={index}'
            body, status, started, attempt = get(url)
            j = json.loads(body)
            total = j['totalResults']; n = len(j.get(items, []))
            with gzip.open(body_path + '.tmp', 'wb') as f: f.write(body)
            os.replace(body_path + '.tmp', body_path)
            rec = {'url': url, 'http_status': status, 'body_sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body),
                   'started_at': started, 'finished_at': now(), 'retries': attempt, 'credentials_sent': False,
                   'window': [fmt(a), fmt(b)], 'startIndex': index, 'totalResults': total, 'n_items': n}
            json.dump(rec, open(rec_path + '.tmp', 'w'), indent=1); os.replace(rec_path + '.tmp', rec_path)
            total_items += n
            print(f'{kind} {fmt(a)[:10]}..{fmt(b)[:10]} start {index:6d}: {n} of {total} ({len(body) / 1e6:.1f} MB)', flush=True)
            index += n
            if n == 0:
                if index < total: print(f'  WARNING: empty page at {index} of {total}', flush=True)
                break
    print(f'{kind} done: {total_items} items', flush=True)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for k in (('history', 'cves') if which == 'all' else (which,)):
        fetch(k)
    print('AD01 fetch complete', now(), flush=True)
