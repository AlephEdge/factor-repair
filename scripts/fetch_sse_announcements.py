#!/usr/bin/env python3
"""Cache the exchange's index announcements, including original attachments."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin
import requests

ROOT=Path(__file__).resolve().parents[1]
BASE='https://www.sse.com.cn'
CACHE=ROOT/'data/unified_2020_2026m5/membership/sse_announcements'

def fetch(url):
    path=CACHE/url.rsplit('/',1)[-1]
    if path.exists(): return path
    for i in range(4):
        try:
            r=requests.get(url,timeout=40);r.raise_for_status()
            path.write_bytes(r.content);return path
        except requests.RequestException:
            if i==3: raise
            time.sleep(i+1)

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    urls=[f'{BASE}/market/sseindex/diclosure/s_list'+('' if i==1 else f'_{i}')+'.shtml' for i in range(1,38)]
    with ThreadPoolExecutor(max_workers=4) as pool: pages=list(pool.map(fetch,urls))
    notices={}
    for path in pages:
        html=path.read_text(errors='replace')
        for link,title in re.findall(r'<a href="([^"]+)" title="([^"]+)"',html):
            date=re.search(r'c_(\d{8})_',link)
            if date and '20200101'<=date[1]<='20260531' and ('调整' in title or '科创板50' in title):
                notices[urljoin(BASE,link)]=title
    with ThreadPoolExecutor(max_workers=4) as pool: paths=list(pool.map(fetch,notices))
    attachments=set()
    for path in paths:
        html=path.read_text(errors='replace')
        for link in re.findall(r'href=["\']([^"\']+\.(?:pdf|xls|xlsx|wps|doc|docx))["\']',html,re.I):
            attachments.add(urljoin(BASE+ '/market/sseindex/diclosure/c/',link))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(fetch,sorted(attachments)): print(path.name,flush=True)
    (CACHE/'index.json').write_text(json.dumps({'notices':notices,'attachments':sorted(attachments)},ensure_ascii=False,indent=2))
    print(len(notices),'notices',len(attachments),'attachments',flush=True)

if __name__=='__main__':main()
