#!/usr/bin/env python3
"""Reconstruct STAR50 from its published initial list and exchange changes."""
import json
from pathlib import Path
import re
import zipfile
import pandas as pd
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'data/unified_2020_2026m5/membership/sse_announcements'

def section_codes(text):
    text=re.sub(r'\s+',' ',text)
    section=re.search(r'科创50\s*指数样本调整名单[：:]?(.*?)(?:科创50\s*指数备选名单|$)',text)
    return [] if not section else re.findall(r'\b(?:688|689)\d{3}\b',section[1])

def main():
    initial=pd.read_excel(CACHE/'1e710951ab8d4f0997e3737eee6ebc86.xlsx',header=None,dtype=str)
    members=set(initial.iloc[1:,3].str.zfill(6));assert len(members)==50
    states=[(pd.Timestamp('2020-07-23'),set(members))];events=[]
    for path in sorted(CACHE.glob('c_*.shtml')):
        soup=BeautifulSoup(path.read_text(),'html.parser').select_one('.allZoom')
        if soup is None:continue
        text=soup.get_text(' ',strip=True)
        if '科创50' not in text:continue
        dates=re.findall(r'(20\d{2})年(\d{1,2})月(\d{1,2})日(收(?:市|盘)后)?',text)
        if len(dates)<2:continue
        year,month,day,after_close=dates[0]
        effective=pd.Timestamp(f'{year}-{month}-{day}')+(pd.Timedelta(days=1) if after_close else pd.Timedelta(0))
        if effective<=states[0][0] or effective>pd.Timestamp('2026-05-31'):continue
        codes=[]
        for tag in soup.find_all(['p']):
            if re.search(r'科创50\s*指数样本调整名单',tag.get_text()):
                table=tag.find_next('table')
                if table is not None:
                    codes=section_codes('科创50指数样本调整名单 '+table.get_text(' ',strip=True))
                break
        if not codes:
            for link in soup.select('a[href]'):
                name=link['href'].split('/')[-1];file=CACHE/name
                if file.suffix=='.pdf' and file.with_suffix('.txt').exists():
                    codes=section_codes(file.with_suffix('.txt').read_text())
                elif file.suffix=='.pdf' and file.exists():
                    import pdfplumber
                    with pdfplumber.open(file) as document:
                        extracted='\n'.join(page.extract_text() or '' for page in document.pages)
                    file.with_suffix('.txt').write_text(extracted)
                    codes=section_codes(extracted)
                elif file.suffix in ['.wps','.docx'] and file.exists():
                    with zipfile.ZipFile(file) as z:
                        codes=section_codes(BeautifulSoup(z.read('word/document.xml'),'xml').get_text(' ',strip=True))
                if codes:break
        if not codes:
            if '科创50指数样本无变动' in text:
                events.append({'date':str(effective.date()),'source':path.name,'removed':[],'added':[]})
            continue
        if len(codes)%2:raise ValueError(f'{path}: unpaired security codes')
        removed=set(codes[::2]);added=set(codes[1::2])
        if not removed<=members:raise ValueError(f'{path}: removal not in previous membership: {removed-members}')
        if added&members:raise ValueError(f'{path}: addition already present: {added&members}')
        if effective<=states[-1][0]:raise ValueError(f'{path}: duplicated/unsorted effective date')
        members=(members-removed)|added
        if len(members)!=50:raise ValueError(f'{path}: {len(members)} members')
        states.append((effective,set(members)))
        events.append({'date':str(effective.date()),'source':path.name,'removed':sorted(removed),'added':sorted(added)})
    quarters={str(pd.Period(x['date'],freq='Q')) for x in events}
    expected={str(q) for q in pd.period_range('2020Q3','2026Q1',freq='Q')}
    if quarters!=expected:raise ValueError(f'Missing adjustment quarters: {sorted(expected-quarters)}')
    rows=[]
    for i,(start,members) in enumerate(states):
        end=states[i+1][0]-pd.Timedelta(days=1) if i+1<len(states) else pd.Timestamp('2026-06-03')
        rows.extend({'asset':code+'.SS','start':str(start.date()),'end':str(end.date())} for code in sorted(members))
    output=CACHE.parent
    pd.DataFrame(rows).to_csv(output/'star50.csv',index=False)
    (output/'star50_source.json').write_text(json.dumps({'provider':'Shanghai Stock Exchange official announcements',
        'initial_source':'c_20200619_5130634.shtml','publication':'2020-07-23','events':events,
        'validation':'50 members after each change; every adjustment quarter accounted for',
        'after_close_semantics':'new interval begins on the following calendar day; execution additionally lags membership one session',
        'limitation':'Archive reconciliation covers quarterly notices; verify temporary changes against separate exchange notices.'},ensure_ascii=False,indent=2))
    print(len(states),'membership regimes',len(pd.DataFrame(rows).asset.unique()),'historical assets')

if __name__=='__main__':main()
