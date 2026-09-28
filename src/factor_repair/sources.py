"""Resumable source snapshots; provider errors never become empty market data."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class BaoStock:
    """Official API only. Host override is explicit and recorded in the manifest."""
    def __init__(self, host: str | None = None):
        import baostock as bs
        from baostock.common import contants
        self.bs = bs
        self.host = host or contants.BAOSTOCK_SERVER_IP
        # Fail before the SDK's long retry loop when the endpoint is unavailable.
        with socket.create_connection((self.host, contants.BAOSTOCK_SERVER_PORT), timeout=10):
            pass
        socket.setdefaulttimeout(20)
        contants.BAOSTOCK_SERVER_IP = self.host
        from baostock.util import socketutil
        self._socketutil = socketutil
        self._send_msg = socketutil.send_msg
        def guarded_send(message):
            connection = getattr(socketutil.context, 'default_socket', None)
            if connection is not None and not isinstance(connection, CheckedSocket):
                socketutil.context.default_socket = CheckedSocket(connection)
            return self._send_msg(message)
        socketutil.send_msg = guarded_send
        result = bs.login()
        if result.error_code != '0':
            socketutil.send_msg = self._send_msg
            raise OSError(f'BaoStock login: {result.error_code} {result.error_msg}')

    def query(self, method: str, **kwargs) -> pd.DataFrame:
        result = getattr(self.bs, method)(**kwargs)
        if result.error_code != '0':
            raise OSError(f'{method}: {result.error_code} {result.error_msg}')
        # The SDK get_data() still calls DataFrame.append on paginated replies.
        # Iterate its public row API instead; compatible with pandas 2/3.
        rows = []
        while result.error_code == '0' and result.next():
            rows.append(result.get_row_data())
        if result.error_code != '0':
            raise OSError(f'{method} pagination failed: {result.error_msg}')
        # next() can return False on a missing response without setting error_code.
        # A terminal successful pagination response is empty or a short page.
        from baostock.common.contants import BAOSTOCK_PER_PAGE_COUNT
        if len(getattr(result, 'data', [])) == BAOSTOCK_PER_PAGE_COUNT:
            raise OSError(f'{method}: pagination ended on a full page without a terminal response')
        return pd.DataFrame(rows, columns=result.fields)

    def close(self):
        try:
            self.bs.logout()
        finally:
            self._socketutil.send_msg = self._send_msg
            connection = getattr(self._socketutil.context, 'default_socket', None)
            if connection is not None:
                connection.close()


class CheckedSocket:
    """Protect the SDK's receive loop from spinning forever after peer EOF."""
    def __init__(self, connection):
        self.connection = connection

    def recv(self, size):
        data = self.connection.recv(size)
        if not data:
            raise ConnectionError('BaoStock server closed the connection before a complete response')
        return data

    def send(self, data):
        self.connection.sendall(data)
        return len(data)

    def __getattr__(self, name):
        return getattr(self.connection, name)


class Snapshot:
    def __init__(self, root: Path, specification: dict):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'manifest.json'
        if self.path.exists():
            self.manifest = json.loads(self.path.read_text())
            if self.manifest['specification'] != specification:
                raise ValueError('Snapshot specification changed; use a new directory')
        else:
            self.manifest = {'specification': specification, 'created_utc': datetime.now(timezone.utc).isoformat(),
                             'files': {}, 'status': 'collecting'}
            save_json(self.path, self.manifest)

    def fetch(self, key, query):
        path = self.root / f'{key}.csv'
        if key in self.manifest['files']:
            if not path.exists() or digest(path) != self.manifest['files'][key]['sha256']:
                raise ValueError(f'Snapshot corruption: {key}')
            return pd.read_csv(path, dtype=str, keep_default_na=False)
        frame = query()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
        self.manifest['files'][key] = {'sha256': digest(path), 'rows': len(frame)}
        save_json(self.path, self.manifest)
        return frame


def collect_baostock(root: Path, start: str, end: str, host: str | None = None, client=None):
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError('start must precede end')
    snapshot = Snapshot(root, {'provider': 'baostock', 'start': start, 'end': end,
                               'markets': ['csi300', 'csi500'], 'host': host or 'package_default',
                               'membership': 'daily dated query; use with one-session lag',
                               'adjustments': ['3:unadjusted', '1:back_adjusted']})
    owned = client is None
    snapshot.manifest['status'] = 'collecting'
    snapshot.manifest.pop('error', None)
    save_json(snapshot.path, snapshot.manifest)
    try:
        client = client or BaoStock(host)
        calendar = snapshot.fetch('calendar', lambda: client.query('query_trade_dates', start_date=start, end_date=end))
        dates = calendar.loc[calendar.is_trading_day == '1', 'calendar_date'].tolist()
        if len(dates) < 40:
            raise ValueError('Insufficient calendar coverage')
        basics = snapshot.fetch('securities', lambda: client.query('query_stock_basic'))
        if basics.empty or not {'code', 'ipoDate', 'outDate'} <= set(basics):
            raise ValueError('Missing listing/delisting metadata')
        universe = set()
        for market, method, expected in [('csi300', 'query_hs300_stocks', 300), ('csi500', 'query_zz500_stocks', 500)]:
            for i, date in enumerate(dates):
                frame = snapshot.fetch(f'membership/{market}/{date}', lambda d=date, m=method: client.query(m, date=d))
                if len(frame) != expected or frame.code.duplicated().any():
                    raise ValueError(f'{market} {date}: expected {expected} unique members, received {len(frame)}')
                update = pd.to_datetime(frame.updateDate, errors='raise')
                if (update > pd.Timestamp(date)).any():
                    raise ValueError(f'{market} {date}: provider returned future constituent snapshot')
                universe.update(frame.code)
                if i % 100 == 0:
                    print(f'{market} membership {i + 1}/{len(dates)}', flush=True)
        fields = 'date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST'
        for i, code in enumerate(sorted(universe)):
            if code not in set(basics.code):
                raise ValueError(f'No security metadata for historical member {code}')
            for flag in ['3', '1']:
                frame = snapshot.fetch(f'bars/{code}_{flag}', lambda c=code, f=flag: client.query(
                    'query_history_k_data_plus', code=c, fields=fields, start_date=start, end_date=end, frequency='d', adjustflag=f))
                if frame.empty:
                    raise ValueError(f'No bars for historical member {code}, adjustment {flag}')
            print(f'bars {i + 1}/{len(universe)} {code}', flush=True)
        for code in ['sh.000300', 'sh.000905']:
            snapshot.fetch(f'benchmark/{code}', lambda c=code: client.query('query_history_k_data_plus', code=c,
                fields='date,code,open,high,low,close,preclose,volume,amount,adjustflag,pctChg',
                start_date=start, end_date=end, frequency='d', adjustflag='3'))
        snapshot.manifest.update(status='complete', assets=len(universe), sessions=len(dates),
                                 package_version=importlib.metadata.version('baostock'))
        snapshot.manifest.pop('error', None)
        save_json(snapshot.path, snapshot.manifest)
    except Exception as exc:
        snapshot.manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        save_json(snapshot.path, snapshot.manifest)
        raise
    finally:
        if owned and client is not None:
            client.close()
    return snapshot.manifest


def download_author_archive(output: Path):
    """Pinned public author release; no moving 'main' dependency."""
    import urllib.request
    from .research_data import AUTHOR_SHA256, AUTHOR_URL
    revision = 'd63bf5ba30d1d169023110377cbbe93a90a74e07'
    url = f'{AUTHOR_URL}/resolve/{revision}/cn_data.zip'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'cn_data.zip'
    if not archive.exists():
        temp = output / 'cn_data.zip.part'
        with urllib.request.urlopen(url, timeout=60) as response, temp.open('wb') as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                stream.write(chunk)
        if digest(temp) != AUTHOR_SHA256:
            raise ValueError('Downloaded archive checksum mismatch')
        temp.rename(archive)
    if digest(archive) != AUTHOR_SHA256:
        raise ValueError('Local archive checksum mismatch')
    record = {'provider': 'QuantaAlpha authors', 'url': url, 'revision': revision, 'sha256': AUTHOR_SHA256,
              'archive': str(archive.resolve()), 'dataset_card_license': 'Apache-2.0',
              'source_note': 'This is the author release, not an independently audited exchange data feed.'}
    save_json(output / 'source.json', record)
    return record
