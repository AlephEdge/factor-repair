"""Dated constituent universes and auditable Qlib author-data import."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .alpha158 import ALPHA158_5D_FORMULAS, alpha158_manifest, alpha158_5day
from .sources import digest, save_json

AUTHOR_URL = 'https://huggingface.co/datasets/QuantaAlpha/qlib_csi300'
AUTHOR_SHA256 = '233485a9035d5d0092736d336605f38474129f5c2673b8a00d046cc6e4e88542'
QLIB_US_URL = ('https://github.com/SunsetWolf/qlib_dataset/releases/download/'
               'v2/qlib_data_us_1d_latest.zip')
US_COMMON_FACTORS = tuple(name for name in ALPHA158_5D_FORMULAS if name != 'VWAP0')
US_BENCHMARKS = {'sp500': '^GSPC', 'nasdaq100': '^NDX'}
EXECUTION_COLUMNS = ['eligible', 'label_valid', 'mark_return', 'can_buy', 'can_sell', 'benchmark_return', 'stale_mark']


def read_qlib_feature(archive, name: str, calendar: pd.DatetimeIndex) -> pd.Series:
    data = np.frombuffer(archive.read(name), dtype='<f4')
    if len(data) < 2 or not np.isfinite(data[0]) or int(data[0]) != data[0]:
        raise ValueError(f'Invalid Qlib feature header: {name}')
    start = int(data[0])
    if start < 0 or start + len(data) - 1 > len(calendar):
        raise ValueError(f'Qlib feature outside calendar: {name}')
    return pd.Series(data[1:].astype(float), index=calendar[start:start + len(data) - 1]).reindex(calendar)


def constituent_mask(intervals: pd.DataFrame, dates, assets) -> pd.DataFrame:
    mask = pd.DataFrame(False, index=dates, columns=assets)
    for row in intervals.itertuples(index=False):
        if row.start > row.end:
            raise ValueError('Reversed constituent interval')
        if row.asset in mask:
            mask.loc[(mask.index >= row.start) & (mask.index <= row.end), row.asset] = True
    return mask


def cross_rank(value: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    visible = value.where(eligible)
    n = visible.count(axis=1)
    return (2 * (visible.rank(axis=1, method='average') - 1).div((n - 1).replace(0, np.nan), axis=0) - 1).fillna(0)


def market_panel(wide: dict[str, pd.DataFrame], membership: pd.DataFrame,
                 benchmark: pd.DataFrame, profile='author_benchmark',
                 factor_names: list[str] | tuple[str, ...] | None = None) -> tuple[pd.DataFrame, dict]:
    """Inputs at close(t-1), fills at open(t), mark to open(t+1).

    Membership is lagged a session, including removals. Missing factors are not
    forward-filled; valuation-only marks are carried and explicitly audited.
    """
    close, opening = wide['close'], wide['open']
    finite = np.isfinite(close) & (close > 0) & np.isfinite(opening) & (opening > 0)
    for key in ['high', 'low']:
        finite &= np.isfinite(wide[key]) & (wide[key] > 0)
    finite &= wide['volume'] > 0
    # Avoid materialising unused 3/10-day variants for the common 5-day suite.
    needs_internal = factor_names is None or any(
        name not in ALPHA158_5D_FORMULAS for name in factor_names)
    raw = alpha158_5day(wide, include_internal_windows=needs_internal)
    if factor_names is not None:
        missing = set(factor_names) - raw.keys()
        if missing:
            raise ValueError(f'Unknown requested factors: {sorted(missing)}')
        raw = {name: raw[name] for name in factor_names}
    features_ok = finite.copy()
    for value in raw.values():
        features_ok &= np.isfinite(value)
    member = membership.shift(1, fill_value=False)
    eligible = member & features_ok.shift(1, fill_value=False)
    if profile == 'baostock':
        for key in ['tradestatus', 'isST', 'raw_open', 'preclose', 'limit_rate']:
            if key not in wide:
                raise ValueError(f'Strict execution requires {key}')
        eligible &= wide['isST'].shift(1).eq(0) & wide['tradestatus'].shift(1).eq(1)
    signals = {name: cross_rank(value.shift(1), eligible) for name, value in raw.items()}
    returns = close.pct_change(fill_method=None)
    liquidity = wide['amount'].rolling(20, min_periods=20).mean().shift(1)
    volatility = returns.rolling(20, min_periods=20).std().shift(1)
    eligible &= liquidity.notna() & volatility.notna()
    # Recompute all ranks on exactly the same point-in-time eligible universe.
    signals = {name: cross_rank(value.shift(1), eligible) for name, value in raw.items()}
    signals['liquidity'] = cross_rank(liquidity, eligible)
    signals['volatility'] = cross_rank(volatility, eligible)
    trend = benchmark.close.pct_change(fill_method=None).rolling(20).mean().shift(1)
    signals['regime'] = pd.DataFrame(np.repeat(trend.to_numpy()[:, None], close.shape[1], axis=1),
                                    index=close.index, columns=close.columns).fillna(0)
    # Fills at today's open must not depend on today's high/low/close or full-day volume.
    trade = np.isfinite(opening) & (opening > 0)
    if profile == 'baostock':
        trade &= wide['tradestatus'].eq(1)
        # Cent rounding for limits; IPO warmup is excluded from eligibility.
        upper = np.floor(wide['preclose'] * (1 + wide['limit_rate']) * 100 + .5) / 100
        lower = np.floor(wide['preclose'] * (1 - wide['limit_rate']) * 100 + .5) / 100
        can_buy = trade & (wide['raw_open'] < upper - .001)
        can_sell = trade & (wide['raw_open'] > lower + .001)
    elif profile == 'cn_public':
        # A declared opening-print proxy; ST and intraday queues are not supplied
        # by Yahoo. Use unadjusted prices and board/date-specific regular limits.
        raw_open = wide['raw_open']
        previous_close = wide['raw_close'].shift(1)
        rates = pd.DataFrame(.10, index=close.index, columns=close.columns)
        for asset in close.columns:
            if asset.startswith('688'):
                rates[asset] = .20
            elif asset.startswith(('300', '301')):
                rates.loc[rates.index >= pd.Timestamp('2020-08-24'), asset] = .20
        upper = np.floor(previous_close * (1 + rates) * 100 + .5) / 100
        lower = np.floor(previous_close * (1 - rates) * 100 + .5) / 100
        can_buy = trade & (raw_open < upper - .001)
        can_sell = trade & (raw_open > lower + .001)
    elif profile == 'us_public':
        # US common stocks do not have the A-share daily price-limit rule. A
        # missing opening print still blocks the fill and is carried below.
        can_buy = trade.copy()
        can_sell = trade.copy()
    else:
        # Declared peer-benchmark proxy; NOT a complete exchange/ST rule model.
        # Uses adjusted opening gap, never today's closing return to decide opening fills.
        gap = opening / close.shift(1) - 1
        can_buy = trade & (gap < .095)
        can_sell = trade & (gap > -.095)
    observable_open = np.isfinite(opening) & (opening > 0)
    valid_label = eligible & observable_open & observable_open.shift(-1, fill_value=False)
    target = opening.shift(-1) / opening - 1
    # Carry only valuation marks. Forward return labels above remain missing/invalid.
    marks = opening.where(np.isfinite(opening) & (opening > 0)).ffill()
    mark_return = (marks.shift(-1) / marks - 1).fillna(0)
    stale = (~(np.isfinite(opening) & (opening > 0))) & marks.notna()
    benchmark_return = benchmark.open.shift(-1) / benchmark.open - 1
    calendar = pd.Series(close.index, index=close.index)
    rows = []
    for asset in close.columns:
        part = pd.DataFrame({name: value[asset].astype('float32') for name, value in signals.items()})
        part['asset'] = asset
        part['eligible'] = eligible[asset]
        part['label_valid'] = valid_label[asset]
        part['target'] = target[asset].where(valid_label[asset], 0).fillna(0)
        part['mark_return'] = mark_return[asset]
        part['can_buy'], part['can_sell'] = can_buy[asset], can_sell[asset]
        part['stale_mark'] = stale[asset] | stale[asset].shift(-1, fill_value=False)
        part['benchmark_return'] = benchmark_return
        part['feature_date'], part['label_end'] = calendar.shift(1), calendar.shift(-1)
        rows.append(part.rename_axis('date').reset_index())
    result = pd.concat(rows, ignore_index=True)
    result = result[result.feature_date.notna() & result.label_end.notna() & result.benchmark_return.notna()]
    # Warmup only: retain every later calendar date, even low-coverage dates.
    good_dates = eligible.sum(axis=1)
    good_dates = good_dates[good_dates >= 5]
    if good_dates.empty:
        raise ValueError('No dates with five eligible assets')
    result = result[result.date >= good_dates.index[0]].sort_values(['date', 'asset']).reset_index(drop=True)
    active = member.sum(axis=1)
    audited_dates = active.loc[good_dates.index[0]:]
    quality = {'rows': len(result), 'assets_union': len(close.columns),
               'start': str(result.date.min().date()), 'end': str(result.date.max().date()),
               'year_sessions': {str(y): int(g.date.nunique()) for y, g in result.groupby(result.date.dt.year)},
               'membership_count_min': int(audited_dates.min()),
               'membership_count_max': int(audited_dates.max()),
               'eligible_rows': int(result.eligible.sum()), 'valid_labels': int(result.label_valid.sum()),
               'member_feature_coverage': float((eligible.sum(axis=1) / active.replace(0, np.nan)).loc[good_dates.index[0]:].mean()),
               'dates_below_five_eligible': int((eligible.sum(axis=1).loc[good_dates.index[0]:] < 5).sum()),
               'missing_member_bar_rows': int((member & ~finite).sum().sum()),
               'terminal_stale_assets': int(stale.iloc[-2].sum()),
               'profile': profile, 'factor_count': len(raw),
               'factor_names': list(raw)}
    return result, quality


def prepare_author_data(archive_path: Path, output: Path, start='2015-10-01', end='2025-12-31') -> dict:
    output = Path(output)
    specification = {'source': AUTHOR_URL, 'archive_sha256': digest(archive_path), 'start': start, 'end': end,
                     'builder_sha256': digest(Path(__file__)),
                     'factor_set': alpha158_manifest(),
                     'factor_calculator_sha256': digest(Path(__file__).with_name('alpha158.py')),
                     'vwap_source': 'Author vwap.day.bin, on supplier-adjusted OHLC price scale',
                     'profile': 'author_benchmark'}
    if specification['archive_sha256'] != AUTHOR_SHA256:
        raise ValueError('Author archive checksum differs from the declared snapshot')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'building', 'specification': specification, 'files': {}, 'markets': {},
                'limitations': ['Author-supplied historical constituent intervals; original publication timestamps not provided.',
                                'No independent ST/suspension/delisting settlement fields in this archive.',
                                'Opening-gap 9.5% trade filter is a declared benchmark approximation, not board-specific limits.',
                                'Stale holdings remain marked at last valid open; unresolved exposure is reported, never silently liquidated.',
                                'Supplier-adjusted prices are used; corporate-action cash flows are not independently reconstructed.'],
                'sample_purpose': 'published-author-data benchmark with explicitly stated execution assumptions',
                'strict_execution_ready': False}
    save_json(output / 'manifest.json', manifest)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            calendar = pd.DatetimeIndex(pd.to_datetime(archive.read('cn_data/calendars/day.txt').decode().split()))
            # Include one next-session mark after the requested last execution date.
            end_index = calendar.searchsorted(pd.Timestamp(end), side='right')
            dates = calendar[(calendar >= start) & (calendar <= calendar[min(end_index, len(calendar)-1)])]
            for market, benchmark_code in [('csi300', 'sh000300'), ('csi500', 'sh000905')]:
                intervals = pd.read_csv(io.BytesIO(archive.read(f'cn_data/instruments/{market}.txt')),
                                        sep='\t', names=['asset', 'start', 'end'], parse_dates=['start', 'end'])
                intervals.asset = intervals.asset.str.lower()
                intervals = intervals[(intervals.end >= dates[0]) & (intervals.start <= dates[-1])]
                assets = sorted(intervals.asset.unique())
                wide = {}
                for field in ['open', 'high', 'low', 'close', 'volume', 'amount', 'factor', 'vwap']:
                    wide[field] = pd.DataFrame({asset: read_qlib_feature(archive,
                        f'cn_data/features/{asset}/{field}.day.bin', calendar).reindex(dates) for asset in assets})
                membership = constituent_mask(intervals, dates, assets)
                benchmark = pd.DataFrame({field: read_qlib_feature(archive,
                    f'cn_data/features/{benchmark_code}/{field}.day.bin', calendar).reindex(dates) for field in ['open', 'close']})
                panel, quality = market_panel(wide, membership, benchmark)
                panel = panel[panel.date <= end]
                if quality['dates_below_five_eligible']:
                    raise ValueError(f'{market}: missing eligible calendar dates')
                market_root = output / market
                market_root.mkdir()
                intervals.to_parquet(market_root / 'membership.parquet', index=False)
                for year, part in panel.groupby(panel.date.dt.year):
                    path = market_root / f'panel-{year}.parquet'
                    part.to_parquet(path, index=False)
                    manifest['files'][str(path.relative_to(output))] = digest(path)
                manifest['files'][f'{market}/membership.parquet'] = digest(market_root / 'membership.parquet')
                manifest['markets'][market] = quality
                save_json(output / 'manifest.json', manifest)
                print(f'{market}: {len(assets)} historical assets, {len(panel):,} panel rows', flush=True)
        manifest['status'] = 'complete'
        save_json(output / 'manifest.json', manifest)
    except Exception as exc:
        manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        save_json(output / 'manifest.json', manifest)
        raise
    return manifest


def _qlib_archive_root(archive: zipfile.ZipFile) -> str:
    matches = [name[:-len('calendars/day.txt')] for name in archive.namelist()
               if name.endswith('calendars/day.txt')]
    if len(matches) != 1:
        raise ValueError(f'Expected one Qlib daily calendar, found {len(matches)}')
    return matches[0]


def _qlib_feature_folder(asset: str) -> str:
    # Mirrors qlib.utils.code_to_fname for Windows-reserved ticker symbols.
    reserved = {'CON', 'PRN', 'AUX', 'NUL',
                *(f'COM{i}' for i in range(10)), *(f'LPT{i}' for i in range(10))}
    return ('_qlib_' + asset if asset.upper() in reserved else asset).lower()


def prepare_qlib_us_data(archive_path: Path, output: Path,
                         markets: tuple[str, ...] = ('sp500',),
                         start: str = '2010-01-01', end: str = '2025-12-31') -> dict:
    """Build a cross-market panel from the public Qlib US example snapshot.

    Yahoo daily bars do not contain VWAP, so the cross-market factor set is the
    41 Alpha158 factors observable from OHLCV in both regions. ``close`` is fed
    into the calculator's VWAP slot only to share its implementation; VWAP0 is
    excluded before eligibility and output are constructed.
    """
    archive_path, output = Path(archive_path), Path(output)
    unknown = set(markets) - US_BENCHMARKS.keys()
    if unknown or not markets or len(set(markets)) != len(markets):
        raise ValueError(f'Unsupported or duplicate US markets: {sorted(unknown)}')
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError('start must precede end')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    base_factor_manifest = alpha158_manifest()
    specification = {
        'source': QLIB_US_URL, 'archive_sha256': digest(archive_path),
        'requested_start': start, 'requested_end': end,
        'markets': list(markets), 'builder_sha256': digest(Path(__file__)),
        'factor_calculator_sha256': digest(Path(__file__).with_name('alpha158.py')),
        'factor_set': {
            **base_factor_manifest, 'name': 'Alpha158 common OHLCV, 5-day (41)',
            'count': len(US_COMMON_FACTORS),
            'formulas': {name: ALPHA158_5D_FORMULAS[name] for name in US_COMMON_FACTORS},
            'meanings': {name: base_factor_manifest['meanings'][name]
                         for name in US_COMMON_FACTORS},
            'selection': {'kbar': {},
                          'price': {'windows': [0], 'feature': ['OPEN', 'HIGH', 'LOW']},
                          'rolling': {'windows': [5]}},
            'selection_criterion': ('All 9 KBar + 3 observable current-price + '
                                    '29 rolling families; rolling window=5.'),
            'excluded': {'VWAP0': 'Yahoo daily bars do not provide true VWAP'},
        },
        'profile': 'us_public',
    }
    manifest = {
        'status': 'building', 'specification': specification, 'files': {}, 'markets': {},
        'strict_execution_ready': False, 'research_grade_ready': False,
        'sample_purpose': 'cross-market external stress test; not a CRSP-grade confirmation sample',
        'limitations': [
            'Qlib public example data are sourced from Yahoo Finance; Qlib warns that quality may be imperfect.',
            'VWAP0 is excluded rather than imputed, leaving 41 common OHLCV factors.',
            'Dollar volume is reconstructed as adjusted close times adjusted volume.',
            'Historical membership comes from the bundled Qlib intervals and has not been independently licensed or announcement-timestamp audited.',
            'Delisted-security coverage and terminal recoveries are not CRSP-grade and must be audited before confirmatory publication claims.',
            'A source-health gate excludes an entire security if its adjusted open changes above 5x or below 0.2x on consecutive member sessions; exclusions are recorded.',
            'No market-impact or borrow model; fills require an observable opening print and use the declared fixed-cost backtest downstream.',
        ],
    }
    save_json(output / 'manifest.json', manifest)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            root = _qlib_archive_root(archive)
            names = set(archive.namelist())
            calendar = pd.DatetimeIndex(pd.to_datetime(
                archive.read(root + 'calendars/day.txt').decode().split()))
            available_end = calendar[-1]
            effective_end = min(pd.Timestamp(end), available_end)
            end_index = calendar.searchsorted(effective_end, side='right')
            mark_end = calendar[min(end_index, len(calendar) - 1)]
            dates = calendar[(calendar >= start) & (calendar <= mark_end)]
            if len(dates) < 40:
                raise ValueError('Requested range has insufficient sessions in snapshot')

            def read_feature(asset: str, field: str) -> pd.Series:
                path = (f'{root}features/{_qlib_feature_folder(asset)}/'
                        f'{field}.day.bin')
                if path not in names:
                    return pd.Series(np.nan, index=dates, dtype=float)
                return read_qlib_feature(archive, path, calendar).reindex(dates)

            for market in markets:
                instrument_path = root + f'instruments/{market}.txt'
                if instrument_path not in names:
                    raise ValueError(f'Market absent from Qlib snapshot: {market}')
                intervals = pd.read_csv(
                    io.BytesIO(archive.read(instrument_path)), sep='\t', header=None,
                    names=['asset', 'start', 'end'], parse_dates=['start', 'end'],
                    keep_default_na=False)
                intervals.asset = intervals.asset.astype(str).str.upper()
                intervals = intervals[(intervals.end >= dates[0]) &
                                      (intervals.start <= dates[-1])].copy()
                assets = sorted(intervals.asset.unique())
                wide = {field: pd.DataFrame(
                    {asset: read_feature(asset, field) for asset in assets}, index=dates)
                    for field in ['open', 'high', 'low', 'close', 'volume']}
                wide['amount'] = wide['close'] * wide['volume']
                wide['vwap'] = wide['close'].copy()  # excluded before panel construction
                membership = constituent_mask(intervals, dates, assets)
                # Yahoo occasionally contains isolated 100x/1000x adjusted
                # price ticks.  Freeze a source-health rule before any repair
                # outcome is evaluated and exclude the full affected security,
                # rather than clipping a held portfolio's realized return.
                open_ratio = wide['open'].shift(-1) / wide['open']
                discontinuity = membership & ((open_ratio > 5) | (open_ratio < .2))
                excluded_assets = sorted(discontinuity.columns[discontinuity.any()])
                if excluded_assets:
                    membership.loc[:, excluded_assets] = False
                benchmark_code = US_BENCHMARKS[market]
                benchmark = pd.DataFrame({field: read_feature(benchmark_code, field)
                                          for field in ['open', 'close']}, index=dates)
                if benchmark.isna().all().any():
                    raise ValueError(f'Missing benchmark bars: {benchmark_code}')
                panel, quality = market_panel(
                    wide, membership, benchmark, profile='us_public',
                    factor_names=US_COMMON_FACTORS)
                panel = panel[panel.date <= effective_end]
                quality.update(
                    requested_end=str(pd.Timestamp(end).date()),
                    source_available_end=str(available_end.date()),
                    effective_end=str(effective_end.date()),
                    missing_asset_bar_files=sum(
                        f'{root}features/{_qlib_feature_folder(asset)}/close.day.bin'
                        not in names for asset in assets),
                    excluded_price_discontinuity_assets=excluded_assets,
                    excluded_price_discontinuity_count=len(excluded_assets),
                )
                quality['research_grade_ready'] = False
                quality['coverage_warning'] = (
                    'Historical member-feature coverage is below 90%; use only '
                    'as an external stress test.'
                    if quality['member_feature_coverage'] < .9 else None)
                if quality['dates_below_five_eligible']:
                    raise ValueError(f'{market}: insufficient eligible coverage')
                market_root = output / market
                market_root.mkdir()
                intervals.to_parquet(market_root / 'membership.parquet', index=False)
                for year, part in panel.groupby(panel.date.dt.year):
                    path = market_root / f'panel-{year}.parquet'
                    part.to_parquet(path, index=False)
                    manifest['files'][str(path.relative_to(output))] = digest(path)
                member_path = market_root / 'membership.parquet'
                manifest['files'][str(member_path.relative_to(output))] = digest(member_path)
                manifest['markets'][market] = quality
                save_json(output / 'manifest.json', manifest)
                print(f'{market}: {len(assets)} historical assets, {len(panel):,} panel rows', flush=True)
        manifest['status'] = 'complete'
        save_json(output / 'manifest.json', manifest)
    except Exception as exc:
        manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        save_json(output / 'manifest.json', manifest)
        raise
    return manifest


def load_research_panel(root: Path, market: str, start: str, end: str, verify=True):
    root = Path(root)
    meta = json.loads((root / 'manifest.json').read_text())
    if meta['status'] != 'complete' or market not in meta['markets']:
        raise ValueError('Research snapshot is incomplete or market unavailable')
    paths = [root / name for name in meta['files'] if name.startswith(f'{market}/panel-')
             and int(start[:4]) <= int(Path(name).stem.split('-')[1]) <= int(end[:4])]
    if not paths:
        raise ValueError('Requested panel range unavailable')
    if verify:
        for path in paths:
            if digest(path) != meta['files'][str(path.relative_to(root))]:
                raise ValueError(f'Data checksum mismatch: {path}')
    frame = pd.concat([pd.read_parquet(p) for p in sorted(paths)], ignore_index=True)
    frame = frame[frame.date.between(start, end)].sort_values(['date', 'asset']).reset_index(drop=True)
    return frame, meta


def board_limit_rates(dates, assets, st):
    """Historical ordinary A-share limits through 2026-07-05.

    New listings are excluded by >=20-session feature warmup. Special resumption
    and delisting-first-day exceptions need separate exchange status data.  The
    2026 exchange revisions took effect on 2026-07-06, after this holdout; later
    dates require an explicit rule branch rather than silently reusing this one.
    """
    if max(dates) >= pd.Timestamp('2026-07-06'):
        raise ValueError('Exchange rule profile must be updated from 2026-07-06')
    result = pd.DataFrame(.10, index=dates, columns=assets)
    result = result.mask(st.eq(1), .05)
    for asset in assets:
        code = asset.replace('.', '').lower()
        if code.startswith('sh688'):
            result[asset] = .20
        elif code.startswith(('sz300', 'sz301')):
            result.loc[result.index >= '2020-08-24', asset] = .20
        elif not code.startswith(('sh60', 'sh68', 'sz00', 'sz30')):
            raise ValueError(f'Unsupported board: {asset}')
    return result


def prepare_baostock_data(snapshot_root: Path, output: Path):
    snapshot_root, output = Path(snapshot_root), Path(output)
    source = json.loads((snapshot_root / 'manifest.json').read_text())
    if source['status'] != 'complete':
        raise ValueError('BaoStock collection is incomplete')
    for name, entry in source['files'].items():
        if digest(snapshot_root / f'{name}.csv') != entry['sha256']:
            raise ValueError(f'Source checksum mismatch: {name}')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'building', 'specification': {'source': 'BaoStock official API',
                'source_manifest_sha256': digest(snapshot_root / 'manifest.json'), 'factor_set': alpha158_manifest(),
                'builder_sha256': digest(Path(__file__)),
                'factor_calculator_sha256': digest(Path(__file__).with_name('alpha158.py')),
                'vwap_source': 'raw amount(CNY)/raw volume(shares), multiplied by adjusted close/raw close',
                'profile': 'baostock'}, 'files': {}, 'markets': {}, 'strict_execution_ready': False,
                'sample_purpose': 'BaoStock historical daily benchmark with explicit market status',
                'limitations': ['Dated supplier memberships are not independently timestamp-audited exchange announcements.',
                                'Ordinary board/ST limits use the pre-2026-07-06 exchange rules; special resumption and delisting-day exceptions are not independently available.',
                                'Adjusted-price returns; cash dividends, share changes and delisting recoveries are not modeled as separate cash flows.',
                                'Suspended/unresolved positions retain last observable marks and are reported in the execution ledger.']}
    save_json(output / 'manifest.json', manifest)
    try:
        cal = pd.read_csv(snapshot_root / 'calendar.csv', dtype=str)
        dates = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day.eq('1'), 'calendar_date']))
        securities = pd.read_csv(snapshot_root / 'securities.csv', dtype=str, keep_default_na=False).set_index('code')
        for market, benchmark_code in [('csi300', 'sh.000300'), ('csi500', 'sh.000905')]:
            membership_rows = []
            for path in sorted((snapshot_root / 'membership' / market).glob('*.csv')):
                part = pd.read_csv(path, dtype=str)
                membership_rows += [(code, pd.Timestamp(path.stem), pd.Timestamp(path.stem)) for code in part.code]
            intervals = pd.DataFrame(membership_rows, columns=['asset', 'start', 'end'])
            assets = sorted(intervals.asset.unique())
            if len({row[1] for row in membership_rows}) != len(dates):
                raise ValueError('Missing daily membership snapshots')
            wide = {key: pd.DataFrame(index=dates, columns=assets, dtype=float) for key in
                    ['open', 'high', 'low', 'close', 'volume', 'amount', 'vwap', 'tradestatus', 'isST', 'raw_open', 'preclose']}
            for asset in assets:
                raw = pd.read_csv(snapshot_root / 'bars' / f'{asset}_3.csv', parse_dates=['date']).set_index('date')
                adj = pd.read_csv(snapshot_root / 'bars' / f'{asset}_1.csv', parse_dates=['date']).set_index('date')
                if raw.index.has_duplicates or not raw.index.equals(adj.index):
                    raise ValueError(f'Raw/adjusted calendar mismatch: {asset}')
                listing = pd.Timestamp(securities.loc[asset, 'ipoDate'])
                out = securities.loc[asset, 'outDate']
                expected = dates[(dates >= listing) & (dates < pd.Timestamp(out) if out else True)]
                if not expected.isin(raw.index).all():
                    raise ValueError(f'Unexplained missing bars during listing: {asset}')
                ratio = adj.close / raw.close
                for key in ['open', 'high', 'low', 'close']:
                    error = (adj[key] / raw[key] / ratio - 1).dropna()
                    if (error.abs() > 1e-4).any():
                        raise ValueError(f'Inconsistent OHLC adjustment: {asset}/{key}')
                    wide[key][asset] = adj[key].reindex(dates)
                for key in ['volume', 'amount', 'tradestatus', 'isST', 'preclose']:
                    wide[key][asset] = pd.to_numeric(raw[key], errors='coerce').reindex(dates)
                wide['raw_open'][asset] = raw.open.reindex(dates)
                wide['vwap'][asset] = (raw.amount / raw.volume.replace(0, np.nan) * ratio).reindex(dates)
            wide['limit_rate'] = board_limit_rates(dates, assets, wide['isST'])
            membership = constituent_mask(intervals, dates, assets)
            benchmark = pd.read_csv(snapshot_root / 'benchmark' / f'{benchmark_code}.csv', parse_dates=['date']).set_index('date').reindex(dates)
            panel, quality = market_panel(wide, membership, benchmark, profile='baostock')
            if quality['dates_below_five_eligible']:
                raise ValueError(f'{market}: insufficient eligible coverage')
            market_root = output / market
            market_root.mkdir()
            intervals.to_parquet(market_root/'membership.parquet', index=False)
            for year, part in panel.groupby(panel.date.dt.year):
                path = market_root / f'panel-{year}.parquet'
                part.to_parquet(path, index=False)
                manifest['files'][str(path.relative_to(output))] = digest(path)
            manifest['files'][f'{market}/membership.parquet'] = digest(market_root/'membership.parquet')
            manifest['markets'][market] = quality
            save_json(output/'manifest.json', manifest)
        manifest.update(status='complete', ordinary_exchange_status_available=True)
        save_json(output/'manifest.json', manifest)
    except Exception as exc:
        manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        save_json(output/'manifest.json', manifest)
        raise
    return manifest
