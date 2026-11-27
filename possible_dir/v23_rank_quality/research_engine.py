"""Isolated execution extension: native ranking, confirmation and cash budgets.

The native branch is checked against the production executor. The cap always
limits voluntary name exits; membership removals and proportional resizing are
separate, exactly as in the production implementation.
"""
import copy
import numpy as np

COLUMNS = ['net_return','benchmark_return','excess_return','turnover','cost','cash_weight',
           'stale_weight','blocked_buy','blocked_sell','planned_exits','completed_exits',
           'requested_quota','target_exposure','forced_exit_requests']


class Ranking:
    def __init__(self, scores, eligible_assets, asset_count, topk):
        self.count = len(eligible_assets)
        self.accounts = len(scores)
        self.topk = topk
        self.valid = np.std(scores,axis=1)>=1e-12 if self.count>=2 else np.zeros(self.accounts,bool)
        self.order = eligible_assets[np.argsort(-scores,axis=1,kind='stable')]
        self.rank = np.full((self.accounts,asset_count),asset_count,dtype=np.int32)
        self.rank[np.arange(self.accounts)[:,None],self.order] = np.arange(self.count)[None,:]
        self.eligible = np.zeros(asset_count,bool)
        self.eligible[eligible_assets] = True


class Streaks:
    def __init__(self, accounts, assets):
        self.inside = np.zeros((accounts,assets),np.int32)
        self.outside = np.zeros((accounts,assets),np.int32)

    def update(self, ranking):
        inside = (ranking.rank<ranking.topk) & ranking.valid[:,None]
        outside = (ranking.rank>=ranking.topk) & ranking.eligible[None,:] & ranking.valid[:,None]
        self.inside = np.where(inside,self.inside+1,0)
        self.outside = np.where(outside,self.outside+1,0)


class Account:
    def __init__(self, accounts, assets, cfg):
        self.holdings = np.zeros((accounts,assets))
        self.cash = np.ones(accounts)
        self.cfg = cfg

    def clone(self):
        return copy.deepcopy(self)

    def state_error(self, other):
        return max(float(np.max(abs(self.holdings-other.holdings))),float(np.max(abs(self.cash-other.cash))))

    def step(self, ranking, fields, rho=1., mode='native', quota=None, streaks=None, confirmation=3):
        n = len(self.cash)
        cfg = self.cfg
        nav = self.cash+self.holdings.sum(axis=1)
        assert np.isfinite(nav).all() and (nav>0).all()
        rho = np.broadcast_to(np.asarray(rho,float),(n,))
        assert ((rho>=0)&(rho<=1)).all()
        allowance = np.full(n,cfg.n_drop,dtype=int) if quota is None else np.asarray(quota,int)
        assert allowance.shape==(n,) and ((allowance>=0)&(allowance<=cfg.n_drop)).all()
        target = np.zeros_like(self.holdings)
        planned = np.zeros(n,int)
        forced = np.zeros(n,int)
        requested_names = []
        for i in range(n):
            held = set(np.flatnonzero(self.holdings[i]>1e-12))
            retained = {a for a in held if ranking.eligible[a]}
            forced[i] = len(held-retained)
            removed = []
            if not ranking.valid[i]:
                forced[i] = len(held)
                requested_names.append(removed)
                continue
            order, rank = ranking.order[i], ranking.rank[i]
            if mode=='confirmed':
                assert streaks is not None
                # Fill cash/membership vacancies without a confirmation delay.
                for asset in order:
                    if len(retained)>=cfg.topk:break
                    retained.add(int(asset))
                exits = sorted([a for a in retained if rank[a]>=cfg.topk and streaks.outside[i,a]>=confirmation],key=lambda a:rank[a],reverse=True)
                entrants = [int(a) for a in order[:cfg.topk] if a not in retained and streaks.inside[i,a]>=confirmation]
                for old in exits[:allowance[i]]:
                    if len(retained)>cfg.topk:
                        # Blocked sales can leave more than topk live names.
                        retained.remove(old)
                        removed.append(old)
                    elif entrants:
                        retained.remove(old)
                        retained.add(entrants.pop(0))
                        removed.append(old)
                    else:
                        break
            elif mode=='native':
                exits = sorted(retained,key=lambda a:rank[a],reverse=True)
                for asset in exits[:allowance[i]]:
                    if rank[asset]>=cfg.topk:
                        retained.remove(asset)
                        removed.append(asset)
                for asset in order:
                    if len(retained)>=cfg.topk:break
                    retained.add(int(asset))
            else:
                raise ValueError(mode)
            planned[i] = len(removed)
            requested_names.append(removed)
            if retained:
                target[i,list(retained)] = nav[i]*cfg.investment_fraction*rho[i]/cfg.topk
        sell_fee,buy_fee = cfg.sell_cost_bps/10000,cfg.buy_cost_bps/10000
        sell = np.maximum(self.holdings-target,0.)
        blocked_sell = sell[:,~fields['can_sell']].sum(axis=1)
        sell[:,~fields['can_sell']]=0.
        self.holdings-=sell
        self.cash+=sell.sum(axis=1)*(1-sell_fee)
        buy = np.maximum(target-self.holdings,0.)
        blocked_buy = buy[:,~fields['can_buy']].sum(axis=1)
        buy[:,~fields['can_buy']]=0.
        requested = buy.sum(axis=1)
        active = requested!=0
        if active.any():
            scale = np.ones(n)
            scale[active] = np.minimum(1.,np.maximum(self.cash[active],0.)/(requested[active]*(1+buy_fee)))
            buy*=scale[:,None]
        self.holdings+=buy
        self.cash-=buy.sum(axis=1)*(1+buy_fee)
        assert (self.cash>=-1e-9).all()
        fees = sell.sum(axis=1)*sell_fee+buy.sum(axis=1)*buy_fee
        completed = np.array([sum(self.holdings[i,a]<=1e-12 for a in names) for i,names in enumerate(requested_names)])
        stale = self.holdings[:,fields['stale_mark']].sum(axis=1)/nav
        self.holdings*=1+fields['mark_return']
        end = self.cash+self.holdings.sum(axis=1)
        net = end/nav-1
        benchmark = np.full(n,fields['benchmark_return'])
        output = np.column_stack([net,benchmark,net-benchmark,(sell.sum(axis=1)+buy.sum(axis=1))/nav,
                                  fees/nav,self.cash/end,stale,blocked_buy/nav,blocked_sell/nav,
                                  planned,completed,allowance,rho,forced])
        return output,planned
