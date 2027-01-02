"""CostTrace VLevel: event-to-chip-price matching with gated writeback."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from CalcAlpha.Models.data.costtrace import CostTraceConfig


class CausalBlock(nn.Module):
    def __init__(self, dim, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(dim, dim, 3, dilation=dilation)
        self.norm = nn.GroupNorm(8, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.conv(F.pad(x, (self.pad, 0)))
        return F.gelu(x + self.drop(self.norm(z)))


class CostTraceFeatureStream:
    """GPU-resident recursive chip state and bounded 40-day feature ring."""
    def __init__(self, stocks, cfg, device):
        self.cfg, self.device, self.stocks = cfg, torch.device(device), int(stocks)
        self.history_bins, self.chip_bins = cfg.history_bins, cfg.chip_bins
        self.width = 2 * cfg.event_radius + 1
        self.history_grid = torch.linspace(-cfg.history_limit, cfg.history_limit,
                                            cfg.history_bins, device=self.device)
        self.chip_grid = torch.linspace(-cfg.chip_limit, cfg.chip_limit,
                                        cfg.chip_bins, device=self.device)
        self.reset()

    def reset(self):
        n, b, d = self.stocks, self.history_bins, self.cfg
        self.known = torch.zeros(n, b, device=self.device)
        self.initial = torch.ones(n, device=self.device)
        self.unpriced = torch.zeros(n, device=self.device)
        self.unobserved = torch.zeros(n, device=self.device)
        self.streak = torch.zeros(n, device=self.device)
        self.observed_days = torch.zeros(n, device=self.device)
        self.complete_days = torch.zeros(n, device=self.device)
        self.previous_close = torch.full((n,), float('nan'), device=self.device)
        # Volume can exceed FP16's 65504; NaN denotes missing, not zero trading.
        self.volume_history = torch.full((20, d.minute_slots, n), float('nan'), device=self.device)
        self.volume_count = self.volume_pos = 0
        self.ring_chip = torch.zeros(d.lookback, n, 7*d.chip_bins, dtype=torch.float16, device=self.device)
        self.ring_scalar = torch.zeros(d.lookback, n, 28, dtype=torch.float16, device=self.device)
        self.ring_valid = torch.zeros(d.lookback, n, dtype=torch.bool, device=self.device)
        self.ring_exists = torch.zeros_like(self.ring_valid)
        self.ring_known = torch.zeros(d.lookback,n,b,dtype=torch.float16,device=self.device)
        self.ring_deal = torch.zeros_like(self.ring_known)
        self.ring_close = torch.ones(d.lookback,n,device=self.device)
        self.ring_event_path = torch.zeros(d.lookback,n,d.max_events,2,self.width,dtype=torch.float16,device=self.device)
        self.ring_event_meta = torch.zeros(d.lookback,n,d.max_events,10,dtype=torch.float32,device=self.device)
        self.ring_event_valid = torch.zeros(d.lookback,n,d.max_events,dtype=torch.bool,device=self.device)
        self.ring_pos = self.days = 0

    def snapshot(self):
        tensors = ('known', 'initial', 'unpriced', 'unobserved', 'streak',
                   'observed_days', 'complete_days', 'previous_close',
                   'volume_history', 'ring_chip', 'ring_scalar', 'ring_valid',
                   'ring_exists', 'ring_known', 'ring_deal', 'ring_close',
                   'ring_event_path', 'ring_event_meta', 'ring_event_valid')
        state = {name: getattr(self, name).clone() for name in tensors}
        state.update(volume_count=self.volume_count, volume_pos=self.volume_pos,
                     ring_pos=self.ring_pos, days=self.days)
        return state

    def restore(self, state):
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                getattr(self, name).copy_(value)
            else:
                setattr(self, name, value)

    def _scatter_distribution(self, values, weights, anchor, grid, limit):
        n, slots = values.shape
        valid = (torch.isfinite(values) & (values > 0) & torch.isfinite(weights) & (weights > 0)
                 & torch.isfinite(anchor[:,None]) & (anchor[:,None] > 0))
        safe_anchor = torch.where(torch.isfinite(anchor) & (anchor > 0), anchor, torch.ones_like(anchor))
        x = torch.log(values / safe_anchor[:, None])
        pos = (x + limit) * ((grid.numel()-1)/(2*limit))
        pos = torch.nan_to_num(pos, nan=0., posinf=grid.numel()-1, neginf=0.)
        pos = pos.clamp(0, grid.numel()-1)
        left = pos.floor().long()
        frac = pos - left
        out = torch.zeros(n, grid.numel(), device=values.device, dtype=torch.float32)
        row = torch.arange(n, device=values.device)[:, None].expand(n, slots)
        flat = row * grid.numel() + left
        amount = torch.where(valid, weights * (1-frac), 0.)
        out.view(-1).scatter_add_(0, flat.reshape(-1), amount.reshape(-1))
        right = (left + 1).clamp_max(grid.numel()-1)
        flat_right = row * grid.numel() + right
        amount_right = torch.where(valid, weights * frac, 0.)
        out.view(-1).scatter_add_(0, flat_right.reshape(-1), amount_right.reshape(-1))
        return out

    def _shift_known(self, shift):
        n, bins = self.known.shape
        source = torch.arange(bins, device=self.device, dtype=self.known.dtype)[None]
        target = source + shift[:, None] / (2*self.cfg.history_limit/(bins-1))
        left = target.floor().long()
        frac = target - left
        valid = (left >= 0) & (left < bins)
        right = left + 1
        result = torch.zeros_like(self.known)
        rows = torch.arange(n, device=self.device)[:, None].expand_as(left)
        result.view(-1).scatter_add_(0, (rows*bins+left.clamp(0,bins-1)).reshape(-1),
            (self.known*(1-frac)*valid).reshape(-1))
        valid_right = (right >= 0) & (right < bins)
        result.view(-1).scatter_add_(0, (rows*bins+right.clamp(0,bins-1)).reshape(-1),
            (self.known*frac*valid_right).reshape(-1))
        return result

    def _project_known(self):
        """Conservatively linearly re-bin the 512-bin state onto the 96-bin axis."""
        x = self.history_grid[None].expand(self.stocks,-1)
        pos = ((x+self.cfg.chip_limit)*(self.chip_bins-1)/(2*self.cfg.chip_limit))
        inside = (x >= -self.cfg.chip_limit) & (x <= self.cfg.chip_limit)
        pos = pos.clamp(0,self.chip_bins-1)
        left = pos.floor().long()
        right = (left+1).clamp_max(self.chip_bins-1)
        frac = pos-left
        mass = self.known * inside
        row = torch.arange(self.stocks,device=self.device)[:,None].expand_as(left)
        out = torch.zeros(self.stocks,self.chip_bins,device=self.device)
        out.view(-1).scatter_add_(0,(row*self.chip_bins+left).reshape(-1),
                                  (mass*(1-frac)).reshape(-1))
        out.view(-1).scatter_add_(0,(row*self.chip_bins+right).reshape(-1),
                                  (mass*frac).reshape(-1))
        left_spill = self.known[:,self.history_grid < -self.cfg.chip_limit].sum(1)
        right_spill = self.known[:,self.history_grid > self.cfg.chip_limit].sum(1)
        return out,left_spill,right_spill

    def _aligned_history(self, order, close):
        """Project each saved wide distribution onto today's price anchor."""
        chip = self.ring_chip[order].float().reshape(self.cfg.lookback,self.stocks,7,self.chip_bins)
        scalar = self.ring_scalar[order].float()
        for j,slot in enumerate(order):
            shift = (self.ring_close[slot].clamp_min(1e-8).log()-close.clamp_min(1e-8).log())[:,None]
            coordinates = self.history_grid[None]+shift
            inside = (coordinates >= -self.cfg.chip_limit)&(coordinates <= self.cfg.chip_limit)
            pos = ((coordinates+self.cfg.chip_limit)*(self.chip_bins-1)/(2*self.cfg.chip_limit)).clamp(0,self.chip_bins-1)
            left=pos.floor().long(); frac=pos-left
            projected=[]
            for source in (self.ring_known[slot].float(),self.ring_deal[slot].float()):
                mass=source*inside
                out=torch.zeros(self.stocks,self.chip_bins,device=self.device)
                out.scatter_add_(1,left,mass*(1-frac))
                out.scatter_add_(1,(left+1).clamp_max(self.chip_bins-1),mass*frac)
                projected.append(out)
            known,deal=projected
            unknown=scalar[j,:,1:4].sum(1)
            chip[j,:,0]=self.chip_bins*known+unknown[:,None]
            chip[j,:,1]=self.chip_bins*known
            chip[j,:,5]=self.chip_bins*deal
            scalar[j,:,5]=(self.ring_known[slot].float()*(coordinates < -self.cfg.chip_limit)).sum(1)
            scalar[j,:,6]=(self.ring_known[slot].float()*(coordinates > self.cfg.chip_limit)).sum(1)
        exists=self.ring_exists[order]
        chip=torch.where(exists[:,:,None,None],chip,0.)
        return chip.flatten(2).permute(1,0,2).contiguous().half(), scalar.permute(1,0,2).contiguous().half()

    def _events(self, price, volume, baseline, anchor, make_map=True):
        n, slots = price.shape
        e, radius, bins = self.cfg.max_events, self.cfg.event_radius, self.cfg.event_bins
        finite = torch.isfinite(price) & (price > 0)
        prev = torch.cat((price[:, :1], price[:, :-1]), dim=1)
        time_axis = torch.arange(slots,device=self.device)[None]
        next_price = torch.cat((price[:,1:],price[:,-1:]),dim=1)
        next_valid = torch.cat((finite[:,1:],torch.zeros_like(finite[:,-1:])),dim=1)
        changed = finite & next_valid & (price != next_price)
        sentinel = torch.full_like(time_axis.expand(n,-1),slots)
        next_change = torch.flip(torch.cummin(torch.flip(torch.where(changed,time_axis,sentinel),[1]),1).values,[1])
        next_invalid = torch.flip(torch.cummin(torch.flip(torch.where(~finite,time_axis,sentinel),[1]),1).values,[1])
        change_ix = next_change.clamp_max(slots-1)
        first_different_price = torch.gather(price,1,(change_ix+1).clamp_max(slots-1))
        recovery = (next_change < next_invalid) & (next_change < slots) & (first_different_price > price)
        candidate = finite & torch.isfinite(prev) & (price < prev) & recovery
        offsets = torch.arange(1, 21, device=self.device)
        prior = torch.stack([torch.roll(price, d, dims=1) for d in range(1,21)], dim=1)
        continuous = []
        run = finite.clone()
        for distance in range(1, 21):
            run = finite & torch.roll(run, 1, dims=1)
            continuous.append(run.clone())
        continuous = torch.stack(continuous, dim=1)
        low = price[:, None, :]
        score = torch.log(prior.clamp_min(1e-8) / low.clamp_min(1e-8)) / offsets[None,:,None]
        score = score.masked_fill(~(torch.isfinite(prior) & (prior > 0) & continuous), -torch.inf)
        score = score.masked_fill(torch.arange(slots, device=self.device)[None,None,:] < offsets[None,:,None], -torch.inf)
        best_score, best_offset = score.max(dim=1)
        # Reject unusable windows BEFORE non-overlap selection, so an invalid
        # high-scoring candidate cannot suppress a usable neighbouring event.
        full_window = F.avg_pool1d(finite.float()[:,None], self.width, stride=1,
                                   padding=radius).squeeze(1) >= 1-1e-6
        candidate &= full_window & (time_axis >= radius) & (time_axis+radius < slots)
        best_score = best_score.masked_fill(~candidate | (best_score <= 0), -torch.inf)
        lows, starts, event_valid = [], [], []
        available = best_score.clone()
        positions = torch.arange(slots, device=self.device)[None]
        for _ in range(e):
            value, low_ix = available.max(dim=1)
            offset = best_offset.gather(1, low_ix[:,None]).squeeze(1) + 1
            start_ix = low_ix - offset
            valid_event = torch.isfinite(value) & (low_ix >= radius) & (low_ix + radius < slots) & (start_ix >= 0)
            lows.append(low_ix)
            starts.append(start_ix.clamp(0,slots-1))
            event_valid.append(valid_event)
            available.masked_fill_((positions-low_ix[:,None]).abs() <= 2*radius, -torch.inf)
        low_ix = torch.stack(lows,1)
        start_ix = torch.stack(starts,1)
        valid_event = torch.stack(event_valid,1)
        offsets41 = torch.arange(-radius,radius+1,device=self.device)
        path_ix = (low_ix[:,:,None]+offsets41).clamp(0,slots-1)
        path = torch.gather(price[:,None,:].expand(-1,e,-1),2,path_ix)
        valid_event = valid_event & (torch.isfinite(path) & (path > 0)).all(dim=2)
        path_vol = torch.gather(volume[:,None,:].expand(-1,e,-1),2,path_ix)
        path_base = torch.gather(baseline[:,None,:].expand(-1,e,-1),2,path_ix)
        start_price = torch.gather(price,1,start_ix)
        relative = torch.nan_to_num(torch.log(path.clamp_min(1e-8)/start_price[:,:,None].clamp_min(1e-8)))
        bins_at = ((relative+self.cfg.chip_limit)*(bins-1)/(2*self.cfg.chip_limit)).round().long().clamp(0,bins-1)
        intensity = torch.where(path_base>0,torch.log1p((path_vol/path_base.clamp_min(1e-8)).clamp_min(0))/torch.log(torch.tensor(6.,device=self.device)),0.).clamp(0,1)
        intensity = torch.nan_to_num(intensity)
        maps = None
        # 训练只保存紧凑路径，在网络内为有效事件生成图像；此分支用于单独检查事件图。
        if make_map:
            grid = torch.arange(bins,device=self.device)[None,None,:,None]
            lo = torch.minimum(bins_at[:,:,:-1],bins_at[:,:,1:])[:,:,None,:]
            hi = torch.maximum(bins_at[:,:,:-1],bins_at[:,:,1:])[:,:,None,:]
            traced = (grid >= lo) & (grid <= hi)
            maps = torch.zeros(n,e,2,bins,2*radius+1,device=self.device,dtype=torch.float16)
            maps[:,:,0,:,1:] = (traced & valid_event[:,:,None,None]).to(torch.float16)
            maps[:,:,1,:,1:] = (traced*intensity[:,:,None,1:] * valid_event[:,:,None,None]).to(torch.float16)
        end_price = path[:,:,-1]
        price_min, price_max = path.amin(2), path.amax(2)
        low_price = torch.gather(price,1,low_ix)
        recovery_ratio = (end_price-low_price)/(start_price-low_price).clamp_min(1e-8)
        vol_valid = torch.isfinite(path_vol) & (path_vol >= 0) & torch.isfinite(path_base) & (path_base > 0)
        volume_delta = intensity[:,:,radius+1:].mean(2)-intensity[:,:,:radius].mean(2)
        metadata = torch.stack((
            torch.log(start_price.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            torch.log(torch.gather(price,1,low_ix).clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            torch.log(end_price.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            low_ix/(slots-1),
            torch.log(price_min.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            torch.log(price_max.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            recovery_ratio, volume_delta,
            (torch.isfinite(path)&(path>0)).float().mean(2), vol_valid.float().mean(2)),dim=-1)
        # Keep metadata finite when storing it in the half-precision feature ring.
        metadata = torch.nan_to_num(metadata, nan=0., posinf=20., neginf=-20.)
        metadata = torch.where(valid_event[:,:,None], metadata.clamp(-20.,20.), 0.).to(torch.float16)
        packed = torch.stack((bins_at.float(),intensity),dim=2).half()
        packed = torch.where(valid_event[:,:,None,None],packed,0.)
        return maps, metadata, valid_event, packed

    @torch.no_grad()
    def step(self, raw, make_events=True, make_output=True):
        close = raw["close"].float()
        raw_volume_day = raw["volume"].float() * self.cfg.daily_volume_scale
        volume_available = torch.isfinite(raw_volume_day) & (raw_volume_day >= 0)
        volume_day = torch.nan_to_num(raw_volume_day, nan=0., posinf=0., neginf=0.)
        raw_turnover = raw["turnover"].float()
        turnover_available = torch.isfinite(raw_turnover) & (raw_turnover >= 0)
        turnover = torch.nan_to_num(raw_turnover, nan=0., posinf=0., neginf=0.).clamp_min(0)
        minute_price = raw["minute_price"].float().T.contiguous()
        minute_volume = raw["minute_volume"].float().T.contiguous()
        minute_amount = raw["minute_amount"].float().T.contiguous()
        factor = raw["adjusting_factor"].float()
        const = raw["adjusting_const"].float()
        minute_price = minute_price*factor[:,None] + const[:,None]
        n, slots = minute_price.shape
        volume_valid = torch.isfinite(minute_volume) & (minute_volume>=0)
        minute_valid = torch.isfinite(minute_price) & (minute_price>0) & volume_valid
        vwap = (minute_amount / minute_volume.clamp_min(1e-8))*factor[:,None] + const[:,None]
        # Missing transaction prices remain unpriced; close is not a VWAP proxy.
        priceable = volume_valid & (minute_volume>0) & torch.isfinite(minute_amount) & (minute_amount>0) & torch.isfinite(vwap) & (vwap>0)
        vwap = torch.where(priceable,vwap,torch.nan)
        obs_volume = torch.where(volume_valid,minute_volume,0.)
        total_volume = obs_volume.sum(1)
        valid_frac = minute_valid.float().mean(1)

        if make_events:
            if self.volume_count:
                baseline = self.volume_history[:self.volume_count].nanmedian(dim=0).values.T.contiguous()
            else:
                baseline = torch.zeros_like(minute_price)
            _,event_meta,event_valid,event_path = self._events(minute_price,minute_volume,baseline,close,make_map=False)
        else:
            event_meta = torch.zeros(n,self.cfg.max_events,10,device=self.device,dtype=torch.float16)
            event_valid = torch.zeros(n,self.cfg.max_events,device=self.device,dtype=torch.bool)
            event_path = torch.zeros(n,self.cfg.max_events,2,self.width,device=self.device,dtype=torch.float16)

        close_valid = torch.isfinite(close) & (close > 0)
        previous = torch.where(torch.isfinite(self.previous_close)&(self.previous_close>0),
                               self.previous_close, torch.where(close_valid,close,torch.ones_like(close)))
        safe_close = torch.where(close_valid,close,previous)
        shift = torch.nan_to_num(torch.log(previous.clamp_min(1e-8)/safe_close.clamp_min(1e-8)))
        old = self._shift_known(shift)
        shifted_out = (self.known.sum(1)-old.sum(1)).clamp_min(0)
        self.unobserved += shifted_out
        daily_dist = self._scatter_distribution(vwap,obs_volume,close,self.history_grid,self.cfg.history_limit)
        observed_distribution = daily_dist/total_volume[:,None].clamp_min(1e-8)
        daily_amount = raw['amount'].float()*self.cfg.daily_amount_scale
        amount_ok = torch.isfinite(daily_amount)&(daily_amount>=0)
        observed_amount = torch.where(volume_valid&torch.isfinite(minute_amount)&(minute_amount>=0),minute_amount,0.).sum(1)
        tol=self.cfg.reconciliation_rtol
        volume_match=(total_volume-volume_day).abs() <= tol*volume_day.clamp_min(1e-8)
        amount_match=(observed_amount-daily_amount).abs() <= tol*daily_amount.clamp_min(1e-8)
        residual_volume=volume_day-total_volume
        residual_amount=daily_amount-observed_amount
        residual_price=residual_amount/residual_volume.clamp_min(1e-8)*factor+const
        residual_explainable=(residual_volume>0)&(residual_amount>0)&torch.isfinite(residual_price)&(residual_price>=raw['low'])&(residual_price<=raw['high'])
        observed = close_valid&volume_available&amount_ok&turnover_available&(volume_day>0)&((volume_match&amount_match)|residual_explainable)
        daily_dist = daily_dist/volume_day[:,None].clamp_min(1e-8)
        daily_dist = daily_dist/daily_dist.sum(1,keepdim=True).clamp_min(1.)
        decay = torch.exp(-turnover)
        self.known = torch.where(observed[:,None],old*decay[:,None]+daily_dist*(1-decay[:,None]),torch.zeros_like(old))
        self.initial = torch.where(observed,self.initial*decay,self.initial)
        unpriced_new = (1-daily_dist.sum(1)).clamp(0,1)
        self.unpriced = torch.where(observed,self.unpriced*decay+(1-decay)*unpriced_new,self.unpriced)
        lost = torch.where(observed,torch.zeros_like(self.unobserved),old.sum(1))
        self.unobserved = torch.where(observed,self.unobserved*decay,(self.unobserved+lost).clamp_max(1))
        self.streak = torch.where(observed,self.streak+1,torch.zeros_like(self.streak))
        total = self.known.sum(1)+self.initial+self.unpriced+self.unobserved
        scale = total.clamp_min(1e-8)
        self.known = self.known/scale[:,None]
        self.initial,self.unpriced,self.unobserved = self.initial/scale,self.unpriced/scale,self.unobserved/scale

        # Earlier than the model's lookback: only recursive state is needed.
        # The final lookback days populate the rings before the first prediction.
        if not make_output and not make_events:
            self.observed_days += observed.float()
            self.complete_days += (observed & (valid_frac >= .99)).float()
            self._advance_day(close,minute_volume,minute_valid)
            return {}

        narrow,left_spill,right_spill = self._project_known()
        day_dist = self._scatter_distribution(vwap,obs_volume,close,self.chip_grid,self.cfg.chip_limit)
        day_dist = day_dist/total_volume[:,None].clamp_min(1e-8)
        flat = self.initial+self.unpriced+self.unobserved
        chip = torch.stack((96*narrow+flat[:,None],96*narrow,
            self.initial[:,None].expand(-1,self.chip_bins),
            self.unpriced[:,None].expand(-1,self.chip_bins),
            self.unobserved[:,None].expand(-1,self.chip_bins),
            day_dist,self.chip_grid[None].expand(n,-1)),dim=1)
        amount_valid = minute_valid & torch.isfinite(minute_amount)
        vwap_day = (torch.where(amount_valid,minute_amount,0.).sum(1)/total_volume.clamp_min(1e-8))*factor + const
        scalar = torch.zeros(n,28,device=self.device)
        scalar[:,:4] = torch.stack((self.known.sum(1),self.initial,self.unpriced,self.unobserved),1)
        scalar[:,4]=turnover
        scalar[:,5]=left_spill
        scalar[:,6]=right_spill
        self.observed_days += observed.float()
        self.complete_days += (observed & (valid_frac >= .99)).float()
        scalar[:,7]=torch.log1p(self.observed_days)/torch.log(torch.tensor(2521.,device=self.device))
        scalar[:,8]=torch.log1p(self.complete_days)/torch.log(torch.tensor(2521.,device=self.device))
        scalar[:,9]=torch.log1p(self.streak)/torch.log(torch.tensor(2521.,device=self.device))
        scalar[:,10]=valid_frac
        scalar[:,11]=day_dist.sum(1)
        scalar[:,12]=volume_available.float()
        scalar[:,13]=(total_volume>0).float()
        scalar[:,14]=((total_volume-volume_day).abs()<=.1*volume_day.abs().clamp_min(1)).float()
        scalar[:,15]=(torch.isfinite(vwap_day)&(vwap_day>0)).float()
        prev_ret=torch.nan_to_num(torch.log(safe_close.clamp_min(1e-8)/previous.clamp_min(1e-8)))
        scalar[:,16]=prev_ret
        scalar[:,17]=torch.log1p(volume_day.clamp_min(0))
        scalar[:,18]=torch.where((vwap_day>0)&close_valid,
                                 torch.log(vwap_day.clamp_min(1e-8)/safe_close.clamp_min(1e-8)),0.)
        min_price=torch.where(minute_valid,minute_price,torch.inf).amin(1)
        max_price=torch.where(minute_valid,minute_price,0.).amax(1)
        scalar[:,19]=torch.where((min_price>0)&torch.isfinite(min_price)&(max_price>0),
                                 torch.log(max_price.clamp_min(1e-8)/min_price.clamp_min(1e-8)),0.)
        known_prob=self.known/self.known.sum(1,keepdim=True).clamp_min(1e-8)
        scalar[:,20]=-(known_prob*known_prob.clamp_min(1e-8).log()).sum(1)/torch.log(torch.tensor(float(self.history_bins),device=self.device))
        scalar[:,21]=self.known.max(1).values
        scalar[:,22]=self.known.std(1)
        scalar[:,23]=narrow.sum(1)
        scalar[:,24]=(turnover_available&(turnover>0)).float()
        scalar[:,25]=event_valid.sum(1).float()
        last_ix=torch.where(minute_valid,torch.arange(slots,device=self.device)[None],-1).amax(1).clamp_min(0)
        last_price=minute_price.gather(1,last_ix[:,None]).squeeze(1)
        last_valid = close_valid & torch.isfinite(last_price) & (last_price > 0) & minute_valid.any(1)
        scalar[:,26]=torch.where(last_valid,torch.log(last_price.clamp_min(1e-8)/safe_close.clamp_min(1e-8)).abs(),0.)
        scalar[:,27]=amount_valid.float().mean(1)

        scalar = torch.nan_to_num(scalar,nan=0.,posinf=0.,neginf=0.)
        slot = self.ring_pos
        self.ring_known[slot]=self.known.half()
        self.ring_deal[slot]=observed_distribution.half()
        self.ring_close[slot]=safe_close
        self.ring_exists[slot]=close_valid
        self.ring_event_path[slot]=event_path
        self.ring_event_meta[slot]=event_meta.float()
        self.ring_event_valid[slot]=event_valid
        self.ring_chip[slot]=chip.flatten(1).to(torch.float16)
        self.ring_scalar[slot]=scalar.to(torch.float16)
        self.ring_valid[slot]=observed
        x = {}
        if make_output:
            # 使用 Python 日期下标，避免循环中 CUDA 标量索引反复同步到 CPU。
            order=[(slot-self.cfg.lookback+1+j)%self.cfg.lookback for j in range(self.cfg.lookback)]
            aligned_chip,aligned_scalar=self._aligned_history(order,safe_close)
            aligned_meta=self.ring_event_meta[order].clone()
            anchor_shift=(self.ring_close[order].clamp_min(1e-8).log()-safe_close.clamp_min(1e-8).log()[None])[:,:,None]
            for column in (0,1,2,4,5):
                aligned_meta[:,:,:,column]+=anchor_shift
            x={"chip":aligned_chip,
               "scalar":aligned_scalar,
               "chip_valid":self.ring_valid[order].permute(1,0).contiguous(),
               "history_valid":self.ring_exists[order].permute(1,0).contiguous(),
               "event_path":self.ring_event_path[order].transpose(0,1).contiguous(),
               "event_meta":aligned_meta.transpose(0,1).contiguous(),
               "event_valid":self.ring_event_valid[order].transpose(0,1).contiguous()}
        self._advance_day(close,minute_volume,minute_valid)
        return x

    def _advance_day(self, close, minute_volume, minute_valid):
        self.previous_close=close.clone()
        self.volume_history[self.volume_pos]=torch.where(
            minute_valid.T, minute_volume.T, torch.nan)
        self.volume_pos=(self.volume_pos+1)%20
        self.volume_count=min(20,self.volume_count+1)
        self.ring_pos=(self.ring_pos+1)%self.cfg.lookback
        self.days+=1


class CostTraceVLevel(nn.Module):
    """Two-dimensional event maps write gated content to 96 chip price bins."""
    def __init__(self, cfg):
        super().__init__()
        self.feature_cfg = CostTraceConfig(lookback=40)
        self.feature_stream = None
        self.chunk_size = cfg.costtrace_chunk_size
        self.cache_events = cfg.costtrace_cache_events
        self._event_cache = None
        self._inference_cache = {}
        d = cfg.hidden
        self.bins = 96
        self.event_encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
        )
        self.event_project = nn.Linear(32, 32)
        self.event_position = nn.Linear(1, 32)
        self.phase_position = nn.Parameter(torch.zeros(3,32))
        self.chip_shallow = nn.Conv1d(7, 16, 5, padding=2)
        self.price_tail = nn.Sequential(nn.Conv1d(16,32,5,stride=2,padding=2), nn.GELU(),
                                        nn.Conv1d(32,32,3,stride=2,padding=1), nn.GELU())
        self.price_project = nn.Sequential(nn.Linear(32*24,64), nn.LayerNorm(64), nn.GELU())
        self.query_norm = nn.LayerNorm(48)
        self.query = nn.Linear(48, 32)
        self.gate = nn.Linear(48, 16)
        self.event_key = nn.Linear(32, 32, bias=False)
        self.phase_key = nn.Linear(32, 32, bias=False)
        self.phase_score = nn.Linear(32, 1, bias=False)
        self.position_score = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.empty_score = nn.Parameter(torch.tensor(0.0))
        self.content = nn.Linear(32, 16)
        self.quality_content = nn.Linear(32,16,bias=False)
        self.quality = nn.Sequential(nn.Linear(4,1), nn.Tanh())
        self.scalar_encoder = nn.Sequential(nn.Linear(28, 32), nn.LayerNorm(32), nn.GELU())
        self.daily_fuse = nn.Sequential(nn.Linear(64 + 32 + 2, d), nn.LayerNorm(d), nn.GELU())
        self.tcn = nn.Sequential(*(CausalBlock(d, dilation, cfg.dropout)
                                   for dilation in (1, 2, 4, 8, 16)))
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d // 2, 1))

    def encode_event_paths(self, selected):
        # 输入仅包含有效事件；支持紧凑路径和单独检查时使用的完整图像。
        if selected.ndim == 3:
            # 紧凑路径 [事件,2,41]，仅为选中的事件重建 [事件,2,64,41] 图像。
            bins_at = selected[:,0].long()
            grid = torch.arange(64,device=selected.device)[None,:,None]
            low = torch.minimum(bins_at[:,:-1],bins_at[:,1:])[:,None]
            high = torch.maximum(bins_at[:,:-1],bins_at[:,1:])[:,None]
            traced = (grid >= low)&(grid <= high)
            images = selected.new_zeros(selected.shape[0],2,64,41)
            images[:,0,:,1:] = traced.to(images.dtype)
            images[:,1,:,1:] = traced*selected[:,1,None,1:]
        else:
            images = selected
        # 空 batch 仍经过算子，保持零梯度，使 AdamW 的参数更新语义不变。
        h = self.event_encoder(images)
        h = F.adaptive_avg_pool2d(h, (8, 11)).mean(dim=2).transpose(1, 2)
        h = self.event_project(h)
        groups = ((0, 4), (4, 7), (7, 11))
        return torch.stack([h[:,a:b].mean(dim=1) for a,b in groups],dim=1)

    def encode_events(self, maps, meta, valid, content=None):
        # 恢复四个事件位置，再加入时间与阶段编码；这部分随每日预测正常求导。
        if content is None:
            n,e = maps.shape[:2]
            indices = valid.flatten().nonzero(as_tuple=True)[0]
            selected = maps.flatten(0,1).index_select(0,indices)
            encoded = self.encode_event_paths(selected)
            content = encoded.new_zeros(n*e,3,32).index_copy(0,indices,encoded).reshape(n,e,3,32)
        phases = F.layer_norm(content + self.event_position(meta[...,3:4]).unsqueeze(2), (32,))
        phases = phases + self.phase_position
        event = phases.mean(dim=2)
        phase_valid = valid.unsqueeze(-1).expand(-1, -1, 3)
        return event, phases, content, phase_valid

    def writeback(self, chip, event_map, event_meta, event_valid):
        # Use current and previous daily chip states to build per-price queries.
        n, t, channels, bins = chip.shape
        shallow = F.gelu(self.chip_shallow(chip.reshape(n*t, channels, bins)))
        shallow = shallow.reshape(n, t, 16, bins).transpose(-1, -2)
        current, previous = shallow[:, -1], shallow[:, -2]
        written = self.write_events(current,previous,event_map,event_meta,event_valid)
        return written, shallow

    def write_events(self, current, previous, event_map, event_meta, event_valid, content=None):
        n, bins = current.shape[:2]
        state = self.query_norm(torch.cat((previous, current, current-previous), dim=-1))
        q = F.gelu(self.query(state))
        gate = torch.sigmoid(self.gate(state))

        if event_map.ndim == 5:
            event_valid = event_valid & event_map.flatten(2).abs().sum(-1).gt(0)
        event, phase, content, phase_valid = self.encode_events(event_map, event_meta, event_valid, content)
        phase_valid = event_valid.unsqueeze(-1).expand(-1, -1, 3)
        # (N,J,E,K): attention over valid phases within each event.
        phase_logits = torch.einsum("njd,nekd->njek", q, self.phase_key(phase)) / (32 ** .5)
        phase_logits = phase_logits.masked_fill(~phase_valid[:, None], -1e4)
        # An absent event has zero weights; normalize in FP32 so epsilon
        # cannot underflow to zero under FP16 autocast (which would give 0/0).
        phase_weight = torch.softmax(phase_logits.float(), dim=-1) * phase_valid[:, None].float()
        phase_weight = phase_weight / phase_weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        phase_weight = phase_weight.to(phase.dtype)
        phase_summary = torch.einsum("njek,nekd->njed", phase_weight, phase)
        event_logits = (torch.einsum("njd,ned->nje", q, self.event_key(event)) / (32 ** .5)
                        + self.phase_score(phase_summary).squeeze(-1)/(32 ** .5))
        # Price distance to start, low and window end anchors from event metadata.
        price_axis = torch.linspace(-.7, .7, bins, device=current.device, dtype=current.dtype)
        start_pos, low_pos, end_pos = event_meta[..., :3].unbind(-1)
        distance = torch.stack((price_axis[None, :, None] - start_pos[:, None, :],
                                price_axis[None, :, None] - low_pos[:, None, :],
                                price_axis[None, :, None] - end_pos[:, None, :]), dim=-1)
        distance = distance / (1.4/(bins-1))
        event_logits = event_logits + self.position_score(distance).squeeze(-1)
        # Only price bins inside the event's observed range may read it.
        matched = (event_valid[:,None] &
                   (price_axis[None,:,None] >= event_meta[:,None,:,4]) &
                   (price_axis[None,:,None] <= event_meta[:,None,:,5]))
        event_logits = event_logits.float().masked_fill(~matched, -torch.inf)
        empty = self.empty_score.expand(n, bins, 1)
        weights = torch.softmax(torch.cat((event_logits, empty.float()), dim=-1), dim=-1)[..., :-1].to(phase.dtype)

        quality = self.quality(event_meta[...,6:10]).squeeze(-1)
        content = self.content(content) + quality[...,None,None]*self.quality_content(content)
        write = torch.einsum("nje,njek,nekd->njd", weights, phase_weight, content)
        write = gate * write
        return current + write

    def encode_history(self, chip, paths, meta, valid, content=None):
        # 每块保留完整股票历史，浅层卷积只计算一次，并复用为下一日的前日特征。
        n,t = chip.shape[:2]
        shallow = F.gelu(self.chip_shallow(chip.flatten(0,1)))
        shallow = shallow.reshape(n,t,16,self.bins).transpose(-1,-2)
        first = F.gelu(self.chip_shallow(torch.zeros_like(chip[:,0]))).transpose(-1,-2)
        previous = torch.cat((first[:,None],shallow[:,:-1]),dim=1)
        written = self.write_events(shallow.reshape(n*t,self.bins,16),
                                    previous.reshape(n*t,self.bins,16),
                                    paths.reshape(n*t,4,2,41),meta.reshape(n*t,4,10),
                                    valid.reshape(n*t,4),
                                    None if content is None else content.reshape(n*t,4,3,32))
        daily = self.price_project(self.price_tail(written.transpose(1,2)).flatten(1))
        return daily.reshape(n,t,64)

    def begin_accumulation(self):
        # 每次参数更新后丢弃旧编码，缓存不会跨越不同权重版本。
        self._event_cache = {} if self.cache_events else None
        self._inference_cache.clear()

    def cached_event_content(self, features, dates, stock_ids=None, cache=None):
        # 相邻预测日共享历史事件；每个日期只保存有效事件及其独立梯度叶子。
        n,_,events = features['event_path'].shape[:3]
        cache = self._event_cache if cache is None else cache
        trainable = self.training and torch.is_grad_enabled()
        # 无有效损失的日期可能不触发参数更新，只清理已过期且尚无梯度的记录。
        for date in tuple(cache):
            if date < dates[0] and cache[date]['value'].grad is None:
                del cache[date]
        result = []
        chunk = max(1,self.chunk_size*events)
        for offset,date in enumerate(dates):
            if date not in cache:
                valid = features['event_valid'][:,offset]
                indices = valid.flatten().nonzero(as_tuple=True)[0]
                packed = features['event_path'][:,offset].reshape(n*events,2,41).index_select(0,indices)
                amp = torch.is_autocast_enabled(packed.device.type)
                dtype = packed.dtype if amp else self.event_project.weight.dtype
                with torch.no_grad():
                    parts = [self.encode_event_paths(packed[start:start+chunk].to(dtype))
                             for start in range(0,max(len(packed),1),chunk)]
                    encoded = torch.cat(parts)
                value = encoded.float().detach().requires_grad_(True) if trainable else encoded.detach()
                lookup = torch.zeros(n*events,dtype=torch.long,device=packed.device)
                lookup[indices] = torch.arange(1,len(indices)+1,device=packed.device)
                cache[date] = dict(value=value,lookup=lookup.reshape(n,events))
                if trainable:
                    cache[date].update(paths=packed,amp=amp,
                                       amp_dtype=torch.get_autocast_dtype(packed.device.type),dtype=dtype)
            record = cache[date]
            lookup = record['lookup']
            if stock_ids is not None:
                lookup = lookup.index_select(0,stock_ids)
            table = torch.cat((record['value'].new_zeros(1,3,32),record['value']))
            result.append(table[lookup])
        return torch.stack(result,dim=1)

    def backward_accumulation(self):
        # 每日反向先累积到编码叶子；更新参数前按链式法则回传 CNN 的全部梯度。
        records = self._event_cache
        self._event_cache = None
        if not records:
            return
        parameters = tuple(self.event_encoder.parameters())+tuple(self.event_project.parameters())
        direct_grads = [parameter.grad for parameter in parameters]
        gradients = [None]*len(parameters)
        chunk = max(1,self.chunk_size*4)
        for record in records.values():
            gradient = record['value'].grad
            if gradient is None:
                continue
            paths = record['paths']
            for start in range(0,max(len(paths),1),chunk):
                for parameter in parameters:
                    parameter.grad = None
                with torch.enable_grad(), torch.autocast(device_type=paths.device.type,
                                                         enabled=record['amp'],dtype=record['amp_dtype']):
                    content = self.encode_event_paths(paths[start:start+chunk].to(record['dtype']))
                incoming = gradient[start:start+chunk]
                # 仅在半精度梯度过大时缩放，避免固定除以 accum 造成小梯度下溢。
                factor = (incoming.abs().amax()/1024).clamp_min(1) if record['amp'] and incoming.numel() else 1
                content.float().backward(incoming/factor)
                for i,parameter in enumerate(parameters):
                    if parameter.grad is not None:
                        value = parameter.grad*factor
                        gradients[i] = value if gradients[i] is None else gradients[i]+value
        for parameter,gradient,direct in zip(parameters,gradients,direct_grads):
            parameter.grad = gradient
            if direct is not None:
                parameter.grad = direct if parameter.grad is None else parameter.grad+direct

    def reset_stream(self, stocks, device):
        self.feature_stream = CostTraceFeatureStream(stocks, self.feature_cfg, device)
        self._inference_cache.clear()
        if self._event_cache is not None:
            self._event_cache.clear()

    def snapshot_stream(self):
        return self.feature_stream.snapshot()

    def restore_stream(self, state):
        self.feature_stream.restore(state)
        self._inference_cache.clear()

    def load_state_dict(self, *args, **kwargs):
        # 加载权重后，旧权重对应的训练和推理缓存都失效。
        self._event_cache = None
        self._inference_cache.clear()
        return super().load_state_dict(*args, **kwargs)

    def train(self, mode=True):
        if mode != self.training:
            self._inference_cache.clear()
        return super().train(mode)

    @torch.no_grad()
    def update_stream(self, raw, make_events=True):
        if self.feature_stream is None:
            self.reset_stream(raw['close'].numel(), raw['close'].device)
        return self.feature_stream.step(raw, make_events, make_output=not raw.get('_warmup', False))

    def forward(self, x):
        if 'chip' not in x:
            if x.get('_reset_stream', False):
                self.reset_stream(x['close'].numel(), x['close'].device)
            with torch.autocast(device_type=x['close'].device.type, enabled=False):
                features = self.update_stream(x, make_events=x.get('_make_events', True))
            if x.get('_warmup', False):
                return x['close'].new_empty(0)
            content = None
            if self.training and torch.is_grad_enabled() and self._event_cache is not None:
                dates = range(self.feature_stream.days-self.feature_cfg.lookback,self.feature_stream.days)
                content = self.cached_event_content(features,dates,x.get('_stock_index'))
            elif self.cache_events and not self.training and not torch.is_grad_enabled():
                dates = range(self.feature_stream.days-self.feature_cfg.lookback,self.feature_stream.days)
                content = self.cached_event_content(features,dates,x.get('_stock_index'),self._inference_cache)
            if '_stock_index' in x:
                ids = x['_stock_index']
                features = {name: value.index_select(0, ids) for name,value in features.items()}
            if content is not None:
                features['event_content'] = content
            x = features
        device_type = x['chip'].device.type
        dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else torch.float32
        chip = x["chip"].to(dtype=dtype)
        if chip.ndim == 2:
            chip = chip.unsqueeze(1)
        elif chip.ndim == 3 and chip.shape[-2:] == (7, self.bins):
            chip = chip.unsqueeze(1)
        n, t, _ = chip.shape
        chip = chip.reshape(n, t, 7, self.bins)
        if n == 0:
            return chip.new_empty(0)
        exists = x['history_valid'].reshape(n,t,1).to(chip.dtype)
        chip = chip * exists[...,None]
        paths = x['event_path'].to(dtype=dtype).reshape(n,t,4,2,41)
        metadata = x['event_meta'].reshape(n,t,4,10).to(dtype)
        valid = x['event_valid'].reshape(n,t,4)
        content = x.get('event_content')
        if content is not None:
            content = content.to(dtype=dtype)
        stocks_per_chunk = max(1,self.chunk_size//t)
        encoded=[]
        # 分块和 checkpoint 继续限制显存，只保存紧凑路径，不缓存可训练编码结果。
        for start in range(0,n,stocks_per_chunk):
            block = slice(start,start+stocks_per_chunk)
            args = (chip[block],paths[block],metadata[block],valid[block])
            if content is not None:
                args += (content[block],)
            # 编码器没有随机算子，无需为每一块保存/恢复随机状态。
            encoded.append(checkpoint(self.encode_history,*args,use_reentrant=False,preserve_rng_state=False)
                           if self.training and torch.is_grad_enabled() else self.encode_history(*args))
        price_daily = torch.cat(encoded)
        scalar = self.scalar_encoder(x['scalar'].to(dtype=dtype).reshape(n,t,28)*exists)
        mask = x['chip_valid'].reshape(n,t,1).to(chip.dtype)
        hist = self.daily_fuse(torch.cat((price_daily,scalar,exists,mask),dim=-1))
        sequence = self.tcn(hist.transpose(1, 2))
        return self.head(sequence[:, :, -1]).squeeze(-1)


__all__ = ["CostTraceVLevel"]
