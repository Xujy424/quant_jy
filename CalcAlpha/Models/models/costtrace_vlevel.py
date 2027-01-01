"""CostTrace VLevel: event-to-chip-price matching with gated writeback."""
import torch
from torch import nn
import torch.nn.functional as F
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
        self.volume_history = torch.zeros(20, d.minute_slots, n, dtype=torch.float16, device=self.device)
        self.volume_count = self.volume_pos = 0
        self.ring_chip = torch.zeros(d.lookback, n, 7*d.chip_bins, dtype=torch.float16, device=self.device)
        self.ring_scalar = torch.zeros(d.lookback, n, 28, dtype=torch.float16, device=self.device)
        self.ring_valid = torch.zeros(d.lookback, n, dtype=torch.bool, device=self.device)
        self.ring_pos = self.days = 0

    def snapshot(self):
        tensors = ('known', 'initial', 'unpriced', 'unobserved', 'streak',
                   'observed_days', 'complete_days', 'previous_close',
                   'volume_history', 'ring_chip', 'ring_scalar', 'ring_valid')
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
        valid = torch.isfinite(values) & (values > 0) & torch.isfinite(weights) & (weights > 0)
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

    def _events(self, price, volume, baseline, anchor):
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
        prior = torch.stack([torch.roll(price, int(d), dims=1) for d in offsets], dim=1)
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
        best_score = best_score.masked_fill(~candidate | (best_score <= 0), -torch.inf)
        lows, starts, scores, event_valid = [], [], [], []
        available = best_score.clone()
        positions = torch.arange(slots, device=self.device)[None]
        for _ in range(e):
            value, low_ix = available.max(dim=1)
            offset = best_offset.gather(1, low_ix[:,None]).squeeze(1) + 1
            start_ix = low_ix - offset
            valid_event = torch.isfinite(value) & (low_ix >= radius) & (low_ix + radius < slots) & (start_ix >= 0)
            lows.append(low_ix)
            starts.append(start_ix.clamp(0,slots-1))
            scores.append(torch.where(valid_event,value,0.))
            event_valid.append(valid_event)
            available.masked_fill_((positions-low_ix[:,None]).abs() <= 2*radius, -torch.inf)
        low_ix = torch.stack(lows,1)
        start_ix = torch.stack(starts,1)
        score_value = torch.stack(scores,1)
        valid_event = torch.stack(event_valid,1)
        offsets41 = torch.arange(-radius,radius+1,device=self.device)
        path_ix = (low_ix[:,:,None]+offsets41).clamp(0,slots-1)
        path = torch.gather(price[:,None,:].expand(-1,e,-1),2,path_ix)
        valid_event = valid_event & (torch.isfinite(path) & (path > 0)).all(dim=2)
        path_vol = torch.gather(volume[:,None,:].expand(-1,e,-1),2,path_ix)
        path_base = torch.gather(baseline[:,None,:].expand(-1,e,-1),2,path_ix)
        start_price = torch.gather(price,1,start_ix)
        relative = torch.log(path.clamp_min(1e-8)/start_price[:,:,None].clamp_min(1e-8))
        bins_at = ((relative+self.cfg.chip_limit)*(bins-1)/(2*self.cfg.chip_limit)).round().long().clamp(0,bins-1)
        grid = torch.arange(bins,device=self.device)[None,None,:,None]
        lo = torch.minimum(bins_at[:,:,:-1],bins_at[:,:,1:])[:,:,None,:]
        hi = torch.maximum(bins_at[:,:,:-1],bins_at[:,:,1:])[:,:,None,:]
        traced = (grid >= lo) & (grid <= hi)
        intensity = torch.where(path_base>0,torch.log1p((path_vol/path_base.clamp_min(1e-8)).clamp_min(0))/torch.log(torch.tensor(6.,device=self.device)),0.).clamp(0,1)
        intensity = torch.nan_to_num(intensity)
        maps = torch.zeros(n,e,2,bins,2*radius+1,device=self.device,dtype=torch.float16)
        maps[:,:,0,:,1:] = (traced & valid_event[:,:,None,None]).to(torch.float16)
        maps[:,:,1,:,1:] = (traced*intensity[:,:,None,1:] * valid_event[:,:,None,None]).to(torch.float16)
        end_price = path[:,:,-1]
        metadata = torch.stack((
            torch.log(start_price.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            torch.log(torch.gather(price,1,low_ix).clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            torch.log(end_price.clamp_min(1e-8)/anchor[:,None].clamp_min(1e-8)),
            score_value, low_ix/(slots-1)),dim=-1)
        # Keep metadata finite when storing it in the half-precision feature ring.
        metadata = torch.nan_to_num(metadata, nan=0., posinf=20., neginf=-20.)
        metadata = metadata.clamp(-20., 20.).to(torch.float16)
        return maps, metadata, valid_event

    @torch.no_grad()
    def step(self, raw, make_events=True):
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
        minute_valid = torch.isfinite(minute_price) & (minute_price>0) & torch.isfinite(minute_volume) & (minute_volume>=0)
        vwap = (minute_amount / minute_volume.clamp_min(1e-8))*factor[:,None] + const[:,None]
        vwap = torch.where(torch.isfinite(vwap)&(vwap>0),vwap,minute_price)
        obs_volume = torch.where(minute_valid,minute_volume,0.)
        total_volume = obs_volume.sum(1)
        valid_frac = minute_valid.float().mean(1)

        if self.volume_count:
            baseline = self.volume_history[:self.volume_count].float().median(dim=0).values.T.contiguous()
        else:
            baseline = torch.zeros_like(minute_price)
        if make_events:
            event_map,event_meta,event_valid = self._events(minute_price,minute_volume,baseline,close)
        else:
            event_map = torch.zeros(n,self.cfg.max_events,2,self.cfg.event_bins,self.width,
                                    device=self.device,dtype=torch.float16)
            event_meta = torch.zeros(n,self.cfg.max_events,5,device=self.device,dtype=torch.float16)
            event_valid = torch.zeros(n,self.cfg.max_events,device=self.device,dtype=torch.bool)

        close_valid = torch.isfinite(close) & (close > 0)
        previous = torch.where(torch.isfinite(self.previous_close)&(self.previous_close>0),
                               self.previous_close, torch.where(close_valid,close,torch.ones_like(close)))
        safe_close = torch.where(close_valid,close,previous)
        shift = torch.nan_to_num(torch.log(previous.clamp_min(1e-8)/safe_close.clamp_min(1e-8)))
        old = self._shift_known(shift)
        daily_dist = self._scatter_distribution(vwap,obs_volume,close,self.history_grid,self.cfg.history_limit)
        daily_dist = daily_dist/total_volume[:,None].clamp_min(1e-8)
        observed = close_valid&(total_volume>0)&(turnover>0)&(volume_day>0)
        decay = torch.exp(-turnover.clamp(0,10))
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
        scalar[:,26]=torch.where(close_valid,torch.log(last_price.clamp_min(1e-8)/safe_close.clamp_min(1e-8)).abs(),0.)
        scalar[:,27]=amount_valid.float().mean(1)

        slot = self.ring_pos
        self.ring_chip[slot]=chip.flatten(1).to(torch.float16)
        self.ring_scalar[slot]=scalar.to(torch.float16)
        self.ring_valid[slot]=torch.isfinite(close)&(close>0)
        order=(torch.arange(self.cfg.lookback,device=self.device)+slot-self.cfg.lookback+1)%self.cfg.lookback
        x={"chip":self.ring_chip[order].permute(1,0,2).contiguous(),
           "scalar":self.ring_scalar[order].permute(1,0,2).contiguous(),
           "chip_valid":self.ring_valid[order].permute(1,0).contiguous(),
           "event_map":event_map.flatten(1),"event_meta":event_meta.flatten(1),
           "event_valid":event_valid}
        self.previous_close=close.clone()
        self.volume_history[self.volume_pos]=torch.nan_to_num(minute_volume.T).to(torch.float16)
        self.volume_pos=(self.volume_pos+1)%20
        self.volume_count=min(20,self.volume_count+1)
        self.ring_pos=(slot+1)%self.cfg.lookback
        self.days+=1
        return x


class CostTraceVLevel(nn.Module):
    """Two-dimensional event maps write gated content to 96 chip price bins."""
    def __init__(self, cfg):
        super().__init__()
        self.feature_cfg = CostTraceConfig(lookback=40)
        self.feature_stream = None
        d = cfg.hidden
        self.bins = 96
        self.event_encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
        )
        self.event_project = nn.Linear(32, 32)
        self.event_position = nn.Linear(5, 32)
        self.chip_shallow = nn.Conv1d(7, 16, 5, padding=2)
        self.query_norm = nn.LayerNorm(48)
        self.query = nn.Linear(48, 32)
        self.gate = nn.Linear(48, 16)
        self.event_key = nn.Linear(32, 32, bias=False)
        self.phase_key = nn.Linear(32, 32, bias=False)
        self.phase_score = nn.Linear(32, 1, bias=False)
        self.position_score = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.empty_score = nn.Parameter(torch.tensor(0.0))
        self.content = nn.Linear(32, 16)
        self.quality = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1), nn.Tanh())
        self.scalar_encoder = nn.Sequential(nn.Linear(28, 32), nn.LayerNorm(32), nn.GELU())
        self.daily_fuse = nn.Sequential(nn.Linear(16 * 24 + 32 + 2, d), nn.LayerNorm(d), nn.GELU())
        self.tcn = nn.Sequential(*(CausalBlock(d, dilation, cfg.dropout)
                                   for dilation in (1, 2, 4, 8, 16)))
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d // 2, 1))

    def encode_events(self, maps, meta, valid):
        # (N,E,2,H,W) -> (N,E,11,32), then three temporal phases.
        n, e = maps.shape[:2]
        h = self.event_encoder(maps.flatten(0, 1))
        h = F.adaptive_avg_pool2d(h, (8, 11)).mean(dim=2).transpose(1, 2)
        h = self.event_project(h).reshape(n, e, 11, 32)
        groups = ((0, 4), (4, 7), (7, 11))
        phases = torch.stack([h[:, :, a:b].mean(dim=2) for a, b in groups], dim=2)
        time = meta[..., :2].mean(dim=-1, keepdim=True)
        phases = phases + self.event_position(meta).unsqueeze(2) + time.unsqueeze(2)
        phases = F.layer_norm(phases, (32,))
        event = phases.mean(dim=2)
        phase_valid = valid.unsqueeze(-1).expand(-1, -1, 3)
        return event, phases, phase_valid

    def writeback(self, chip, event_map, event_meta, event_valid):
        # Use current and previous daily chip states to build per-price queries.
        n, t, channels, bins = chip.shape
        shallow = F.gelu(self.chip_shallow(chip.reshape(n*t, channels, bins)))
        shallow = shallow.reshape(n, t, 16, bins).transpose(-1, -2)
        current, previous = shallow[:, -1], shallow[:, -2]
        state = self.query_norm(torch.cat((previous, current, current-previous), dim=-1))
        q = self.query(state)
        gate = torch.sigmoid(self.gate(state))

        event, phase, phase_valid = self.encode_events(event_map, event_meta, event_valid)
        event_valid = event_valid & event_map.flatten(2).abs().sum(-1).gt(0)
        phase_valid = event_valid.unsqueeze(-1).expand(-1, -1, 3)
        # (N,J,E,K): attention over valid phases within each event.
        phase_logits = torch.einsum("njd,nekd->njek", q, self.phase_key(phase)) / (32 ** .5)
        phase_logits = phase_logits.masked_fill(~phase_valid[:, None], -1e4)
        phase_weight = torch.softmax(phase_logits, dim=-1) * phase_valid[:, None].to(q.dtype)
        phase_weight = phase_weight / phase_weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        phase_summary = torch.einsum("njek,nekd->njed", phase_weight, phase)
        event_logits = (torch.einsum("njd,ned->nje", q, self.event_key(event)) / (32 ** .5)
                        + self.phase_score(phase_summary).squeeze(-1))
        # Price distance to start, low and window end anchors from event metadata.
        price_axis = torch.linspace(-.7, .7, bins, device=chip.device, dtype=chip.dtype)
        start_pos, low_pos, end_pos = event_meta[..., :3].unbind(-1)
        distance = torch.stack((price_axis[None, :, None] - start_pos[:, None, :],
                                price_axis[None, :, None] - low_pos[:, None, :],
                                price_axis[None, :, None] - end_pos[:, None, :]), dim=-1)
        event_logits = event_logits + self.position_score(distance).squeeze(-1)
        event_logits = event_logits.masked_fill(~event_valid[:, None], -1e4)
        empty = self.empty_score.expand(n, bins, 1)
        weights = torch.softmax(torch.cat((event_logits, empty), dim=-1), dim=-1)[..., :-1]

        content0 = self.content(phase)
        quality = self.quality(event_meta).squeeze(-1)
        content = content0 * (1 + quality[..., None, None])
        write = torch.einsum("nje,njek,nekd->njd", weights, phase_weight, content)
        write = gate * write
        return current + write, shallow

    def reset_stream(self, stocks, device):
        self.feature_stream = CostTraceFeatureStream(stocks, self.feature_cfg, device)

    def snapshot_stream(self):
        return self.feature_stream.snapshot()

    def restore_stream(self, state):
        self.feature_stream.restore(state)

    @torch.no_grad()
    def update_stream(self, raw, make_events=True):
        if self.feature_stream is None:
            self.reset_stream(raw['close'].numel(), raw['close'].device)
        return self.feature_stream.step(raw, make_events)

    def forward(self, x):
        if 'chip' not in x:
            if x.get('_reset_stream', False):
                self.reset_stream(x['close'].numel(), x['close'].device)
            with torch.autocast(device_type=x['close'].device.type, enabled=False):
                features = self.update_stream(x, make_events=x.get('_make_events', True))
            if x.get('_warmup', False):
                return x['close'].new_empty(0)
            x = features
        autocast = torch.is_autocast_enabled()
        dtype = x["chip"].dtype if autocast else torch.float32
        chip = x["chip"].to(dtype=dtype)
        if chip.ndim == 2:
            chip = chip.unsqueeze(1)
        elif chip.ndim == 3 and chip.shape[-2:] == (7, self.bins):
            chip = chip.unsqueeze(1)
        n, t, _ = chip.shape
        chip = chip.reshape(n, t, 7, self.bins)
        event_map = x["event_map"].to(dtype=dtype).reshape(n, 4, 2, 64, 41)
        event_meta = x["event_meta"].to(dtype=dtype).reshape(n, 4, 5)
        event_valid = x["event_valid"].reshape(n, 4).bool()
        price, shallow = self.writeback(chip, event_map, event_meta, event_valid)
        # The final price-axis convolution happens after local event writeback.
        price_daily = F.gelu(self.chip_shallow(chip[:, -1]))
        written = price.transpose(1, 2)
        daily = F.adaptive_avg_pool1d(price_daily + written, 24).flatten(1)
        scalar = self.scalar_encoder(x["scalar"].to(dtype=dtype).reshape(n, t, 28))
        mask = x["chip_valid"].reshape(n, t, 1).to(chip.dtype)
        event_flag = event_valid.any(dim=1, keepdim=True).to(chip.dtype)
        fused = self.daily_fuse(torch.cat((daily, scalar[:, -1], mask[:, -1], event_flag), dim=-1))
        # Keep the temporal chip/scalar history in a lightweight causal TCN.
        historical_price = F.adaptive_avg_pool1d(
            F.gelu(self.chip_shallow(chip.reshape(n*t, 7, self.bins))), 24
        ).flatten(1).reshape(n, t, -1)
        hist = self.daily_fuse(torch.cat((historical_price, scalar,
                                         mask, torch.zeros_like(mask)), dim=-1))
        hist = torch.cat((hist[:, :-1], fused[:, None]), dim=1)
        sequence = self.tcn(hist.transpose(1, 2))
        return self.head(sequence[:, :, -1]).squeeze(-1)


__all__ = ["CostTraceVLevel"]
