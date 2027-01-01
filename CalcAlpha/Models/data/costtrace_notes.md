# CostTrace implementation notes

Reference: the supplied Xingye Securities presentation dated 2026-11-27.
Page numbers below refer to physical PDF pages, including cover/dividers.

## Implemented corrections

- Pages 8-10: minute VWAP uses amount/volume. Missing prices are not replaced
  by minute close. Observed volume normalizes the daily trading distribution;
  reliable daily volume normalizes new chip mass. Missing prices accumulate
  in unpriced mass; unreliable quantities invalidate known-price tracking.
- Pages 9-12: daily and minute volume/amount units are reconciled; known chip,
  initial unknown, unpriced and unobserved mass are normalized together.
  Historical wide distributions are reprojected relative to the prediction
  date's adjusted close. Narrow-grid spill is retained as scalar information.
  All six distribution channels use the same 96x encoding scale.
- Pages 12-13: history existence and observation validity are separate masks;
  absent inputs are zeroed. Two further price convolutions follow writeback.
- Pages 24-25: invalid full event windows are rejected before greedy selection;
  overlapping candidates are suppressed. Volume baselines use preceding dates
  only, exclude missing observations, and remain FP32 to avoid FP16 overflow.
- Pages 26-29: event content and matching representations are separate; matching
  has time and phase positions. Price distances use bin-spacing units. Events
  are restricted to their observed price range. A null option handles unmatched
  bins, producing exactly zero correction. Stage normalization is FP32.
- Page 29: writeback uses independent base and quality projections, with quality
  inputs for recovery, volume change and price/volume coverage. Every historical
  date is written back before the 40-date TCN. Compact event paths are retained;
  rasterization and neural encoding are checkpointed in bounded chunks.

## Explicit implementation choices and remaining differences

- The presentation does not specify a numeric quantity/amount reconciliation
  tolerance, event raster limits, or the exact log-volume intensity transform.
  Current choices are 1% relative tolerance, +/-0.7 raster limits and
  clip(log1p(volume/baseline)/log(6), 0, 1). These are configuration choices,
  not reported research parameters.
- This remains a chip/scalar/event implementation. The preceding Group model's
  separate daily OHLC/VWAP path, five-minute branch and Size/Liquidity group
  prediction heads are not reproduced. Some of the 28 scalar channels remain
  proxies rather than the full quality definitions in the presentation.
- Explicit float-share anomaly detection is not available from the current
  metadata. Loss of mass beyond the wide grid is conservatively assigned to
  unobserved mass; this is not an exact reconstruction of out-of-grid prices.
- Dense event windows currently require complete valid prices; partial-window
  stage coverage is not inferred. This is a conservative data policy.
- New daily fields: amount, low_adj and high_adj. Regenerate metadata using
  `python -m CalcAlpha.Models.data.costtrace` and retrain; old checkpoints are
  structurally incompatible with the corrected event and price encoders.

CPU verification covered no-event/no-match identity, missing minute data,
mass conservation, historical anchor shifts, state replay and finite gradients
through optimizer updates. It did not include a full real-data training window
or CUDA/AMP execution.
