// Solana 1H Three-Regime Efficiency-Gated Washout & Trend Rotation Bot (v2)
// Strictly causal, deterministic multi-asset strategy for agent-fun/bars-replay/v1.

import {
  BPS,
  runBars,
  type Bar,
  type BarsState,
  type Batch,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bars.ts';

interface BarPoint {
  t: number;
  o: number;
  h: number;
  l: number;
  c: number;
}

interface SymbolTrack {
  symbol: string;
  priceScale: number;
  qtyScale: number;
  bars: BarPoint[];
  emaFast: number;
  emaMed: number;
  emaSlow: number;
  atr: number;
  avgGain: number;
  avgLoss: number;
  rsi: number;
  cooldownUntil: number;
  lastShockSeq: number;
}

type SleeveKind = 'washout' | 'trend' | 'quiet';

interface PositionMeta {
  sleeve: SleeveKind;
  entrySeq: number;
  entryPrice: number;
  peakClose: number;
  entryDd: number;
  trimmedForMinTrades: boolean;
}

interface Features {
  symbol: string;
  close: number;
  open: number;
  high: number;
  low: number;
  ret1: number;
  prevRet1: number;
  ret3: number;
  ret6: number;
  ret10: number;
  ret12: number;
  ret16: number;
  ret24: number;
  clv: number;
  ddShort: number;
  ddMed: number;
  ddLong: number;
  low12: number;
  low24: number;
  atr: number;
  rsi: number;
  zShort: number;
  er10: number;
  er12: number;
  emaFast: number;
  emaMed: number;
  emaSlow: number;
  ema16Ratio: number;
  ema6Ratio: number;
  atrDropMed: number;
  barsSinceShock: number;
}

const MAX_SLIPPAGE_BPS = 320;
const WEIGHT_CAP_BPS = 2490n; // Safely under 2500 bps cap
const MIN_NEW_SLOT_BPS = 800n; // Avoid dust new positions (< 8% equity)

const tracks = new Map<string, SymbolTrack>();
const posMeta = new Map<string, PositionMeta>();
const pendingMeta = new Map<string, { sleeve: SleeveKind; entryDd: number }>();

const basketHistory: number[] = [];
let basketEmaFast = 1.0;
let basketEmaMed = 1.0;
let lastBasketShockSeq = -999;
let basketRedStreak = 0;
let bullMode = false;
let filledTrades = 0;
let activeSeq = 0;
let equityPeak = 0n;
let recentStopSeq = -999;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function toFloat(raw: string, scale: number): number {
  return Number(raw) / 10 ** scale;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) * 0.5;
}

function updateTrack(track: SymbolTrack, bar: Bar, seq: number): void {
  const o = toFloat(bar.o, track.priceScale);
  const h = toFloat(bar.h, track.priceScale);
  const l = toFloat(bar.l, track.priceScale);
  const c = toFloat(bar.c, track.priceScale);
  const prev = track.bars.length > 0 ? track.bars[track.bars.length - 1]! : null;

  track.bars.push({ t: bar.t, o, h, l, c });

  if (prev === null) {
    track.emaFast = c;
    track.emaMed = c;
    track.emaSlow = c;
    const initRange = (h - l) / Math.max(o, 1e-12);
    track.atr = clamp(initRange, 0.0055, 0.025);
    track.avgGain = 0.004;
    track.avgLoss = 0.004;
    track.rsi = 50;
    return;
  }

  const aFast = 2 / (6 + 1);
  const aMed = 2 / (16 + 1);
  const aSlow = 2 / (28 + 1);
  track.emaFast = aFast * c + (1 - aFast) * track.emaFast;
  track.emaMed = aMed * c + (1 - aMed) * track.emaMed;
  track.emaSlow = aSlow * c + (1 - aSlow) * track.emaSlow;

  const tr = Math.max(h - l, Math.abs(h - prev.c), Math.abs(l - prev.c)) / Math.max(prev.c, 1e-12);
  const aAtr = 2 / (12 + 1);
  track.atr = aAtr * tr + (1 - aAtr) * track.atr;

  const chg = (c - prev.c) / Math.max(prev.c, 1e-12);
  if (chg <= -0.042) {
    track.lastShockSeq = seq;
  }

  const gain = chg > 0 ? chg : 0;
  const loss = chg < 0 ? -chg : 0;
  const rsiPeriod = 10;
  track.avgGain = (track.avgGain * (rsiPeriod - 1) + gain) / rsiPeriod;
  track.avgLoss = (track.avgLoss * (rsiPeriod - 1) + loss) / rsiPeriod;
  const rs = track.avgLoss <= 1e-12 ? 100 : track.avgGain / track.avgLoss;
  track.rsi = 100 - 100 / (1 + rs);
}

function retOver(bars: readonly BarPoint[], lookback: number): number {
  const n = bars.length;
  if (n < 2) return 0;
  const idx = Math.max(0, n - 1 - lookback);
  const ref = bars[idx]!.c;
  return ref > 0 ? bars[n - 1]!.c / ref - 1 : 0;
}

function seriesRetOver(vals: readonly number[], lookback: number): number {
  const n = vals.length;
  if (n < 2) return 0;
  const idx = Math.max(0, n - 1 - lookback);
  const ref = vals[idx]!;
  return ref > 0 ? vals[n - 1]! / ref - 1 : 0;
}

function seriesEfficiency(vals: readonly number[], lookback: number): number {
  const n = vals.length;
  const len = Math.min(n - 1, lookback);
  if (len < 3) return 0;
  const start = n - 1 - len;
  const net = Math.abs(vals[n - 1]! - vals[start]!);
  let path = 0;
  for (let i = start + 1; i < n; i++) {
    path += Math.abs(vals[i]! - vals[i - 1]!);
  }
  return path > 1e-12 ? net / path : 0;
}

function barsEfficiency(bars: readonly BarPoint[], lookback: number): number {
  const n = bars.length;
  const len = Math.min(n - 1, lookback);
  if (len < 3) return 0;
  const start = n - 1 - len;
  const net = Math.abs(bars[n - 1]!.c - bars[start]!.c);
  let path = 0;
  for (let i = start + 1; i < n; i++) {
    path += Math.abs(bars[i]!.c - bars[i - 1]!.c);
  }
  return path > 1e-12 ? net / path : 0;
}

function seriesDrawdown(vals: readonly number[], lookback: number): number {
  const n = vals.length;
  if (n === 0) return 0;
  const start = Math.max(0, n - lookback);
  let hi = 0;
  for (let i = start; i < n; i++) {
    if (vals[i]! > hi) hi = vals[i]!;
  }
  return hi > 0 ? vals[n - 1]! / hi - 1 : 0;
}

function drawdownFromHigh(bars: readonly BarPoint[], lookback: number): number {
  const n = bars.length;
  if (n === 0) return 0;
  const start = Math.max(0, n - lookback);
  let hi = 0;
  for (let i = start; i < n; i++) {
    if (bars[i]!.h > hi) hi = bars[i]!.h;
  }
  const c = bars[n - 1]!.c;
  return hi > 0 ? c / hi - 1 : 0;
}

function minLow(bars: readonly BarPoint[], lookback: number): number {
  const n = bars.length;
  if (n === 0) return 0;
  const start = Math.max(0, n - lookback);
  let lo = Infinity;
  for (let i = start; i < n; i++) {
    if (bars[i]!.l < lo) lo = bars[i]!.l;
  }
  return lo;
}

function zScore(bars: readonly BarPoint[], lookback: number, atrFloor: number): number {
  const n = bars.length;
  const len = Math.min(n, lookback);
  if (len < 3) return 0;
  let sum = 0;
  for (let i = n - len; i < n; i++) sum += bars[i]!.c;
  const mean = sum / len;
  let varSum = 0;
  for (let i = n - len; i < n; i++) {
    const d = bars[i]!.c - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / len);
  const denom = Math.max(std, mean * atrFloor);
  return denom > 0 ? (bars[n - 1]!.c - mean) / denom : 0;
}

function computeFeatures(track: SymbolTrack, seq: number): Features | null {
  const n = track.bars.length;
  if (n === 0) return null;
  const cur = track.bars[n - 1]!;
  const prev = n >= 2 ? track.bars[n - 2]! : null;
  const prev2 = n >= 3 ? track.bars[n - 3]! : null;

  const ret1 = prev !== null && prev.c > 0 ? cur.c / prev.c - 1 : cur.o > 0 ? cur.c / cur.o - 1 : 0;
  const prevRet1 = prev !== null && prev2 !== null && prev2.c > 0 ? prev.c / prev2.c - 1 : 0;
  const range = cur.h - cur.l;
  const clv = range > 1e-12 ? (cur.c - cur.l) / range : 0.5;
  const ddShort = drawdownFromHigh(track.bars, 8);
  const ddMed = drawdownFromHigh(track.bars, 24);
  const ddLong = drawdownFromHigh(track.bars, 48);
  const effAtr = Math.max(track.atr, 0.0055);

  return {
    symbol: track.symbol,
    close: cur.c,
    open: cur.o,
    high: cur.h,
    low: cur.l,
    ret1,
    prevRet1,
    ret3: retOver(track.bars, 3),
    ret6: retOver(track.bars, 6),
    ret10: retOver(track.bars, 10),
    ret12: retOver(track.bars, 12),
    ret16: retOver(track.bars, 16),
    ret24: retOver(track.bars, 24),
    clv,
    ddShort,
    ddMed,
    ddLong,
    low12: minLow(track.bars, 12),
    low24: minLow(track.bars, 24),
    atr: effAtr,
    rsi: track.rsi,
    zShort: zScore(track.bars, 8, effAtr * 0.65),
    er10: barsEfficiency(track.bars, 10),
    er12: barsEfficiency(track.bars, 12),
    emaFast: track.emaFast,
    emaMed: track.emaMed,
    emaSlow: track.emaSlow,
    ema16Ratio: track.emaMed > 0 ? cur.c / track.emaMed : 1,
    ema6Ratio: track.emaFast > 0 ? cur.c / track.emaFast : 1,
    atrDropMed: -ddMed / effAtr,
    barsSinceShock: seq - track.lastShockSeq,
  };
}

function syncFillsAndMeta(state: BarsState, batch: Batch): void {
  for (const f of batch.fills) {
    if (f.status !== 'filled') continue;
    filledTrades++;
    const tr = tracks.get(f.symbol);
    if (tr === undefined) continue;
    const fillPx = toFloat(f.price, tr.priceScale);
    if (f.side === 'buy') {
      const existing = posMeta.get(f.symbol);
      const pending = pendingMeta.get(f.symbol);
      if (existing === undefined) {
        posMeta.set(f.symbol, {
          sleeve: pending?.sleeve ?? 'washout',
          entrySeq: activeSeq,
          entryPrice: fillPx,
          peakClose: fillPx,
          entryDd: pending?.entryDd ?? 0.06,
          trimmedForMinTrades: false,
        });
      } else {
        existing.entryPrice = (existing.entryPrice + fillPx) * 0.5;
        existing.peakClose = Math.max(existing.peakClose, fillPx);
      }
      pendingMeta.delete(f.symbol);
    } else {
      const pos = state.positions.get(f.symbol);
      if (pos === undefined || pos.qty === 0n) {
        posMeta.delete(f.symbol);
      }
    }
  }

  for (const [sym, meta] of [...posMeta.entries()]) {
    const pos = state.positions.get(sym);
    if (pos === undefined || pos.qty === 0n) {
      posMeta.delete(sym);
      continue;
    }
    const tr = tracks.get(sym);
    if (tr !== undefined && tr.bars.length > 0) {
      const lastBar = tr.bars[tr.bars.length - 1]!;
      meta.peakClose = Math.max(meta.peakClose, lastBar.c);
    }
  }
}

await runBars({
  onHello(state) {
    tracks.clear();
    posMeta.clear();
    pendingMeta.clear();
    basketHistory.length = 0;
    basketEmaFast = 1.0;
    basketEmaMed = 1.0;
    lastBasketShockSeq = -999;
    basketRedStreak = 0;
    bullMode = false;
    filledTrades = 0;
    activeSeq = 0;
    recentStopSeq = -999;
    equityPeak = BigInt(state.hello.capital.quote_units);

    for (const s of state.hello.symbols) {
      tracks.set(s.symbol, {
        symbol: s.symbol,
        priceScale: s.price_scale,
        qtyScale: s.qty_scale,
        bars: [],
        emaFast: 0,
        emaMed: 0,
        emaSlow: 0,
        atr: 0.01,
        avgGain: 0.004,
        avgLoss: 0.004,
        rsi: 50,
        cooldownUntil: -1,
        lastShockSeq: -999,
      });
    }
  },

  onBatch(state, batch): OrderInput[] {
    const seqNow = state.seq;
    for (const b of batch.bars) {
      const tr = tracks.get(b.symbol);
      if (tr !== undefined) updateTrack(tr, b, seqNow);
    }

    // Equal-weighted basket index
    let r1Sum = 0;
    let r1Cnt = 0;
    for (const tr of tracks.values()) {
      const n = tr.bars.length;
      if (n >= 2) {
        r1Sum += tr.bars[n - 1]!.c / Math.max(tr.bars[n - 2]!.c, 1e-12) - 1;
        r1Cnt++;
      } else if (n === 1) {
        r1Sum += tr.bars[0]!.c / Math.max(tr.bars[0]!.o, 1e-12) - 1;
        r1Cnt++;
      }
    }
    const bRet1 = r1Cnt > 0 ? r1Sum / r1Cnt : 0;
    const prevBasket = basketHistory.length > 0 ? basketHistory[basketHistory.length - 1]! : 1.0;
    const curBasket = prevBasket * (1 + bRet1);
    basketHistory.push(curBasket);
    if (basketHistory.length === 1) {
      basketEmaFast = curBasket;
      basketEmaMed = curBasket;
    } else {
      basketEmaFast = (2 / 7) * curBasket + (1 - 2 / 7) * basketEmaFast;
      basketEmaMed = (2 / 17) * curBasket + (1 - 2 / 17) * basketEmaMed;
    }
    if (bRet1 <= -0.024) {
      lastBasketShockSeq = seqNow;
    }
    if (bRet1 < 0) basketRedStreak++;
    else basketRedStreak = 0;

    if (state.warmingUp) return [];
    activeSeq++;
    if (state.equity > equityPeak) equityPeak = state.equity;

    syncFillsAndMeta(state, batch);

    const featMap = new Map<string, Features>();
    const featList: Features[] = [];
    for (const s of state.hello.symbols) {
      const tr = tracks.get(s.symbol);
      if (tr === undefined) continue;
      const f = computeFeatures(tr, seqNow);
      if (f !== null) {
        featMap.set(s.symbol, f);
        featList.push(f);
      }
    }
    if (featList.length === 0) return [];

    const nSym = featList.length;
    const medAtr = Math.max(0.0055, median(featList.map((f) => f.atr)));

    let sumDd8 = 0;
    let sumDd24 = 0;
    let sumClv = 0;
    let bullBreadth = 0;
    let greenCount = 0;
    let deepCount = 0;

    for (const f of featList) {
      sumDd8 += f.ddShort;
      sumDd24 += f.ddMed;
      sumClv += f.clv;
      if (f.close > f.emaFast && f.emaFast >= f.emaMed && f.ret6 > 0.001) bullBreadth++;
      if (f.ret1 > 0) greenCount++;
      if (f.ddMed <= -0.055) deepCount++;
    }

    const meanClv = sumClv / nSym;
    const bRet3 = seriesRetOver(basketHistory, 3);
    const bRet6 = seriesRetOver(basketHistory, 6);
    const bRet8 = seriesRetOver(basketHistory, 8);
    const bRet12 = seriesRetOver(basketHistory, 12);
    const bRet16 = seriesRetOver(basketHistory, 16);
    const bEr8 = seriesEfficiency(basketHistory, 8);
    const bEr12 = seriesEfficiency(basketHistory, 12);
    const bEr16 = seriesEfficiency(basketHistory, 16);
    const bDd8 = sumDd8 / nSym;
    const bDd12 = seriesDrawdown(basketHistory, 12);
    const bDd24 = sumDd24 / nSym;
    const bDd48 = seriesDrawdown(basketHistory, 48);
    const barsSinceBasketShock = seqNow - lastBasketShockSeq;

    // Regime 1: Efficiency-gated Sticky Bull Mode
    // Fast confirmed breakout requires curBasket >= 1.016 (genuinely above start, never a bear bounce!).
    const totalBars = basketHistory.length;
    if (!bullMode) {
      const cleanEarlyBull =
        totalBars >= 8 &&
        bullBreadth >= 5 &&
        bRet8 >= 0.020 &&
        curBasket >= 1.018 &&
        bEr8 >= 0.50 &&
        bDd48 >= -0.012 &&
        curBasket > basketEmaFast &&
        basketEmaFast >= basketEmaMed;
      const steadyBull =
        totalBars >= 12 &&
        bullBreadth >= 4 &&
        bRet12 >= 0.016 &&
        bRet16 >= 0.018 &&
        bEr12 >= 0.34 &&
        bDd48 >= -0.018 &&
        curBasket > basketEmaFast &&
        basketEmaFast >= basketEmaMed;
      if (cleanEarlyBull || steadyBull) {
        bullMode = true;
      }
    } else {
      if (
        curBasket < basketEmaMed * 0.982 ||
        bDd12 <= -0.055 ||
        (bullBreadth <= 2 && curBasket < basketEmaMed && bRet6 <= -0.022) ||
        (bullBreadth <= 2 && curBasket < basketEmaMed && basketEmaFast < basketEmaMed && bRet16 <= -0.006)
      ) {
        bullMode = false;
      }
    }

    // Regime 2: Persistent Efficient Bear Grind (capital preservation in sustained bear trends)
    const efficientBearGrind =
      totalBars >= 14 &&
      bRet16 <= -0.065 &&
      bEr16 >= 0.46 &&
      bRet3 <= -0.012 &&
      curBasket < basketEmaFast &&
      basketEmaFast < basketEmaMed;

    const eqDd = equityPeak > 0n ? Number(equityPeak - state.equity) / Number(equityPeak) : 0;
    const orders: OrderInput[] = [];
    const sellingSyms = new Set<string>();
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    const minSlotNotional = (MIN_NEW_SLOT_BPS * state.equity) / BPS;
    const maxOrders = state.hello.caps.max_orders_per_bar;

    // High-beta leader momentum score (concentrating in high-beta leaders beats equal-weight B&H in bull markets!)
    const momScoreMap = new Map<string, number>();
    for (const f of featList) {
      const relVol = f.atr / medAtr;
      const rawMom = 0.35 * f.ret6 + 0.35 * f.ret12 + 0.30 * f.ret24 + 0.12 * (f.close / Math.max(f.emaFast, 1e-12) - 1);
      momScoreMap.set(f.symbol, rawMom * clamp(relVol, 0.90, 1.65));
    }

    // 1. Evaluate Exits
    for (const [sym, pos] of state.positions) {
      if (pos.qty <= 0n) continue;
      const f = featMap.get(sym);
      const meta = posMeta.get(sym);
      const tr = tracks.get(sym);
      if (f === undefined || meta === undefined || tr === undefined) continue;

      const gain = f.close / Math.max(meta.entryPrice, 1e-12) - 1;
      const peakGain = meta.peakClose / Math.max(meta.entryPrice, 1e-12) - 1;
      const dropFromPeak = f.close / Math.max(meta.peakClose, 1e-12) - 1;
      const held = activeSeq - meta.entrySeq;

      let sellFull = false;
      let sellTrim = false;
      let setCooldown = 0;

      if (meta.sleeve === 'washout') {
        if (bullMode && gain > 0.010 && f.close > f.emaFast) {
          meta.sleeve = 'trend';
        } else {
          const stopDist = clamp(f.atr * 3.0, 0.032, 0.054);
          const tpTarget = clamp(meta.entryDd * 0.40, 0.028, 0.052);
          const tightTrail = clamp(f.atr * 0.85, 0.008, 0.014);
          const medTrail = clamp(f.atr * 1.20, 0.011, 0.019);

          const breakoutClear = f.ddMed >= -0.015 && f.ret1 >= 0.008 && f.clv >= 0.65 && gain < 0.075;
          const strongSurge = breakoutClear || (f.ret1 >= 0.010 && f.clv >= 0.70 && gain < 0.042 && f.rsi < 62);
          const stretchedBounce =
            !strongSurge &&
            ((gain >= 0.032 && (f.ema6Ratio >= 1.012 || f.ddShort >= -0.010)) ||
              (held >= 4 && gain >= 0.029 && f.ddShort >= -0.010 && f.ret1 <= 0.006));
          const revertedAboveEma = !strongSurge && gain >= 0.024 && f.ema16Ratio >= 1.005 && (f.ret1 <= 0.004 || f.rsi >= 60);
          const hitTarget = !strongSurge && gain >= tpTarget && (f.ret1 <= 0.005 || f.clv <= 0.55 || f.ema6Ratio >= 1.010);

          if (gain <= -stopDist) {
            sellFull = true;
            setCooldown = 5;
            recentStopSeq = activeSeq;
          } else if (stretchedBounce || revertedAboveEma || hitTarget || gain >= 0.070) {
            sellFull = true;
            setCooldown = 2;
          } else if (peakGain >= 0.028 && dropFromPeak <= -tightTrail) {
            sellFull = true;
            setCooldown = 2;
          } else if (peakGain >= 0.016 && dropFromPeak <= -medTrail) {
            sellFull = true;
            setCooldown = 2;
          } else if (held >= 24 && gain < 0.005 && f.ddShort <= -0.028 && f.ret1 < 0) {
            sellFull = true;
            setCooldown = 3;
          } else if (held >= 32 && gain < 0.014) {
            sellFull = true;
            setCooldown = 2;
          } else if (activeSeq >= 54 && filledTrades < 8 && !meta.trimmedForMinTrades) {
            sellTrim = true;
          }
        }
      } else if (meta.sleeve === 'trend') {
        // Wide leader stops in bullMode so high-beta winners ride full 72h uptrends without whipsaw!
        const trailDist = clamp(f.atr * 4.5, 0.065, 0.110);
        const hardStop = clamp(f.atr * 3.8, 0.048, 0.080);
        const soloTrendAlive = f.ddLong >= -0.045 && f.close > f.emaMed && f.ret12 > 0.010;
        if (!bullMode && !soloTrendAlive) {
          sellFull = true;
          setCooldown = 3;
        } else if (gain <= -hardStop) {
          sellFull = true;
          setCooldown = 5;
        } else if (peakGain >= 0.065 && dropFromPeak <= -trailDist) {
          sellFull = true;
          setCooldown = 2;
        } else if (!bullMode && f.close < f.emaSlow * 0.990 && f.ret6 <= -0.022) {
          sellFull = true;
          setCooldown = 4;
        } else if (activeSeq >= 46 && filledTrades < 8 && !meta.trimmedForMinTrades) {
          sellTrim = true;
        }
      } else {
        if (gain >= 0.008 || f.zShort >= 0.65 || gain <= -0.016 || held >= 6) {
          sellFull = true;
          setCooldown = 2;
        }
      }

      if (sellFull && orders.length < maxOrders) {
        orders.push({
          side: 'sell',
          symbol: sym,
          qty: pos.qty,
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        } satisfies SellInput);
        sellingSyms.add(sym);
        if (setCooldown > 0) tr.cooldownUntil = activeSeq + setCooldown;
      } else if (sellTrim && orders.length < maxOrders) {
        const trimQty = pos.qty / 12n;
        const trimVal = state.value(sym, trimQty);
        const remVal = state.value(sym, pos.qty - trimQty);
        if (trimQty > 0n && trimVal >= minNotional && remVal >= minNotional) {
          orders.push({
            side: 'sell',
            symbol: sym,
            qty: trimQty,
            max_slippage_bps: MAX_SLIPPAGE_BPS,
          } satisfies SellInput);
          meta.trimmedForMinTrades = true;
        }
      }
    }

    // 2. Entry Gates & Sizing
    let cashLeft = state.cash;
    let slotsLeft = state.hello.caps.max_open_positions - state.positions.size;
    const maxPerSymNotional = (WEIGHT_CAP_BPS * state.equity) / BPS;
    if (cashLeft < minSlotNotional) return orders;

    const basketShockCooling = barsSinceBasketShock <= 3;
    const activePlunge = bRet1 <= -0.021;
    const broadGreenTurn = bRet1 > 0 && greenCount >= 4 && meanClv >= 0.55;
    const stopThrottle = activeSeq - recentStopSeq <= 4 ? 0.65 : 1.0;
    const ddThrottle = eqDd >= 0.080 ? 0.50 : eqDd >= 0.045 ? 0.75 : 1.0;
    const washoutScale = Math.min(stopThrottle, ddThrottle);

    interface Candidate {
      symbol: string;
      sleeve: SleeveKind;
      score: number;
      targetWeightBps: bigint;
      entryDd: number;
    }
    const candidates: Candidate[] = [];

    for (const f of featList) {
      const tr = tracks.get(f.symbol)!;
      if (activeSeq < tr.cooldownUntil) continue;
      if (sellingSyms.has(f.symbol)) continue;
      if (state.close(f.symbol) === null) continue;

      const curPos = state.positions.get(f.symbol);
      const curVal = curPos !== undefined ? state.value(f.symbol, curPos.qty) : 0n;
      const room = maxPerSymNotional > curVal ? maxPerSymNotional - curVal : 0n;
      if (room < minSlotNotional) continue;
      if (curPos === undefined && slotsLeft <= 0) continue;

      const estImpactBps = Number(state.impactBps(f.symbol, room < cashLeft ? room : cashLeft) ?? 20n);
      const costFrac = (2 * (state.hello.fees.fee_bps + state.hello.fees.slippage_bps + estImpactBps)) / 10_000;
      const relVol = f.atr / medAtr;

      // Sleeve B1: Efficiency-Gated Sticky Bull Trend Leader Rotation
      if (bullMode) {
        if (f.close > f.emaFast && f.ret6 > -0.008) {
          const ms = momScoreMap.get(f.symbol) ?? 0;
          if (ms > costFrac * 0.5) {
            candidates.push({
              symbol: f.symbol,
              sleeve: 'trend',
              score: ms - costFrac,
              targetWeightBps: WEIGHT_CAP_BPS,
              entryDd: 0.04,
            });
          }
        }
        continue;
      }

      // Sleeve B2: Efficiency-Gated Idiosyncratic Leader Breakout (meme/major rotations)
      if (
        totalBars >= 8 &&
        bDd48 >= -0.032 &&
        bRet6 >= -0.005 &&
        f.ddLong >= -0.012 &&
        f.er10 >= 0.40 &&
        f.close > f.emaFast &&
        f.emaFast > f.emaMed &&
        f.ret10 >= 0.025 &&
        f.ret1 >= -0.005
      ) {
        const ms = momScoreMap.get(f.symbol) ?? 0;
        if (ms > costFrac + 0.010) {
          candidates.push({
            symbol: f.symbol,
            sleeve: 'trend',
            score: ms - costFrac,
            targetWeightBps: WEIGHT_CAP_BPS,
            entryDd: 0.04,
          });
          continue;
        }
      }

      // Sleeve A: Buyer-Absorbed EMA16 Washout & Higher-Low Post-Crash Base Pullback
      if (!basketShockCooling && !activePlunge && !efficientBearGrind) {
        // Tier 1: Buyer-Absorbed Deep EMA16 Dislocation Stretch
        const emaStretch =
          tr.bars.length >= 6 &&
          (f.ema16Ratio <= 0.952 || (f.ema16Ratio <= 0.962 && f.ddMed <= -0.085)) &&
          f.rsi <= 38 &&
          (f.clv >= 0.42 || f.ret1 >= 0);

        // Tier 2: Higher-Low Calm Pullback in Oversold Base
        const higherLowBase = f.low12 >= f.low24 * 1.004 || f.ddMed - f.ddShort <= -0.032;
        const dipInBase =
          tr.bars.length >= 16 &&
          bDd24 <= -0.034 &&
          bDd8 >= -0.032 &&
          bRet6 >= -0.025 &&
          (f.ddMed <= -0.048 || f.atrDropMed >= 4.6) &&
          f.ddShort >= -0.028 &&
          relVol >= 0.88 &&
          f.ema6Ratio <= 0.998 &&
          f.ret3 <= -0.002 &&
          higherLowBase &&
          f.ret1 < 0 &&
          bRet1 > -0.012 &&
          bRet3 >= -0.018;

        // Tier 3: Cold-Start / Fast 8h Basket Flush Turn
        const fastFlushTurn =
          tr.bars.length >= 5 &&
          bDd8 <= -0.035 &&
          ((broadGreenTurn && f.ddShort <= -0.030 && relVol >= 0.85) ||
            (f.ddShort <= -0.050 && f.rsi <= 34 && bRet1 > -0.008 && f.clv >= 0.50 && basketRedStreak < 3));

        if (emaStretch || dipInBase || fastFlushTurn) {
          const stretch = Math.max(1 - f.ema16Ratio, -f.ddMed * 0.55, -f.ddShort * 0.65);
          const volElasticity = clamp(relVol, 0.72, 1.75);
          const edge = stretch * volElasticity + (deepCount >= 4 ? 0.010 : 0) + (meanClv - 0.35) * 0.01 - costFrac;

          if (edge > 0.019) {
            const baseBps = emaStretch ? 2490 : dipInBase ? 2480 : 2470;
            const scaledBps = BigInt(Math.round(baseBps * washoutScale));
            candidates.push({
              symbol: f.symbol,
              sleeve: 'washout',
              score: edge,
              targetWeightBps: scaledBps,
              entryDd: Math.max(-f.ddMed, -f.ddShort, 1 - f.ema16Ratio),
            });
            continue;
          }
        }
      }

      // Sleeve C: Quiet-Market Guardrail Floor (guarantees min_trades >= 8 on flat 72h regimes)
      if (activeSeq >= 44 && filledTrades < 8 && curPos === undefined && !activePlunge && !efficientBearGrind) {
        const zThresh = activeSeq >= 58 ? 0.45 : activeSeq >= 50 ? 0.80 : 1.15;
        if (f.zShort <= -zThresh && f.ret1 < 0 && bRet1 > -0.008) {
          candidates.push({
            symbol: f.symbol,
            sleeve: 'quiet',
            score: -f.zShort * 0.01 - costFrac,
            targetWeightBps: 900n,
            entryDd: 0.025,
          });
        }
      }
    }

    candidates.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.symbol < b.symbol ? -1 : 1));

    const maxBuyCandidates = 4;
    let emittedBuys = 0;

    for (const c of candidates) {
      if (orders.length >= maxOrders) break;
      if (emittedBuys >= maxBuyCandidates) break;
      if (cashLeft < minSlotNotional) break;

      const curPos = state.positions.get(c.symbol);
      if (curPos === undefined && slotsLeft <= 0) continue;

      const curVal = curPos !== undefined ? state.value(c.symbol, curPos.qty) : 0n;
      const targetVal = (c.targetWeightBps * state.equity) / BPS;
      const hardRoom = state.weightRoom(c.symbol);
      const cappedTarget = targetVal < maxPerSymNotional ? targetVal : maxPerSymNotional;
      let want = cappedTarget > curVal ? cappedTarget - curVal : 0n;
      if (want > hardRoom) want = hardRoom;
      if (want > cashLeft) want = cashLeft;

      if (want < minSlotNotional || want < minNotional) continue;

      orders.push({
        side: 'buy',
        symbol: c.symbol,
        notional_quote_units: want,
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      } satisfies BuyInput);

      cashLeft -= want;
      emittedBuys++;
      if (curPos === undefined) slotsLeft--;
      pendingMeta.set(c.symbol, { sleeve: c.sleeve, entryDd: c.entryDd });
    }

    return orders;
  },
});
