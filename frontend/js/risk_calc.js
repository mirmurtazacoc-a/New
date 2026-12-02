/**
 * Deterministic Isolated Margin Position & Risk Calculator (Client-side instant math)
 */
(function () {
  class RiskCalculatorUI {
    constructor() {
      this.meta = { stepSize: 0.001, tickSize: 0.01, pricePrecision: 2, quantityPrecision: 3 };
      this.context = {
        atrPct: 1.0,
        fundingPct: 0.01,
        fundingIntervalHours: 8,
        trapCodes: [],
      };
    }

    init() {
      const ids = ['calc-equity', 'calc-risk-pct', 'calc-entry', 'calc-sl'];
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el) {
          el.addEventListener('input', () => this.recalculate());
        }
      }
    }

    updateSymbolContext(snapshot) {
      if (!snapshot) return;
      this.meta = snapshot.meta || this.meta;
      this.context = {
        atrPct: snapshot.tf_15m?.summary?.atr_pct ?? 1.0,
        fundingPct: snapshot.ticker?.funding_rate_pct ?? 0.01,
        fundingIntervalHours: snapshot.ticker?.funding_interval_hours ?? 8,
        trapCodes: snapshot.traps?.flag_codes ?? [],
      };
    }

    fillFromPlay(play) {
      if (!play) return;
      const entryEl = document.getElementById('calc-entry');
      const slEl = document.getElementById('calc-sl');
      if (entryEl) entryEl.value = play.entry_price;
      if (slEl) slEl.value = play.stop_loss;
      this.recalculate();
    }

    recommendLeverage() {
      const { atrPct, fundingPct, trapCodes } = this.context;
      if (atrPct > 3.0 || Math.abs(fundingPct) >= 0.10) return 2;
      if (
        trapCodes.includes('FUNDING_WHIPSAW') ||
        trapCodes.includes('SQUEEZE_ALERT') ||
        trapCodes.includes('BASIS_DIVERGENCE')
      ) {
        return 3;
      }
      if (atrPct > 1.8 || Math.abs(fundingPct) >= 0.05) return 3;
      if (atrPct > 1.1) return 4;
      return 5;
    }

    recalculate() {
      const equity = parseFloat(document.getElementById('calc-equity')?.value || '0');
      const riskPct = parseFloat(document.getElementById('calc-risk-pct')?.value || '1');
      const entry = parseFloat(document.getElementById('calc-entry')?.value || '0');
      const sl = parseFloat(document.getElementById('calc-sl')?.value || '0');

      const sideBadge = document.getElementById('calc-side-badge');
      const invalidInputs =
        !Number.isFinite(equity) ||
        !Number.isFinite(riskPct) ||
        !Number.isFinite(entry) ||
        !Number.isFinite(sl) ||
        equity <= 0 ||
        entry <= 0 ||
        sl <= 0 ||
        entry === sl;
      if (invalidInputs) {
        for (const id of ['res-risk-usd', 'res-qty', 'res-notional', 'res-leverage', 'res-margin', 'res-liq', 'res-funding-hr']) {
          const el = document.getElementById(id);
          if (el) el.textContent = '—';
        }
        return;
      }

      const side = entry > sl ? 'LONG' : 'SHORT';
      sideBadge.textContent = side;
      sideBadge.className = 'side-tag ' + (side === 'LONG' ? 'bull' : 'bear');

      const riskUsd = equity * (Math.max(riskPct, 0.05) / 100.0);
      const stopDist = Math.abs(entry - sl);
      const stopDistPct = (stopDist / entry) * 100.0;
      const lev = this.recommendLeverage();

      let rawQty = riskUsd / stopDist;
      const maxNotional = equity * 0.95 * lev;
      let capped = false;
      if (rawQty * entry > maxNotional) {
        rawQty = maxNotional / entry;
        capped = true;
      }

      const step = this.meta.stepSize || 0.001;
      const qtyPrec = this.meta.quantityPrecision ?? 3;
      const pricePrec = this.meta.pricePrecision ?? 4;
      const qty = step > 0 ? Math.floor((rawQty + 1e-12) / step) * step : rawQty;
      const notional = qty * entry;
      const marginReq = notional / lev;
      const actualRisk = qty * stopDist;

      // Match backend tiered MMR liquidation formula & safety buffer
      const mmrPct = lev <= 5 ? 0.60 : lev <= 10 ? 1.25 : 2.25;
      const estLiqDistPct = Math.max(0.2, (100.0 / lev - mmrPct) / (1.0 + mmrPct / 100.0));
      const estLiqPx =
        side === 'LONG' ? entry * (1 - estLiqDistPct / 100.0) : entry * (1 + estLiqDistPct / 100.0);
      const bufferPct = estLiqDistPct - stopDistPct;
      const liqSafe = bufferPct >= Math.max(stopDistPct * 0.35, 1.5);

      const signedFunding = side === 'LONG' ? this.context.fundingPct : -this.context.fundingPct;
      const intervalH = Math.max(1, this.context.fundingIntervalHours || 8);
      const hourlyFunding = (notional * (signedFunding / 100.0)) / intervalH;

      document.getElementById('res-risk-usd').textContent =
        `$${actualRisk.toFixed(2)}` + (capped ? ' (Margin Cap)' : '');
      document.getElementById('res-qty').textContent = `${qty.toFixed(qtyPrec)} coins`;
      document.getElementById('res-notional').textContent = `$${notional.toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}`;
      document.getElementById('res-leverage').textContent = `${lev}x Isolated`;
      document.getElementById('res-margin').textContent = `$${marginReq.toFixed(2)}`;

      const liqEl = document.getElementById('res-liq');
      liqEl.textContent = `${estLiqPx.toFixed(pricePrec)} (${bufferPct >= 0 ? '+' : ''}${bufferPct.toFixed(1)}% buf)`;
      liqEl.className = 'mono ' + (liqSafe ? 'bull-txt' : 'bear-txt');

      const fundEl = document.getElementById('res-funding-hr');
      const costLabel = hourlyFunding > 0 ? `-$${hourlyFunding.toFixed(3)}/h pay` : `+$${Math.abs(hourlyFunding).toFixed(3)}/h earn`;
      fundEl.textContent = costLabel;
      fundEl.className = 'mono ' + (hourlyFunding > equity * 0.0002 ? 'bear-txt' : 'bull-txt');
    }
  }

  window.PerpPulseRiskCalc = new RiskCalculatorUI();
})();
