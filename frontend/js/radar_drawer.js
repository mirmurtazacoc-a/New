/**
 * Bottom Auto-Discovery Market Radar & Multi-Coin Scanner Drawer UI
 */
(function () {
  function fmtUsdCompact(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(1).replace(/\.0$/, '')}K`;
    return `$${Math.round(n)}`;
  }

  class RadarDrawerUI {
    constructor() {
      this.filter = 'ALL';
      this.radarData = null;
      this.activeSymbol = 'BTCUSDT';
      this.onSelectSymbol = null;
      this.onTogglePin = null;
      this.onChangeMinVol = null;
    }

    init({ onSelectSymbol, onTogglePin, onChangeMinVol }) {
      this.onSelectSymbol = onSelectSymbol;
      this.onTogglePin = onTogglePin;
      this.onChangeMinVol = onChangeMinVol;

      document.querySelectorAll('#radar-tabs .r-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#radar-tabs .r-tab').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.filter || 'ALL';
          this.render();
        });
      });

      document.querySelectorAll('.vol-filter-group .vf-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const vol = Number(btn.dataset.vol || 20000000);
          document.querySelectorAll('.vol-filter-group .vf-btn').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          if (this.onChangeMinVol) this.onChangeMinVol(vol);
        });
      });

      const collapseBtn = document.getElementById('btn-drawer-collapse');
      const drawer = document.getElementById('radar-drawer');
      if (collapseBtn && drawer) {
        collapseBtn.addEventListener('click', () => {
          drawer.classList.toggle('collapsed');
          const isCol = drawer.classList.contains('collapsed');
          collapseBtn.textContent = isCol ? '▴' : '▾';
          if (!isCol) this.render();
          setTimeout(() => {
            window.PerpPulseCharts?.onTabReveal();
            if (window.PerpPulseScalpTab?.isActive) window.PerpPulseScalpTab.onTabReveal();
          }, 200);
        });
      }

      const tbody = document.getElementById('radar-tbody');
      tbody?.addEventListener('click', (ev) => {
        const pinTarget = ev.target.closest('[data-pin]');
        if (pinTarget) {
          ev.stopPropagation();
          if (this.onTogglePin) this.onTogglePin(pinTarget.dataset.pin);
          return;
        }
        const tr = ev.target.closest('tr[data-sym]');
        if (tr && this.onSelectSymbol) this.onSelectSymbol(tr.dataset.sym);
      });
    }

    setActiveSymbol(sym) {
      this.activeSymbol = sym;
      this.render();
    }

    update(data) {
      this.radarData = data;
      // Sync min-vol button active state
      if (data?.min_volume_usdt) {
        document.querySelectorAll('.vol-filter-group .vf-btn').forEach((b) => {
          b.classList.toggle('active', Number(b.dataset.vol) === Number(data.min_volume_usdt));
        });
      }

      const tel = document.getElementById('radar-telemetry');
      if (tel && data) {
        const fc = data.frame_counts || {};
        tel.textContent = `USDT Perps: ${data.whitelisted_usdt_perps || 0} | Roster: ${data.active_roster_count || 0}/30 (15m Sub: ${data.subscribed_15m_count || 0}) | T:${fc.ticker || 0} M:${fc.markPrice || 0} L:${fc.forceOrder || 0}`;
      }
      const drawer = document.getElementById('radar-drawer');
      if (drawer && drawer.classList.contains('collapsed')) return;
      const now = performance.now();
      if (this._lastRenderMs && now - this._lastRenderMs < 3200) return;
      this._lastRenderMs = now;
      this.render();
    }

    render() {
      const tbody = document.getElementById('radar-tbody');
      if (!tbody || !this.radarData) return;
      const rows = this.radarData.rows || [];

      // Update Multi-Phase Squeeze & Direction badge counts
      const getSq = (r) => r.squeeze_intel || { phase: 'NEUTRAL', action_side: 'WAIT', stage: 'NONE', score: 0 };
      const glCount = rows.filter((r) => getSq(r).action_side === 'LONG').length;
      const gsCount = rows.filter((r) => getSq(r).action_side === 'SHORT').length;
      const firingCount = rows.filter(
        (r) => getSq(r).stage === 'FIRING' || (r.anomalies || []).includes('SHORT_SQUEEZE') || (r.anomalies || []).includes('LONG_SQUEEZE')
      ).length;
      const readyCount = rows.filter((r) => getSq(r).stage === 'GETTING_READY').length;
      const exhCount = rows.filter((r) => getSq(r).stage === 'EXHAUSTED').length;
      const mvCount = rows.filter(
        (r) => r.source_tag === 'AUTO-GAINER' || r.source_tag === 'AUTO-LOSER' || Math.abs(r.change_24h_pct) >= 6
      ).length;
      const pinCount = rows.filter((r) => r.pinned).length;
      const activeCount = rows.filter((r) => r.in_active_roster).length;

      const setCnt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setCnt('cnt-all', activeCount || rows.length);
      setCnt('cnt-gl', glCount);
      setCnt('cnt-gs', gsCount);
      setCnt('cnt-ss', firingCount);
      setCnt('cnt-rdy', readyCount);
      setCnt('cnt-ls', exhCount);
      setCnt('cnt-mv', mvCount);
      setCnt('cnt-pin', pinCount);

      const filtered = rows.filter((r) => {
        const sq = getSq(r);
        if (this.filter === 'ALL') return r.in_active_roster || r.pinned || sq.score >= 66;
        if (this.filter === 'GOING_LONG') return sq.action_side === 'LONG';
        if (this.filter === 'GOING_SHORT') return sq.action_side === 'SHORT';
        if (this.filter === 'FIRING' || this.filter === 'SHORT_SQUEEZE')
          return sq.stage === 'FIRING' || (r.anomalies || []).includes('SHORT_SQUEEZE') || (r.anomalies || []).includes('LONG_SQUEEZE');
        if (this.filter === 'GETTING_READY') return sq.stage === 'GETTING_READY';
        if (this.filter === 'EXHAUSTED' || this.filter === 'LONG_SQUEEZE') return sq.stage === 'EXHAUSTED';
        if (this.filter === 'MOVERS')
          return r.source_tag === 'AUTO-GAINER' || r.source_tag === 'AUTO-LOSER' || Math.abs(r.change_24h_pct) >= 6;
        if (this.filter === 'PINNED') return r.pinned;
        return true;
      });

      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="13" class="muted" style="text-align:center;padding:18px;">No symbols currently in "${this.filter}" phase — live Whole-Market Radar is continuously monitoring all 522 USDT perpetuals...</td></tr>`;
        return;
      }

      tbody.innerHTML = filtered
        .map((r) => {
          const prec = r.price_precision ?? 4;
          const px = r.last_price ? Number(r.last_price).toFixed(prec) : '—';
          const c24 = Number(r.change_24h_pct || 0);
          const c15 = Number(r.change_15m_pct || 0);
          const fund = Number(r.funding_rate_pct || 0);
          const basis = Number(r.basis_pct || 0);
          const sq = getSq(r);

          const sLiq = r.short_liq_15m_usd > 0
            ? `<span class="liq-badge short-liq">S-Liq ${fmtUsdCompact(r.short_liq_15m_usd)}</span>`
            : '';
          const lLiq = r.long_liq_15m_usd > 0
            ? `<span class="liq-badge long-liq">L-Liq ${fmtUsdCompact(r.long_liq_15m_usd)}</span>`
            : '';
          const liqHtml = sLiq || lLiq ? `${sLiq}${lLiq}` : '<span class="muted">$0</span>';

          let sqHtml = '<span class="muted">Balanced</span>';
          if (sq.phase && sq.phase !== 'NEUTRAL') {
            const sideCls = sq.action_side === 'LONG' ? 'go-long' : 'go-short';
            const stgCls = sq.stage === 'FIRING' ? 'firing' : sq.stage === 'GETTING_READY' ? 'ready' : 'exhausted';
            sqHtml = `<div class="sqz-cell" title="${sq.reason || ''}">
              <span class="sqz-pill ${sideCls} ${stgCls}">${sq.badge} (${sq.score})</span>
              <span class="sqz-why muted">${sq.reason || ''}</span>
            </div>`;
          }

          const ctxZone = r.in_macro_zone ? ' • <strong class="accent-txt">IN 4H/1D ZONE</strong>' : '';
          const ctxHtml = `<span class="muted">1D:</span> ${r.bias_1d} <span class="muted">4H:</span> ${r.trend_4h}${ctxZone}`;

          const anomHtml = (r.anomalies || []).length
            ? r.anomalies.map((a) => `<span class="anom-pill ${a}">${a.replace('_', ' ')}</span>`).join('')
            : '<span class="muted">—</span>';

          const selectedCls = r.symbol === this.activeSymbol ? 'selected-row' : '';
          const starCls = r.pinned ? 'pin-star pinned' : 'pin-star';

          return `<tr class="${selectedCls}" data-sym="${r.symbol}">
            <td><span class="${starCls}" data-pin="${r.symbol}" title="Pin / Unpin">★</span></td>
            <td class="mono"><strong>${r.symbol}</strong></td>
            <td><span class="src-badge ${r.source_tag}">${r.source_tag}</span></td>
            <td class="num">${px}</td>
            <td class="num ${c24 >= 0 ? 'bull-txt' : 'bear-txt'}">${c24 >= 0 ? '+' : ''}${c24.toFixed(2)}%</td>
            <td class="num ${c15 >= 0 ? 'bull-txt' : 'bear-txt'}">${c15 >= 0 ? '+' : ''}${c15.toFixed(2)}%</td>
            <td class="num">${fmtUsdCompact(r.quote_volume_24h)}</td>
            <td class="num ${fund < -0.02 ? 'bull-txt' : fund > 0.025 ? 'bear-txt' : ''}">${fund >= 0 ? '+' : ''}${fund.toFixed(4)}% <span class="muted">(${r.funding_interval_hours}h)</span></td>
            <td class="num ${Math.abs(basis) >= 1.0 ? 'accent-txt' : ''}">${basis >= 0 ? '+' : ''}${basis.toFixed(2)}%</td>
            <td>${liqHtml}</td>
            <td>${sqHtml}</td>
            <td>${ctxHtml}</td>
            <td>${anomHtml}</td>
          </tr>`;
        })
        .join('');
    }
  }

  window.PerpPulseRadarDrawer = new RadarDrawerUI();
})();
