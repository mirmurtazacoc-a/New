/**
 * Tab Controller: Full-Screen Squeezes, Getting-Ready Coils & Exhausted Reversals Workspace Tab
 */
(function () {
  function fmtUsdShort(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(1).replace(/\.0$/, '')}K`;
    return `$${Math.round(n)}`;
  }

  class SqueezesTabUI {
    constructor() {
      this.payload = null;
      this.filter = 'ALL';
      this.searchQuery = '';
      this.minVol = 0;
      this.onOpenSymbol = null;
    }

    init({ onOpenSymbol }) {
      this.onOpenSymbol = onOpenSymbol;

      document.querySelectorAll('#sqz-tab-filter-bar .pf-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#sqz-tab-filter-bar .pf-btn').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.sqf || 'ALL';
          this.render();
        });
      });

      const searchEl = document.getElementById('sqz-tab-search');
      searchEl?.addEventListener('input', () => {
        this.searchQuery = (searchEl.value || '').trim().toUpperCase();
        this.render();
      });

      const volSel = document.getElementById('sqz-tab-minvol');
      volSel?.addEventListener('change', async () => {
        this.minVol = Number(volSel.value ?? 0);
        await this.fetchLatest();
      });
    }

    async fetchLatest() {
      try {
        const res = await fetch(`/api/squeezes?min_vol=${this.minVol}`);
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Failed loading /api/squeezes:', err);
      }
    }

    update(data) {
      if (!data) return;
      this.payload = data;
      const volRows = (data.rows || []).filter(
        (r) => !this.minVol || Number(r.quote_volume_24h || 0) >= this.minVol
      );
      const navCnt = document.getElementById('nav-sqz-count');
      if (navCnt) navCnt.textContent = volRows.length;

      const view = document.getElementById('tab-squeezes-view');
      if (view && view.classList.contains('hidden')) return;

      this.render();
    }

    _matchesFilter(r) {
      if (this.searchQuery && !r.symbol.includes(this.searchQuery)) return false;
      if (this.minVol > 0 && Number(r.quote_volume_24h || 0) > 0 && Number(r.quote_volume_24h || 0) < this.minVol) return false;
      const sq = r.squeeze_intel || {};
      if (this.filter === 'GOING_LONG') return sq.action_side === 'LONG';
      if (this.filter === 'GOING_SHORT') return sq.action_side === 'SHORT';
      if (this.filter === 'FIRING') return sq.stage === 'FIRING';
      if (this.filter === 'GETTING_READY') return sq.stage === 'GETTING_READY';
      if (this.filter === 'EXHAUSTED') return sq.stage === 'EXHAUSTED';
      return true;
    }

    render() {
      if (!this.payload) return;
      const longBox = document.getElementById('sqz-long-cards');
      const shortBox = document.getElementById('sqz-short-cards');
      if (!longBox || !shortBox) return;

      const rows = (this.payload.rows || []).filter((r) => this._matchesFilter(r));
      const longs = rows.filter((r) => r.squeeze_intel?.action_side === 'LONG');
      const shorts = rows.filter((r) => r.squeeze_intel?.action_side === 'SHORT');

      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setTxt('sqz-kpi-total', rows.length);
      setTxt('sqz-kpi-long', longs.length);
      setTxt('sqz-kpi-short', shorts.length);
      setTxt('sqz-kpi-firing', rows.filter((r) => r.squeeze_intel?.stage === 'FIRING').length);
      setTxt('sqz-kpi-ready', rows.filter((r) => r.squeeze_intel?.stage === 'GETTING_READY').length);
      setTxt('sqz-kpi-exhausted', rows.filter((r) => r.squeeze_intel?.stage === 'EXHAUSTED').length);

      const longColWrap = document.getElementById('sqz-col-long-wrap');
      const shortColWrap = document.getElementById('sqz-col-short-wrap');
      if (longColWrap && shortColWrap) {
        longColWrap.classList.toggle('hidden', this.filter === 'GOING_SHORT');
        shortColWrap.classList.toggle('hidden', this.filter === 'GOING_LONG');
      }

      longBox.innerHTML = longs.length
        ? longs.map((r) => this._renderCard(r, true)).join('')
        : `<div class="muted" style="padding:18px;text-align:center">No Going-LONG setups match the active filter right now.</div>`;

      shortBox.innerHTML = shorts.length
        ? shorts.map((r) => this._renderCard(r, false)).join('')
        : `<div class="muted" style="padding:18px;text-align:center">No Going-SHORT setups match the active filter right now.</div>`;

      document.querySelectorAll('#tab-squeezes-view [data-sqz-open]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const sym = btn.dataset.sqzOpen;
          const mode = btn.dataset.sqzMode || 'swing';
          if (sym && this.onOpenSymbol) this.onOpenSymbol(sym, mode);
        });
      });
    }

    _renderCard(r, isLong) {
      const sq = r.squeeze_intel || {};
      const prec = r.price_precision ?? 4;
      const px = Number(r.last_price || 0).toFixed(prec);
      const fund = Number(r.funding_rate_pct || 0);
      const c24 = Number(r.change_24h_pct || 0);
      const c15 = Number(r.change_15m_pct || 0);
      const pos = Math.max(3, Math.min(97, Number(r.pos_24h_pct || 50)));
      const stgClass = sq.stage === 'FIRING' ? 'firing' : sq.stage === 'GETTING_READY' ? 'ready' : 'exhausted';
      const stageTag =
        sq.stage === 'FIRING'
          ? '🚀 FIRING NOW'
          : sq.stage === 'GETTING_READY'
          ? '⏳ GETTING READY'
          : '🥀 EXHAUSTED REVERSAL';

      const liqTxt =
        r.short_liq_15m_usd > 0 || r.long_liq_15m_usd > 0
          ? `S-Liq ${fmtUsdShort(r.short_liq_15m_usd)} / L-Liq ${fmtUsdShort(r.long_liq_15m_usd)}`
          : 'Pre-Cascade (Coiling)';

      return `<article class="sqz-board-card ${isLong ? 'long-card' : 'short-card'} ${stgClass}">
        <div class="sqz-card-hdr">
          <div class="sqz-sym-row">
            <span class="sqz-score-badge ${isLong ? 'long' : 'short'}">${sq.score}</span>
            <strong class="mono" style="font-size:13.5px">${r.symbol}</strong>
            <span class="side-tag ${isLong ? 'bull' : 'bear'}">${isLong ? '🟢 GOING LONG' : '🔴 GOING SHORT'}</span>
          </div>
          <span class="sqz-stage-tag ${stgClass}">${stageTag}</span>
        </div>

        <div class="sqz-metrics-grid mono">
          <div><span class="k">Price</span><strong class="v">${px}</strong></div>
          <div><span class="k">24h / 15m</span><strong class="v ${c24 >= 0 ? 'bull-txt' : 'bear-txt'}">${c24 >= 0 ? '+' : ''}${c24.toFixed(1)}% / ${c15 >= 0 ? '+' : ''}${c15.toFixed(2)}%</strong></div>
          <div><span class="k">Funding (${r.funding_interval_hours}h)</span><strong class="v ${fund < -0.02 ? 'bull-txt' : fund > 0.02 ? 'bear-txt' : ''}">${fund >= 0 ? '+' : ''}${fund.toFixed(4)}%</strong></div>
          <div><span class="k">24h Vol / Basis</span><strong class="v">${fmtUsdShort(r.quote_volume_24h)} (${r.basis_pct >= 0 ? '+' : ''}${Number(r.basis_pct).toFixed(2)}%)</strong></div>
        </div>

        <div class="sqz-range-wrap mono">
          <div class="sqz-range-lbls">
            <span>24h Low (${r.off_low_24h_pct >= 0 ? '+' : ''}${r.off_low_24h_pct}%)</span>
            <span>Range Pos: ${Number(r.pos_24h_pct).toFixed(0)}%</span>
            <span>24h High (${r.off_high_24h_pct}%)</span>
          </div>
          <div class="sqz-range-track">
            <div class="sqz-range-dot ${isLong ? 'bull' : 'bear'}" style="left:${pos}%"></div>
          </div>
        </div>

        <div class="sqz-reason-box">
          <div><strong>Signal:</strong> ${sq.reason || ''} • <span class="mono muted">${liqTxt}</span></div>
          <div class="accent-txt" style="margin-top:2px"><strong>Playbook:</strong> ${r.playbook || ''}</div>
        </div>

        <div class="sqz-card-actions">
          <button class="mini-action-btn" data-sqz-open="${r.symbol}" data-sqz-mode="swing">Open 15m/1H Chart →</button>
          <button class="mini-action-btn secondary" data-sqz-open="${r.symbol}" data-sqz-mode="scalp">Open 3m/5m Scalp →</button>
        </div>
      </article>`;
    }
  }

  window.PerpPulseSqueezesTab = new SqueezesTabUI();
})();
