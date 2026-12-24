/**
 * Workspace Tab Controller: Liquid Majors Institutional Flow (ENA, SOL, SUI, XRP, ETH, LINK, etc.)
 * Dedicated strictly to high-liquidity USDT Perpetuals (>= $30M 24h vol) with zero micro-cap noise.
 */
(function () {
  function fmtUsdShort(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(0)}K`;
    return `$${Math.round(n)}`;
  }

  class MajorsTabUI {
    constructor() {
      this.payload = null;
      this.filter = 'ALL';
      this.searchQuery = '';
      this.minVol = 30000000;
      this.onOpenSetup = null;
    }

    init({ onOpenSetup }) {
      this.onOpenSetup = onOpenSetup;

      document.querySelectorAll('#maj-tab-filter-bar .pf-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#maj-tab-filter-bar .pf-btn').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.mjf || 'ALL';
          this.render();
        });
      });

      const searchEl = document.getElementById('maj-tab-search');
      searchEl?.addEventListener('input', () => {
        this.searchQuery = (searchEl.value || '').trim().toUpperCase();
        this.render();
      });

      const volSel = document.getElementById('maj-tab-minvol');
      volSel?.addEventListener('change', async () => {
        this.minVol = Number(volSel.value ?? 30000000);
        await this.fetchLatest();
      });

      const scanBtn = document.getElementById('btn-maj-rescan');
      scanBtn?.addEventListener('click', async () => {
        scanBtn.disabled = true;
        scanBtn.textContent = 'Scanning...';
        try {
          const res = await fetch(`/api/majors/scan?min_vol=${this.minVol}`, { method: 'POST' });
          const data = await res.json();
          this.update(data);
        } catch (err) {
          console.error('Manual majors scan failed:', err);
        } finally {
          scanBtn.disabled = false;
          scanBtn.textContent = '↻ Deep Scan';
        }
      });
    }

    async fetchLatest() {
      try {
        const res = await fetch(`/api/majors?min_vol=${this.minVol}`);
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Failed loading /api/majors:', err);
      }
    }

    update(data) {
      if (!data) return;
      const incomingMinVol = Number(data.min_volume_usdt || 30000000);
      if (this.minVol > 0 && incomingMinVol > this.minVol) {
        const now = Date.now();
        if (!this._lastRefetchMs || (now - this._lastRefetchMs) > 4000) {
          this._lastRefetchMs = now;
          this.fetchLatest();
        }
        return;
      }
      this.payload = data;
      const allVolRows = (data.rows || []).filter(
        (r) => !this.minVol || Number(r.quote_volume_24h || 0) >= this.minVol
      );
      const navCnt = document.getElementById('nav-maj-count');
      if (navCnt) navCnt.textContent = allVolRows.length;

      const view = document.getElementById('tab-majors-view');
      if (view && view.classList.contains('hidden')) return;

      this.render();
    }

    _passesFilter(r) {
      if (this.searchQuery && !r.symbol.includes(this.searchQuery)) return false;
      if (this.minVol > 0 && Number(r.quote_volume_24h || 0) < this.minVol) return false;
      if (this.filter === 'PRE_PUMP') return Boolean(r.is_pre_pump);
      if (this.filter === 'IGNITING_NOW') return r.stage === 'IGNITING_NOW';
      if (this.filter === 'TREND_GRIND') return r.stage === 'TREND_GRIND';
      if (this.filter === 'REVERSAL_IGNITION') return r.stage === 'REVERSAL_IGNITION';
      if (this.filter === 'GETTING_READY') return r.stage === 'GETTING_READY';
      if (this.filter === 'GOING_LONG') return r.direction === 'LONG';
      if (this.filter === 'GOING_SHORT') return r.direction === 'SHORT';
      return true;
    }

    render() {
      const longEl = document.getElementById('maj-long-cards');
      const shortEl = document.getElementById('maj-short-cards');
      if (!longEl || !shortEl || !this.payload) return;

      const longs = (this.payload.going_long || []).filter((r) => this._passesFilter(r));
      const shorts = (this.payload.going_short || []).filter((r) => this._passesFilter(r));
      const combined = [...longs, ...shorts];

      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setTxt('maj-kpi-total', combined.length);
      setTxt('maj-kpi-long', longs.length);
      setTxt('maj-kpi-short', shorts.length);
      setTxt('maj-kpi-grind', combined.filter((r) => r.stage === 'TREND_GRIND').length);
      setTxt('maj-kpi-rev', combined.filter((r) => r.stage === 'REVERSAL_IGNITION' || r.is_pre_pump).length);

      const longWrap = document.getElementById('maj-col-long-wrap');
      const shortWrap = document.getElementById('maj-col-short-wrap');
      if (longWrap && shortWrap) {
        longWrap.classList.toggle('hidden', this.filter === 'GOING_SHORT');
        shortWrap.classList.toggle('hidden', this.filter === 'GOING_LONG');
      }

      let jumpBar = document.getElementById('maj-mobile-jump-bar');
      if (!jumpBar && longWrap?.parentElement) {
        jumpBar = document.createElement('div');
        jumpBar.id = 'maj-mobile-jump-bar';
        jumpBar.className = 'mov-mobile-jump-bar';
        jumpBar.style.display = 'none';
        longWrap.parentElement.insertBefore(jumpBar, longWrap);
      }
      if (jumpBar) {
        jumpBar.innerHTML = `
          <button type="button" class="mov-mobile-jump-btn long mono" id="btn-maj-jump-long">🟢 LONG Majors (${longs.length}) ↓</button>
          <button type="button" class="mov-mobile-jump-btn short mono" id="btn-maj-jump-short">🔴 SHORT Majors (${shorts.length}) ↓</button>
        `;
        document.getElementById('btn-maj-jump-long')?.addEventListener('click', () => {
          document.getElementById('maj-col-long-wrap')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
        document.getElementById('btn-maj-jump-short')?.addEventListener('click', () => {
          document.getElementById('maj-col-short-wrap')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
      }

      longEl.innerHTML = longs.length
        ? longs.map((r) => this._cardHtml(r)).join('')
        : `<div class="sidebar-card" style="text-align:center;padding:22px"><div class="muted mono">No Liquid Majors matching LONG filter right now.</div></div>`;
      shortEl.innerHTML = shorts.length
        ? shorts.map((r) => this._cardHtml(r)).join('')
        : `<div class="sidebar-card" style="text-align:center;padding:22px"><div class="muted mono">No Liquid Majors matching SHORT filter right now.</div></div>`;

      const bindOpen = (container, list) => {
        container.querySelectorAll('[data-maj-open]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const sym = btn.dataset.majOpen;
            const target = btn.dataset.majTab || 'main';
            const row = list.find((x) => x.symbol === sym);
            if (row && this.onOpenSetup) {
              this.onOpenSetup({
                symbol: row.symbol,
                side: row.direction,
                tab_target: target,
                fromMover5m: target !== 'scalp',
                timeframe: target === 'scalp' ? '5m' : '15m',
                entry_price: row.entry_price,
                stop_loss: row.stop_loss,
                tp1: row.tp1,
                tp2: row.tp2,
              });
            }
          });
        });
      };
      bindOpen(longEl, longs);
      bindOpen(shortEl, shorts);
    }

    _cardHtml(r) {
      const isLong = r.direction === 'LONG';
      const p = r.price_precision ?? 4;
      const fmtP = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(p) : '—');
      const c5 = Number(r.change_5m_pct || 0);
      const c15 = Number(r.change_15m_pct || 0);
      const c24 = Number(r.change_24h_pct || 0);
      const tb = Number(r.taker_buy_pct || 50);
      const f = Number(r.funding_rate_pct || 0);
      const pos = Math.max(0, Math.min(100, Number(r.pos_24h_pct || 50)));

      const oi1h = Number(r.oi_delta_1h_pct || r.oi_delta_15m_pct || 0);
      const oiTag = Math.abs(oi1h) >= 0.1 ? ` • OI ${oi1h >= 0 ? '+' : ''}${oi1h.toFixed(1)}%` : '';
      const prePill = r.is_pre_pump ? '<span class="tf-badge" style="color:#00f5d4;border-color:rgba(0,245,212,0.5)">🐋 PRE-PUMP</span>' : '';
      const rs15 = Number(r.rs_15m_vs_btc || 0);
      const rsPill =
        Math.abs(rs15) >= 0.35
          ? `<span class="tf-badge" style="color:${rs15 > 0 ? '#0ecb81' : '#f6465d'}">RS ${rs15 > 0 ? '+' : ''}${rs15.toFixed(1)}% vs BTC</span>`
          : '';
      const htfPill = r.htf_sky_badge
        ? `<span class="tf-badge" style="color:${r.htf_wall_blocked ? '#f0b90b' : '#0ecb81'}">${r.htf_sky_badge}</span>`
        : '';
      const basisPill = r.basis_badge ? `<span class="tf-badge">${r.basis_badge}</span>` : '';
      const blockPill = r.whale_block_badge
        ? `<span class="tf-badge" style="color:#00f5d4">${r.whale_block_badge}</span>`
        : '';
      const crossExPill = r.cross_ex_badge
        ? `<span class="tf-badge" style="color:#38bdf8;border-color:rgba(56,189,248,0.45)">${r.cross_ex_badge}</span>`
        : '';
      const sectorPill =
        r.sector && r.sector !== 'OTHER' && r.sector !== 'BTC_ETH'
          ? `<span class="tf-badge" style="color:#c4b5fd">${r.sector.replace('_', '/')}</span>`
          : '';
      const rotPill = r.alt_rotation_badge ? `<span class="tf-badge" style="color:#fbbf24">${r.alt_rotation_badge}</span>` : '';
      const gOiTxt =
        Number(r.global_oi_usdt || 0) > 0 && Number(r.venue_count || 1) >= 2
          ? ` • ${r.venue_count}-EX OI ${fmtUsdShort(r.global_oi_usdt)}`
          : '';

      return `<article class="sqz-board-card ${isLong ? 'long-card' : 'short-card'}">
        <div class="sqz-card-hdr">
          <div class="sqz-sym-row" style="flex-wrap:wrap">
            <strong class="mono" style="font-size:13.5px">${r.symbol}</strong>
            <span class="sqz-pill ${isLong ? 'go-long' : 'go-short'}">${r.badge}</span>
            ${prePill}
            ${sectorPill}
            ${rotPill}
            ${crossExPill}
            ${rsPill}
            ${htfPill}
            ${basisPill}
            ${blockPill}
          </div>
          <span class="sqz-score-badge accent-txt" style="font-weight:700">${r.score}/100</span>
        </div>

        <div class="sqz-metrics-grid mono">
          <div class="sqz-m-cell"><span class="k">Price</span><span class="v">${fmtP(r.last_price)}</span></div>
          <div class="sqz-m-cell"><span class="k">5m / 15m</span><span class="v ${c15 >= 0 ? 'bull-txt' : 'bear-txt'}">${c5 >= 0 ? '+' : ''}${c5.toFixed(2)}% / ${c15 >= 0 ? '+' : ''}${c15.toFixed(2)}%</span></div>
          <div class="sqz-m-cell"><span class="k">24h / Vol / OI</span><span class="v ${c24 >= 0 ? 'bull-txt' : 'bear-txt'}">${c24 >= 0 ? '+' : ''}${c24.toFixed(1)}% • ${fmtUsdShort(r.quote_volume_24h)}${gOiTxt}${oiTag}</span></div>
          <div class="sqz-m-cell"><span class="k">Buy% / Fund</span><span class="v">${tb.toFixed(0)}% • <span class="${f < 0 ? 'bull-txt' : f > 0.02 ? 'bear-txt' : ''}">${f >= 0 ? '+' : ''}${f.toFixed(3)}%</span></span></div>
        </div>

        <div class="sqz-range-wrap">
          <div class="sqz-range-lbls mono"><span>24h Low</span><span>Pos ${pos.toFixed(0)}% • ${Number(r.vol_surge_mult || 1).toFixed(1)}x Vol</span><span>24h High</span></div>
          <div class="sqz-range-track"><div class="sqz-range-dot ${isLong ? 'bull' : 'bear'}" style="left:${pos}%"></div></div>
        </div>

        <div class="sqz-reason-box mono">
          <div>${r.reason}</div>
          <div class="muted" style="margin-top:3px">Entry ${fmtP(r.entry_price)} • SL ${fmtP(r.stop_loss)} • TP1 ${fmtP(r.tp1)} • TP2 ${fmtP(r.tp2)}</div>
        </div>

        <div class="sqz-card-actions">
          <button class="mini-action-btn" data-maj-open="${r.symbol}" data-maj-tab="main">15m / 1H Chart →</button>
          <button class="mini-action-btn secondary" data-maj-open="${r.symbol}" data-maj-tab="scalp">3m / 5m Scalp →</button>
        </div>
      </article>`;
    }
  }

  window.PerpPulseMajorsTab = new MajorsTabUI();
})();
