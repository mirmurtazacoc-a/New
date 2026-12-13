/**
 * Workspace Tab Controller: Next Long & Next Short Ignition Session (TAG/USDT Breakout & Breakdown Hunter)
 */
(function () {
  function fmtUsdShort(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(0)}K`;
    return `$${Math.round(n)}`;
  }

  class MoversTabUI {
    constructor() {
      this.payload = null;
      this.filter = 'ALL';
      this.searchQuery = '';
      this.minVol = 0;
      this.showAllLongs = false;
      this.showAllShorts = false;
      this.onOpenSetup = null;
    }

    init({ onOpenSetup }) {
      this.onOpenSetup = onOpenSetup;

      document.querySelectorAll('#mov-tab-filter-bar .pf-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#mov-tab-filter-bar .pf-btn').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.mf || 'ALL';
          this.render();
        });
      });

      const searchEl = document.getElementById('mov-tab-search');
      searchEl?.addEventListener('input', () => {
        this.searchQuery = (searchEl.value || '').trim().toUpperCase();
        this.render();
      });

      const volSel = document.getElementById('mov-tab-minvol');
      volSel?.addEventListener('change', async () => {
        this.minVol = Number(volSel.value ?? 0);
        await this.fetchLatest();
      });

      const scanBtn = document.getElementById('btn-mov-rescan');
      scanBtn?.addEventListener('click', async () => {
        scanBtn.disabled = true;
        scanBtn.textContent = 'Scanning 522...';
        try {
          const res = await fetch(`/api/movers/scan?min_vol=${this.minVol}`, { method: 'POST' });
          const data = await res.json();
          this.update(data);
        } catch (err) {
          console.error('Manual movers scan failed:', err);
        } finally {
          scanBtn.disabled = false;
          scanBtn.textContent = '↻ Deep Scan';
        }
      });
    }

    async fetchLatest() {
      try {
        const res = await fetch(`/api/movers?min_vol=${this.minVol}`);
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Failed loading /api/movers:', err);
      }
    }

    update(data) {
      if (!data) return;
      this.payload = data;
      const sum = data.summary || {};

      const navCnt = document.getElementById('nav-mov-count');
      if (navCnt) navCnt.textContent = sum.total_movers ?? 0;

      const view = document.getElementById('tab-movers-view');
      if (view && view.classList.contains('hidden')) return;

      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      this._renderRecentAlerts(data.recent_ignitions || []);
      this.render();
    }

    _renderRecentAlerts(items) {
      const wrap = document.getElementById('mov-recent-pills');
      if (!wrap) return;
      if (!items.length) return;
      wrap.innerHTML = items
        .slice(0, 12)
        .map((it) => {
          const isL = it.direction === 'LONG';
          const mv = Number(it.move_since_alert_pct || 0);
          const tm = new Date(it.triggered_ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
          return `<button class="qw-pill mono" data-hist-sym="${it.symbol}" data-hist-side="${it.direction}" style="border-color:${isL ? 'rgba(14,203,129,0.5)' : 'rgba(246,70,93,0.5)'};white-space:nowrap" title="${it.reason}">
            <span class="${isL ? 'bull-txt' : 'bear-txt'}">${isL ? '🟢' : '🔴'} ${it.symbol.replace('USDT', '')}</span>
            <span class="muted">${tm}</span>
            <strong class="${mv >= 0 ? 'bull-txt' : 'bear-txt'}">${mv >= 0 ? '+' : ''}${mv.toFixed(2)}%</strong>
          </button>`;
        })
        .join('');
      wrap.querySelectorAll('[data-hist-sym]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const sym = btn.dataset.histSym;
          const row = (this.payload?.rows || []).find((x) => x.symbol === sym);
          if (row && this.onOpenSetup) {
            this.onOpenSetup({
              symbol: row.symbol,
              side: row.direction,
              tab_target: 'scalp',
              entry_price: row.entry_price,
              stop_loss: row.stop_loss,
              tp1: row.tp1,
              tp2: row.tp2,
            });
          } else if (window.PerpPulse) {
            window.PerpPulse.switchWorkspaceTab('scalp');
            window.PerpPulse.switchSymbol(sym);
          }
        });
      });
    }

    _matchesFilter(r) {
      if (this.searchQuery && !r.symbol.includes(this.searchQuery)) return false;
      if (this.minVol > 0 && Number(r.quote_volume_24h || 0) > 0 && Number(r.quote_volume_24h || 0) < this.minVol) return false;
      if (this.filter === 'PRE_PUMP') return Boolean(r.is_pre_pump);
      if (this.filter === 'IGNITING_NOW') return r.stage === 'IGNITING_NOW';
      if (this.filter === 'GETTING_READY') return r.stage === 'GETTING_READY';
      if (this.filter === 'GOING_LONG') return r.direction === 'LONG';
      if (this.filter === 'GOING_SHORT') return r.direction === 'SHORT';
      if (this.filter === 'MICRO_SAFE') return Number(r.min_notional || 5) <= 6;
      return true;
    }

    render() {
      if (!this.payload) return;
      const longBox = document.getElementById('mov-long-cards');
      const shortBox = document.getElementById('mov-short-cards');
      if (!longBox || !shortBox) return;

      const longs = (this.payload.going_long || []).filter((r) => this._matchesFilter(r));
      const shorts = (this.payload.going_short || []).filter((r) => this._matchesFilter(r));
      const combined = [...longs, ...shorts];

      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setTxt('mov-kpi-total', combined.length);
      setTxt('mov-kpi-long', longs.length);
      setTxt('mov-kpi-short', shorts.length);
      setTxt('mov-kpi-igniting', combined.filter((r) => r.stage === 'IGNITING_NOW').length);
      setTxt(
        'mov-kpi-coiling',
        `${combined.filter((r) => r.is_pre_pump).length} / ${combined.filter((r) => r.stage === 'GETTING_READY').length}`
      );
      const navCnt = document.getElementById('nav-mov-count');
      if (navCnt) navCnt.textContent = combined.length;

      const longWrap = document.getElementById('mov-col-long-wrap');
      const shortWrap = document.getElementById('mov-col-short-wrap');
      if (longWrap && shortWrap) {
        longWrap.classList.toggle('hidden', this.filter === 'GOING_SHORT');
        shortWrap.classList.toggle('hidden', this.filter === 'GOING_LONG');
      }

      const capDefault = !this.searchQuery && this.filter === 'ALL';
      const visLongs = capDefault && !this.showAllLongs ? longs.slice(0, 20) : longs;
      const visShorts = capDefault && !this.showAllShorts ? shorts.slice(0, 20) : shorts;
      const moreLongBtn =
        capDefault && longs.length > 20
          ? `<button type="button" class="mini-action-btn secondary" id="btn-mov-toggle-longs" style="width:100%;margin-top:6px;padding:7px">${
              this.showAllLongs ? '▴ Show Top 20 LONG Setups' : `▾ Show All ${longs.length} Going-LONG Setups (+${longs.length - 20} more)`
            }</button>`
          : '';
      const moreShortBtn =
        capDefault && shorts.length > 20
          ? `<button type="button" class="mini-action-btn secondary" id="btn-mov-toggle-shorts" style="width:100%;margin-top:6px;padding:7px">${
              this.showAllShorts ? '▴ Show Top 20 SHORT Setups' : `▾ Show All ${shorts.length} Going-SHORT Setups (+${shorts.length - 20} more)`
            }</button>`
          : '';

      longBox.innerHTML = visLongs.length
        ? visLongs.map((r) => this._renderCard(r, true)).join('') + moreLongBtn
        : `<div class="muted" style="padding:18px;text-align:center">Scanning all USDT Perps for Going-LONG breakouts &amp; pre-pump coils...</div>`;

      shortBox.innerHTML = visShorts.length
        ? visShorts.map((r) => this._renderCard(r, false)).join('') + moreShortBtn
        : `<div class="muted" style="padding:18px;text-align:center">Scanning all USDT Perps for Going-SHORT breakdowns &amp; distribution coils...</div>`;

      document.getElementById('btn-mov-toggle-longs')?.addEventListener('click', () => {
        this.showAllLongs = !this.showAllLongs;
        this.render();
      });
      document.getElementById('btn-mov-toggle-shorts')?.addEventListener('click', () => {
        this.showAllShorts = !this.showAllShorts;
        this.render();
      });

      document.querySelectorAll('#tab-movers-view [data-mov-open]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const sym = btn.dataset.movOpen;
          const mode = btn.dataset.movMode || 'scalp';
          const row = [...longs, ...shorts].find((x) => x.symbol === sym);
          if (row && this.onOpenSetup) {
            this.onOpenSetup({
              symbol: row.symbol,
              side: row.direction,
              tab_target: mode,
              entry_price: row.entry_price,
              stop_loss: row.stop_loss,
              tp1: row.tp1,
              tp2: row.tp2,
            });
          }
        });
      });
    }

    _renderCard(r, isLong) {
      const p = r.price_precision ?? 4;
      const stgClass = r.stage === 'IGNITING_NOW' ? 'firing' : r.stage === 'GETTING_READY' ? 'ready' : 'exhausted';
      const c1 = Number(r.change_1m_pct || 0);
      const c5 = Number(r.change_5m_pct || 0);
      const c15 = Number(r.change_15m_pct || 0);
      const tb = Math.max(5, Math.min(95, Number(r.taker_buy_pct || 50)));
      const oi1h = Number(r.oi_delta_1h_pct || r.oi_delta_15m_pct || 0);
      const oiDeltaTxt = Math.abs(oi1h) >= 0.1 ? ` (${oi1h >= 0 ? '+' : ''}${oi1h.toFixed(1)}% OI)` : '';
      const preTag = r.is_pre_pump ? '<span class="tf-badge" style="color:#00f5d4;border-color:rgba(0,245,212,0.5)">🐋 EARLY PRE-PUMP</span>' : '';
      const microTag = Number(r.min_notional || 5) <= 6 ? '<span class="tf-badge" style="color:#0ecb81">$10-SLOT OK</span>' : '';

      return `<article class="sqz-board-card ${isLong ? 'long-card' : 'short-card'} ${stgClass}">
        <div class="sqz-card-hdr">
          <div class="sqz-sym-row">
            <span class="sqz-score-badge ${isLong ? 'long' : 'short'}">${r.score}</span>
            <strong class="mono" style="font-size:13.5px">${r.symbol}</strong>
            <span class="side-tag ${isLong ? 'bull' : 'bear'}">${isLong ? '🟢 WILL GO LONG' : '🔴 WILL GO SHORT'}</span>
            ${preTag}
            ${microTag}
          </div>
          <span class="sqz-stage-tag ${stgClass}">${r.badge}</span>
        </div>

        <div class="pred-price-grid mono" style="margin-top:1px">
          <div class="pp-cell">
            <span class="k">Entry (Live ${Number(r.last_price).toFixed(p)})</span>
            <span class="v accent-txt">${Number(r.entry_price).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">Protected SL</span>
            <span class="v bear-txt">${Number(r.stop_loss).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">TP1 (50% + BE)</span>
            <span class="v bull-txt">${Number(r.tp1).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">TP2 (${Number(r.rr_ratio || 2.35).toFixed(2)}R)</span>
            <span class="v bull-txt">${Number(r.tp2).toFixed(p)}</span>
          </div>
        </div>

        <div class="sqz-metrics-grid mono">
          <div><span class="k">1m / 5m / 15m Velocity</span><strong class="v ${c5 >= 0 ? 'bull-txt' : 'bear-txt'}">${c1 >= 0 ? '+' : ''}${c1}% / ${c5 >= 0 ? '+' : ''}${c5}% / ${c15 >= 0 ? '+' : ''}${c15}%</strong></div>
          <div><span class="k">Vol Surge / 24h Vol / OI</span><strong class="v accent-txt">${Number(r.vol_surge_mult || 1).toFixed(1)}x • ${fmtUsdShort(r.quote_volume_24h)}${r.open_interest_usdt > 0 ? ' • OI ' + fmtUsdShort(r.open_interest_usdt) + oiDeltaTxt : oiDeltaTxt}</strong></div>
          <div><span class="k">Taker Tape Flow</span><strong class="v ${tb >= 52 ? 'bull-txt' : tb <= 48 ? 'bear-txt' : ''}">${tb.toFixed(0)}% Buy / ${(100 - tb).toFixed(0)}% Sell</strong></div>
          <div><span class="k">AI Win Prob • E[R]</span><strong class="v bull-txt">${r.win_prob_pct}% • ${r.expected_r >= 0 ? '+' : ''}${r.expected_r}R</strong></div>
        </div>

        <div class="sqz-reason-box">
          <div><strong>Why Moving:</strong> ${r.reason}</div>
          <div class="accent-txt" style="margin-top:2px"><strong>Action:</strong> ${r.playbook}</div>
        </div>

        <div class="sqz-card-actions">
          <button class="mini-action-btn" data-mov-open="${r.symbol}" data-mov-mode="scalp">Open 3m/5m Scalp &amp; Fill Sizer →</button>
          <button class="mini-action-btn secondary" data-mov-open="${r.symbol}" data-mov-mode="swing">Open 15m/1H Chart →</button>
        </div>
      </article>`;
    }
  }

  window.PerpPulseMoversTab = new MoversTabUI();
})();
