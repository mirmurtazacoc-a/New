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
      this.minVol = 2000000;
      this.pureOnly = true;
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
      if (volSel) {
        this.minVol = Number(volSel.value ?? 2000000);
        this.pureOnly = this.minVol >= 2000000;
      }
      volSel?.addEventListener('change', async () => {
        this.minVol = Number(volSel.value ?? 2000000);
        this.pureOnly = this.minVol >= 2000000;
        await this.fetchLatest();
      });

      const scanBtn = document.getElementById('btn-mov-rescan');
      scanBtn?.addEventListener('click', async () => {
        scanBtn.disabled = true;
        scanBtn.textContent = 'Scanning Pure...';
        try {
          const pureFlag = this.pureOnly ? 1 : 0;
          const res = await fetch(`/api/movers/scan?min_vol=${this.minVol}&pure=${pureFlag}`, { method: 'POST' });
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
        const pureFlag = this.pureOnly ? 1 : 0;
        const res = await fetch(`/api/movers?min_vol=${this.minVol}&pure=${pureFlag}`);
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Failed loading /api/movers:', err);
      }
    }

    update(data) {
      if (!data) return;

      // v5.4/v5.7: Keep user's Pure Futures vs Raw Discovery & minVol mode synced cleanly against WS broadcasts
      const incomingPure = Boolean(data.pure_only);
      if (
        incomingPure !== this.pureOnly ||
        (this.minVol > 0 && Number(data.min_volume_usdt || 0) < this.minVol)
      ) {
        const now = Date.now();
        if (!this._lastRefetchMs || (now - this._lastRefetchMs) > 4000) {
          this._lastRefetchMs = now;
          this.fetchLatest();
        }
        return;
      }

      const sum = data.summary || {};
      const navCnt = document.getElementById('nav-mov-count');
      if (navCnt) navCnt.textContent = sum.total_movers ?? 0;

      this.payload = data;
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
              order_kind: row.order_kind || 'LIMIT',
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
      if (this.minVol > 0 && Number(r.quote_volume_24h || 0) < this.minVol) return false;
      if (this.filter === 'CONTINUOUS_TREND') return Boolean(r.is_continuous_trend) || r.stage === 'CONTINUOUS_TREND';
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

      // v4.8 Institutional Market Regime Banner & Live Persistent Mover Win-Rate Proof Strip
      let guardStrip = document.getElementById('mov-v48-guard-strip');
      if (!guardStrip && longBox.parentElement?.parentElement) {
        guardStrip = document.createElement('div');
        guardStrip.id = 'mov-v48-guard-strip';
        guardStrip.className = 'mono';
        guardStrip.style.cssText = 'display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin:0 0 8px 0;padding:6px 10px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);font-size:11.5px';
        longBox.parentElement.parentElement.insertBefore(guardStrip, longBox.parentElement.parentElement.firstChild);
      }
      const pureBannerTag = this.pureOnly
        ? ` • <span style="color:#0ecb81;font-weight:700">🎯 v6.3 PUMP &amp; CONTINUOUS-TREND UNLOCKED FUTURES ($2M+ • 4H Guarded • +0.20R Runner Lock)</span>`
        : ` • <span style="color:#f0b90b">⚠️ Raw Uncurated Discovery</span>`;
      if (guardStrip) {
        const mg = this.payload.market_guard || {};
        const mp = this.payload.mover_performance || {};
        const mex = this.payload.multi_exchange || {};
        const venuesTag = Number(mex.active_venues || 1) >= 2 ? ` • 🌐 ${mex.active_venues}-EX Global Feed (BIN+BYB+OKX+HL)` : '';
        const contCnt = combined.filter((r) => r.is_continuous_trend || r.stage === 'CONTINUOUS_TREND').length;
        const contPart = ` • <span style="color:#00f5d4">🌊 ${contCnt} Continuous Trends</span>`;
        const bannerHtml = mg.banner
          ? `<span style="color:#f0b90b;font-weight:700">${mg.banner}${venuesTag}${contPart}${pureBannerTag}</span>`
          : `<span class="muted">🟢 BTC 15m ${Number(mg.btc_change_15m_pct || 0) >= 0 ? '+' : ''}${Number(mg.btc_change_15m_pct || 0).toFixed(2)}%${venuesTag}${contPart}${pureBannerTag}</span>`;
        const perfHtml =
          Number(mp.resolved_trades || 0) > 0
            ? `<span>📊 Live Mover Proof: <strong class="${Number(mp.win_rate_pct || 0) >= 50 ? 'bull-txt' : 'bear-txt'}">${Number(mp.win_rate_pct || 0).toFixed(1)}% WR</strong> (${mp.wins}W/${mp.losses}L • <strong class="${Number(mp.net_r || 0) >= 0 ? 'bull-txt' : 'bear-txt'}">${Number(mp.net_r || 0) >= 0 ? '+' : ''}${Number(mp.net_r || 0).toFixed(2)}R</strong>) • ${mp.active_tracked || 0} Tracked</span>`
            : `<span class="muted">📊 Live Outcome Tracker: ${mp.active_tracked || 0} setups armed/in-trade</span>`;
        guardStrip.innerHTML = `${bannerHtml}${perfHtml}`;
      }

      const longWrap = document.getElementById('mov-col-long-wrap');
      const shortWrap = document.getElementById('mov-col-short-wrap');
      if (longWrap && shortWrap) {
        longWrap.classList.toggle('hidden', this.filter === 'GOING_SHORT');
        shortWrap.classList.toggle('hidden', this.filter === 'GOING_LONG');
      }

      // v5.6 Mobile Quick-Jump Bar (hidden on desktop via CSS; lets phone users jump between LONG & SHORT in 1 tap!)
      let jumpBar = document.getElementById('mov-mobile-jump-bar');
      if (!jumpBar && longWrap?.parentElement) {
        jumpBar = document.createElement('div');
        jumpBar.id = 'mov-mobile-jump-bar';
        jumpBar.className = 'mov-mobile-jump-bar';
        jumpBar.style.display = 'none';
        longWrap.parentElement.insertBefore(jumpBar, longWrap);
      }
      if (jumpBar) {
        jumpBar.innerHTML = `
          <button type="button" class="mov-mobile-jump-btn long mono" id="btn-mov-jump-long">🟢 LONGs (${longs.length}) ↓</button>
          <button type="button" class="mov-mobile-jump-btn short mono" id="btn-mov-jump-short">🔴 SHORTs (${shorts.length}) ↓</button>
        `;
        document.getElementById('btn-mov-jump-long')?.addEventListener('click', () => {
          document.getElementById('mov-col-long-wrap')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
        document.getElementById('btn-mov-jump-short')?.addEventListener('click', () => {
          document.getElementById('mov-col-short-wrap')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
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
        : `<div class="muted" style="padding:22px;text-align:center;line-height:1.5">🎯 <strong>No Pure Going-LONG Futures Trade Right Now</strong><br/><span style="font-size:11.5px">Sniper filter active ($2M+ Vol • 15m Trend Aligned • Whale/OI + Taker Flow Confirmed). Leaving out choppy &amp; low-quality coins until a high-probability LONG aligns.</span></div>`;

      shortBox.innerHTML = visShorts.length
        ? visShorts.map((r) => this._renderCard(r, false)).join('') + moreShortBtn
        : `<div class="muted" style="padding:22px;text-align:center;line-height:1.5">🎯 <strong>No Pure Going-SHORT Futures Trade Right Now</strong><br/><span style="font-size:11.5px">Sniper filter active ($2M+ Vol • 15m Trend Aligned • Whale/OI + Seller Flow Confirmed). Leaving out choppy &amp; low-quality coins until a high-probability SHORT aligns.</span></div>`;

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
              order_kind: row.order_kind || 'LIMIT',
              tab_target: mode,
              fromMover5m: mode === 'swing',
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
      const stgClass =
        r.stage === 'CONTINUOUS_TREND' || r.stage === 'IGNITING_NOW'
          ? 'firing'
          : r.stage === 'GETTING_READY'
          ? 'ready'
          : 'exhausted';
      const c1 = Number(r.change_1m_pct || 0);
      const c5 = Number(r.change_5m_pct || 0);
      const c15 = Number(r.change_15m_pct || 0);
      const tb = Math.max(5, Math.min(95, Number(r.taker_buy_pct || 50)));
      const oi1h = Number(r.oi_delta_1h_pct || r.oi_delta_15m_pct || 0);
      const oiDeltaTxt = Math.abs(oi1h) >= 0.1 ? ` (${oi1h >= 0 ? '+' : ''}${oi1h.toFixed(1)}% OI)` : '';
      const preTag = r.order_kind === 'STOP_TRIGGER'
        ? '<span class="tf-badge" style="color:#fbbf24;border-color:rgba(251,191,36,0.6);font-weight:700">⚡ BREAKOUT TRIGGER</span>'
        : r.is_pre_pump
        ? '<span class="tf-badge" style="color:#00f5d4;border-color:rgba(0,245,212,0.5)">🐋 EARLY PRE-PUMP</span>'
        : '';
      const pureTag = r.is_pure_tradeable
        ? `<span class="tf-badge" style="color:#0ecb81;border-color:rgba(14,203,129,0.6);font-weight:700">🎯 PURE ${r.pure_grade || 'A'}</span>`
        : '';
      const htf15Tag = r.htf_15m_badge
        ? `<span class="tf-badge" style="color:#a7f3d0;border-color:rgba(167,243,208,0.4)">${r.htf_15m_badge}</span>`
        : '';
      const contTag = r.continuity_badge
        ? `<span class="tf-badge" style="color:#2aff9e;border-color:rgba(42,255,158,0.45)">${r.continuity_badge}</span>`
        : '';
      const heldMin = Number(r.held_minutes || 0);
      const mvSpot = Number(r.move_since_spotted_pct || 0);
      const heldTag =
        heldMin >= 1.0
          ? `<span class="tf-badge" style="color:#93c5fd">⏱️ Held ${Math.round(heldMin)}m (${mvSpot >= 0 ? '+' : ''}${mvSpot.toFixed(2)}%)</span>`
          : '';
      const microTag = Number(r.min_notional || 5) <= 6 ? '<span class="tf-badge" style="color:#0ecb81">$10-SLOT OK</span>' : '';
      const rs15 = Number(r.rs_15m_vs_btc || 0);
      const rsTag =
        Math.abs(rs15) >= 0.4
          ? `<span class="tf-badge" style="color:${rs15 > 0 ? '#0ecb81' : '#f6465d'}">RS ${rs15 > 0 ? '+' : ''}${rs15.toFixed(1)}% vs BTC</span>`
          : '';
      const htfTag = r.htf_sky_badge
        ? `<span class="tf-badge" style="color:${r.htf_wall_blocked ? '#f0b90b' : '#0ecb81'}">${r.htf_sky_badge}</span>`
        : '';
      const basisTag = r.basis_badge ? `<span class="tf-badge">${r.basis_badge}</span>` : '';
      const blockTag = r.whale_block_badge
        ? `<span class="tf-badge" style="color:#00f5d4">${r.whale_block_badge}</span>`
        : '';
      const crossExTag = r.cross_ex_badge
        ? `<span class="tf-badge" style="color:#38bdf8;border-color:rgba(56,189,248,0.45)">${r.cross_ex_badge}</span>`
        : '';
      const sectorTag =
        r.sector && r.sector !== 'OTHER' && r.sector !== 'BTC_ETH'
          ? `<span class="tf-badge" style="color:#c4b5fd">${r.sector.replace('_', '/')}</span>`
          : '';
      const rotTag = r.alt_rotation_badge ? `<span class="tf-badge" style="color:#fbbf24">${r.alt_rotation_badge}</span>` : '';
      const dispOiVal = Number(r.global_oi_usdt || 0) > Number(r.open_interest_usdt || 0) && Number(r.venue_count || 1) >= 2
        ? `${r.venue_count}-EX OI ${fmtUsdShort(r.global_oi_usdt)}`
        : r.open_interest_usdt > 0
        ? `OI ${fmtUsdShort(r.open_interest_usdt)}`
        : '';

      return `<article class="sqz-board-card ${isLong ? 'long-card' : 'short-card'} ${stgClass}">
        <div class="sqz-card-hdr">
          <div class="sqz-sym-row" style="flex-wrap:wrap">
            <span class="sqz-score-badge ${isLong ? 'long' : 'short'}">${r.score}</span>
            <strong class="mono" style="font-size:13.5px">${r.symbol}</strong>
            <span class="side-tag ${isLong ? 'bull' : 'bear'}">${isLong ? '🟢 WILL GO LONG' : '🔴 WILL GO SHORT'}</span>
            ${pureTag}
            ${htf15Tag}
            ${preTag}
            ${contTag}
            ${heldTag}
            ${sectorTag}
            ${rotTag}
            ${crossExTag}
            ${rsTag}
            ${htfTag}
            ${basisTag}
            ${blockTag}
            ${microTag}
          </div>
          <span class="sqz-stage-tag ${stgClass}">${r.badge}</span>
        </div>

        <div class="pred-price-grid mono" style="margin-top:1px">
          <div class="pp-cell">
            <span class="k">${r.order_kind === 'STOP_TRIGGER' ? 'Trigger Entry' : 'Entry'} (Live ${Number(r.last_price).toFixed(p)})</span>
            <span class="v accent-txt">${Number(r.entry_price).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">Protected SL</span>
            <span class="v bear-txt">${Number(r.stop_loss).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">TP1 (1.35R • 50%+BE)</span>
            <span class="v bull-txt">${Number(r.tp1).toFixed(p)}</span>
          </div>
          <div class="pp-cell">
            <span class="k">TP2 (${Number(r.rr_ratio || 2.35).toFixed(2)}R)</span>
            <span class="v bull-txt">${Number(r.tp2).toFixed(p)}</span>
          </div>
        </div>

        <div class="sqz-metrics-grid mono">
          <div><span class="k">1m / 5m / 15m Velocity</span><strong class="v ${c5 >= 0 ? 'bull-txt' : 'bear-txt'}">${c1 >= 0 ? '+' : ''}${c1}% / ${c5 >= 0 ? '+' : ''}${c5}% / ${c15 >= 0 ? '+' : ''}${c15}%</strong></div>
          <div><span class="k">Vol Surge / 24h Vol / OI</span><strong class="v accent-txt">${Number(r.vol_surge_mult || 1).toFixed(1)}x • ${fmtUsdShort(r.quote_volume_24h)}${dispOiVal ? ' • ' + dispOiVal + oiDeltaTxt : oiDeltaTxt}</strong></div>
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
