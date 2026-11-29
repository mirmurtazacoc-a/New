/**
 * PerpPulse 15M/1H Execution Cockpit — Main State Controller, WebSocket Client & Audio/Desktop Alerts
 */
(function () {
  function fmtUsd(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(0)}K`;
    return `$${n.toFixed(0)}`;
  }

  function formatCountdown(nextMs) {
    if (!nextMs) return '—';
    const diff = Math.max(0, nextMs - Date.now());
    const totalSec = Math.floor(diff / 1000);
    const h = String(Math.floor(totalSec / 3600)).padStart(2, '0');
    const m = String(Math.floor((totalSec % 3600) / 60)).padStart(2, '0');
    const s = String(totalSec % 60).padStart(2, '0');
    return `${h}:${m}:${s}`;
  }

  class PerpPulseApp {
    constructor() {
      this.activeSymbol = 'BTCUSDT';
      this.activeTab = 'tf15m'; // 'tf1h' | 'tf15m' | 'tf5m' | 'tf3m' | 'predictions' | 'movers' | 'squeezes' | 'autobot'
      this.selectedPlay = 'A';
      this.snapshot = null;
      this.allSymbols = [];
      this.pinnedSymbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BIGTIMEUSDT'];
      this.ws = null;
      this.audioEnabled = true;
      this.notifEnabled = false;
      this.audioCtx = null;
      this._cooldowns = new Map();
    }

    _backendTabFor(tab) {
      if (tab === 'tf3m' || tab === 'tf5m' || tab === 'scalp') return 'scalp';
      if (tab === 'tf15m' || tab === 'tf1h' || tab === 'swing') return 'swing';
      return tab;
    }

    _isScalpActive() {
      return this._backendTabFor(this.activeTab) === 'scalp';
    }

    async boot() {
      window.PerpPulseCharts.init();
      window.PerpPulseRiskCalc.init();
      window.PerpPulseRadarDrawer.init({
        onSelectSymbol: (sym) => this.switchSymbol(sym),
        onTogglePin: (sym) => this.togglePin(sym),
        onChangeMinVol: (vol) => this.updateMinVolume(vol),
      });
      window.PerpPulsePredictionsTab.init({
        onOpenSetup: (sig) => this.openPredictedSetup(sig),
      });
      window.PerpPulseMoversTab.init({
        onOpenSetup: (sig) => this.openPredictedSetup(sig),
      });
      window.PerpPulseSqueezesTab.init({
        onOpenSymbol: async (sym, mode) => {
          await this.switchWorkspaceTab(mode === 'scalp' ? 'tf5m' : 'tf15m');
          await this.switchSymbol(sym);
        },
      });
      window.PerpPulseAutoBotTab.init({
        onNotify: (msg) => this._showToast(msg),
      });

      this._bindUIControls();
      this._startCountdownTicker();

      const params = new URLSearchParams(window.location.search);
      const isDemo = params.get('demo') === '1';
      if (isDemo) {
        await new Promise((resolve) => {
          const s = document.createElement('script');
          s.src = '/js/demo_showcase.js?v=' + Date.now();
          s.onload = resolve;
          s.onerror = resolve;
          document.head.appendChild(s);
        });
        if (window.PerpPulseBuildDemoSnapshot) {
          const demoSnap = window.PerpPulseBuildDemoSnapshot();
          document.getElementById('radar-drawer')?.classList.add('collapsed');
          this._applySnapshot(demoSnap, true);
          window.PerpPulseCharts.setTimeframeMode('15m', false);
          if (window.PerpPulseAttachDemoCurrentPriceTag) {
            window.PerpPulseAttachDemoCurrentPriceTag();
          }
          setTimeout(() => {
            for (const p of Object.values(window.PerpPulseCharts.panels)) {
              p.chart.timeScale().fitContent();
            }
            window.PerpPulseCharts.onTabReveal();
          }, 150);
          return;
        }
      }

      const urlSym = (params.get('symbol') || '').trim().toUpperCase();
      const urlTab = (params.get('tab') || '').trim().toLowerCase();

      await this._loadSymbolsList();
      await this.switchSymbol(urlSym || 'BTCUSDT');
      if (urlTab) {
        await this.switchWorkspaceTab(urlTab);
      } else {
        window.PerpPulseCharts.setTimeframeMode('15m', false);
      }
      this._loadInitialPredictions();
      window.PerpPulseMoversTab.fetchLatest();
      window.PerpPulseSqueezesTab.fetchLatest();
      this._loadInitialAutoBot();
      this._connectWebSocket();
    }

    _bindUIControls() {
      // Main Workspace Navigation Tabs (Separate 1H, 15m, 5m, 3m Chart Tabs + Scanner Tabs)
      document.getElementById('nav-tab-1h')?.addEventListener('click', () => this.switchWorkspaceTab('tf1h'));
      document.getElementById('nav-tab-15m')?.addEventListener('click', () => this.switchWorkspaceTab('tf15m'));
      document.getElementById('nav-tab-5m')?.addEventListener('click', () => this.switchWorkspaceTab('tf5m'));
      document.getElementById('nav-tab-3m')?.addEventListener('click', () => this.switchWorkspaceTab('tf3m'));
      document.getElementById('nav-tab-predictions')?.addEventListener('click', () => this.switchWorkspaceTab('predictions'));
      document.getElementById('nav-tab-movers')?.addEventListener('click', () => this.switchWorkspaceTab('movers'));
      document.getElementById('nav-tab-squeezes')?.addEventListener('click', () => this.switchWorkspaceTab('squeezes'));
      document.getElementById('nav-tab-autobot')?.addEventListener('click', () => this.switchWorkspaceTab('autobot'));

      document.getElementById('tog-swing-split')?.addEventListener('change', (e) => {
        window.PerpPulseCharts.setTimeframeMode(null, e.target.checked);
      });
      document.getElementById('btn-max-chart-swing')?.addEventListener('click', () => {
        const drawer = document.getElementById('radar-drawer');
        if (drawer) {
          drawer.classList.toggle('collapsed');
          const btn = document.getElementById('btn-drawer-collapse');
          if (btn) btn.textContent = drawer.classList.contains('collapsed') ? '▴' : '▾';
          setTimeout(() => window.PerpPulseCharts.onTabReveal(), 200);
        }
      });

      // Overlay checkboxes
      const map = {
        'tog-vp': 'vp',
        'tog-ob': 'ob',
        'tog-liq': 'liq',
        'tog-zones': 'zones',
        'tog-mas': 'mas',
        'tog-smc': 'smc',
        'tog-fvg': 'fvg',
        'tog-plays': 'plays',
      };
      for (const [id, key] of Object.entries(map)) {
        const el = document.getElementById(id);
        if (el) {
          el.addEventListener('change', () => window.PerpPulseCharts.setToggle(key, el.checked));
        }
      }

      // Play A / Play B tabs
      document.getElementById('tab-play-a')?.addEventListener('click', () => this.selectPlay('A', true));
      document.getElementById('tab-play-b')?.addEventListener('click', () => this.selectPlay('B', true));
      document.getElementById('btn-apply-play')?.addEventListener('click', () => this.selectPlay(this.selectedPlay, true));

      // Active pin button
      document.getElementById('active-pin-btn')?.addEventListener('click', () => this.togglePin(this.activeSymbol));

      // Symbol search input + autocomplete
      const input = document.getElementById('symbol-search-input');
      const dropdown = document.getElementById('symbol-dropdown');
      if (input && dropdown) {
        input.addEventListener('focus', () => {
          input.select();
          this._renderDropdown(input.value);
        });
        input.addEventListener('input', () => this._renderDropdown(input.value));
        input.addEventListener('keydown', (e) => {
          if (e.key === 'Enter') {
            let q = input.value.trim().toUpperCase();
            if (q && !q.endsWith('USDT')) q += 'USDT';
            dropdown.classList.add('hidden');
            this.switchSymbol(q);
          } else if (e.key === 'Escape') {
            dropdown.classList.add('hidden');
          }
        });
        document.addEventListener('click', (e) => {
          if (!e.target.closest('.symbol-search-box')) dropdown.classList.add('hidden');
        });
      }

      // Audio & Desktop Notifications toggles
      const audioBtn = document.getElementById('btn-audio-toggle');
      audioBtn?.addEventListener('click', () => {
        this.audioEnabled = !this.audioEnabled;
        audioBtn.classList.toggle('active', this.audioEnabled);
        if (this.audioEnabled) this._playTone('SWEEP_CONFIRMED');
      });

      const notifBtn = document.getElementById('btn-notif-toggle');
      notifBtn?.addEventListener('click', async () => {
        if ('Notification' in window) {
          const perm = await Notification.requestPermission();
          this.notifEnabled = perm === 'granted';
          notifBtn.classList.toggle('active', this.notifEnabled);
        }
      });

      // Deep AI Synthesis button
      const aiBtn = document.getElementById('btn-ai-synthesis');
      aiBtn?.addEventListener('click', () => this.runAISynthesis());
    }

    async _loadSymbolsList() {
      try {
        const res = await fetch('/api/symbols');
        const data = await res.json();
        this.allSymbols = data.symbols || [];
        if (data.pinned) this.pinnedSymbols = data.pinned;
        this._renderQuickWatchlist();
      } catch (err) {
        console.error('Failed loading symbols list:', err);
      }
    }

    _renderDropdown(query) {
      const dropdown = document.getElementById('symbol-dropdown');
      if (!dropdown) return;
      const q = (query || '').trim().toUpperCase();
      const matches = this.allSymbols
        .filter((s) => !q || s.symbol.includes(q))
        .slice(0, 25);

      if (!matches.length) {
        dropdown.classList.add('hidden');
        return;
      }
      dropdown.innerHTML = matches
        .map(
          (s) =>
            `<div class="sym-opt" data-sym="${s.symbol}"><span>${s.symbol}</span><span class="muted">PERP</span></div>`
        )
        .join('');
      dropdown.classList.remove('hidden');

      dropdown.querySelectorAll('.sym-opt').forEach((el) => {
        el.addEventListener('click', () => {
          dropdown.classList.add('hidden');
          this.switchSymbol(el.dataset.sym);
        });
      });
    }

    _renderQuickWatchlist() {
      const wrap = document.getElementById('quick-watchlist');
      if (!wrap) return;
      wrap.innerHTML = this.pinnedSymbols
        .map((sym) => {
          const shortLbl = sym.replace(/USDT$/, '');
          const cls = sym === this.activeSymbol ? 'qw-pill active' : 'qw-pill';
          return `<button class="${cls}" data-sym="${sym}">${shortLbl}</button>`;
        })
        .join('');
      wrap.querySelectorAll('.qw-pill').forEach((btn) => {
        btn.addEventListener('click', () => this.switchSymbol(btn.dataset.sym));
      });
    }

    async _loadInitialAutoBot() {
      try {
        const res = await fetch('/api/autobot');
        const data = await res.json();
        window.PerpPulseAutoBotTab.update(data);
      } catch (_) {}
    }

    async _loadInitialPredictions() {
      try {
        const res = await fetch('/api/predictions');
        const data = await res.json();
        window.PerpPulsePredictionsTab.update(data);
      } catch (_) {}
    }

    async openPredictedSetup(sig) {
      const tfRaw = String(sig.timeframe || '').toLowerCase();
      let targetTab = 'tf15m';
      if (tfRaw === '3m') targetTab = 'tf3m';
      else if (tfRaw === '5m' || sig.tab_target === 'scalp') targetTab = 'tf5m';
      else if (tfRaw === '1h') targetTab = 'tf1h';

      const playKey = sig.side === 'SHORT' ? 'B' : 'A';
      this.activeSymbol = sig.symbol.toUpperCase();
      await this.switchWorkspaceTab(targetTab);
      await this.switchSymbol(sig.symbol);
      if (this._isScalpActive()) {
        window.PerpPulseScalpTab.selectPlay(playKey, false);
        document.getElementById('sc-entry').value = sig.entry_price;
        document.getElementById('sc-sl').value = sig.active_stop_loss || sig.stop_loss;
        document.getElementById('sc-tp').value = sig.tp2;
        window.PerpPulseScalpTab.recalculateSizer();
      } else {
        this.selectPlay(playKey, false);
        document.getElementById('calc-entry').value = sig.entry_price;
        document.getElementById('calc-sl').value = sig.active_stop_loss || sig.stop_loss;
        window.PerpPulseRiskCalc.recalculate();
      }
    }

    async switchWorkspaceTab(tab) {
      const aliasMap = {
        swing: 'tf15m',
        '15m': 'tf15m',
        '1h': 'tf1h',
        scalp: 'tf5m',
        '5m': 'tf5m',
        '3m': 'tf3m',
      };
      const normalized = aliasMap[tab] || tab;
      const validTabs = ['tf1h', 'tf15m', 'tf5m', 'tf3m', 'predictions', 'movers', 'squeezes', 'autobot'];
      const target = validTabs.includes(normalized) ? normalized : 'tf15m';
      const prevBackendTab = this._backendTabFor(this.activeTab);
      this.activeTab = target;
      const backendTab = this._backendTabFor(target);

      document.getElementById('nav-tab-1h')?.classList.toggle('active', target === 'tf1h');
      document.getElementById('nav-tab-15m')?.classList.toggle('active', target === 'tf15m');
      document.getElementById('nav-tab-5m')?.classList.toggle('active', target === 'tf5m');
      document.getElementById('nav-tab-3m')?.classList.toggle('active', target === 'tf3m');
      document.getElementById('nav-tab-predictions')?.classList.toggle('active', target === 'predictions');
      document.getElementById('nav-tab-movers')?.classList.toggle('active', target === 'movers');
      document.getElementById('nav-tab-squeezes')?.classList.toggle('active', target === 'squeezes');
      document.getElementById('nav-tab-autobot')?.classList.toggle('active', target === 'autobot');

      document.getElementById('tab-swing-view')?.classList.toggle('hidden', backendTab !== 'swing');
      document.getElementById('tab-scalp-view')?.classList.toggle('hidden', backendTab !== 'scalp');
      document.getElementById('tab-predictions-view')?.classList.toggle('hidden', target !== 'predictions');
      document.getElementById('tab-movers-view')?.classList.toggle('hidden', target !== 'movers');
      document.getElementById('tab-squeezes-view')?.classList.toggle('hidden', target !== 'squeezes');
      document.getElementById('tab-autobot-view')?.classList.toggle('hidden', target !== 'autobot');

      // Notify backend to start or stop on-demand high-frequency Tab 2 streams
      if (this.ws && this.ws.readyState === WebSocket.OPEN && prevBackendTab !== backendTab) {
        this.ws.send(JSON.stringify({ action: 'set_active_tab', tab: backendTab }));
      }

      if (backendTab === 'scalp') {
        const tf = target === 'tf3m' ? '3m' : '5m';
        window.PerpPulseScalpTab.setTimeframeMode(tf, false);
        window.PerpPulseScalpTab.onTabReveal();
        if (prevBackendTab !== 'scalp' || !window.PerpPulseScalpTab.snapshot || window.PerpPulseScalpTab.snapshot.symbol !== this.activeSymbol) {
          await this._fetchScalpSnapshot(this.activeSymbol, true);
        }
      } else if (target === 'predictions') {
        window.PerpPulseScalpTab.onTabHide();
        if (window.PerpPulsePredictionsTab.payload) window.PerpPulsePredictionsTab.update(window.PerpPulsePredictionsTab.payload);
        await this._loadInitialPredictions();
      } else if (target === 'movers') {
        window.PerpPulseScalpTab.onTabHide();
        if (window.PerpPulseMoversTab.payload) window.PerpPulseMoversTab.update(window.PerpPulseMoversTab.payload);
        await window.PerpPulseMoversTab.fetchLatest();
      } else if (target === 'squeezes') {
        window.PerpPulseScalpTab.onTabHide();
        if (window.PerpPulseSqueezesTab.payload) window.PerpPulseSqueezesTab.update(window.PerpPulseSqueezesTab.payload);
        await window.PerpPulseSqueezesTab.fetchLatest();
      } else if (target === 'autobot') {
        window.PerpPulseScalpTab.onTabHide();
        window.PerpPulseAutoBotTab.onTabReveal();
        await this._loadInitialAutoBot();
      } else {
        window.PerpPulseScalpTab.onTabHide();
        const swingTf = target === 'tf1h' ? '1h' : '15m';
        window.PerpPulseCharts.setTimeframeMode(swingTf, false);
        if (this.snapshot) {
          const prec = this.snapshot.meta?.pricePrecision ?? 4;
          const st = swingTf === '1h' ? this.snapshot.tf_1h?.structure : this.snapshot.tf_15m?.structure;
          this._renderSmcVpSidebar(st, prec, swingTf === '1h' ? '1H' : '15m');
        }
      }
    }

    async _fetchScalpSnapshot(symbol, fitCharts = true) {
      try {
        const res = await fetch(`/api/scalp/snapshot?symbol=${encodeURIComponent(symbol)}`);
        const data = await res.json();
        if (res.ok && !data.error) {
          window.PerpPulseScalpTab.loadSnapshot(data, fitCharts);
          window.PerpPulseScalpTab.onTabReveal();
        }
      } catch (err) {
        console.error('Scalp snapshot fetch failed:', err);
      }
    }

    async switchSymbol(symbol) {
      const sym = symbol.toUpperCase();
      this.activeSymbol = sym;
      const input = document.getElementById('symbol-search-input');
      if (input) input.value = sym;
      window.PerpPulseRadarDrawer.setActiveSymbol(sym);
      this._renderQuickWatchlist();

      try {
        const snapPromise = fetch(`/api/snapshot?symbol=${encodeURIComponent(sym)}`).then((r) =>
          r.json().then((d) => ({ ok: r.ok, data: d }))
        );
        const scalpPromise =
          this._isScalpActive() ? this._fetchScalpSnapshot(sym, true) : Promise.resolve();

        const [{ ok, data }] = await Promise.all([snapPromise, scalpPromise]);
        if (!ok || data.error) {
          this._showToast(`Symbol Error: ${data.error || 'Failed loading symbol'}`);
          return;
        }
        this._applySnapshot(data, true);
      } catch (err) {
        console.error('Snapshot fetch failed:', err);
      }
    }

    _applySnapshot(snap, isSymbolSwitch = false) {
      this.snapshot = snap;
      this.activeSymbol = snap.symbol;
      const prec = snap.meta?.pricePrecision ?? 4;
      const t = snap.ticker || {};
      const d = snap.derivatives || {};
      const m = snap.macro || {};

      // Pin star state
      const pinBtn = document.getElementById('active-pin-btn');
      if (pinBtn) pinBtn.classList.toggle('pinned', !!snap.pinned);

      // Top bar metrics
      this._renderTopTicker(t, prec);

      const oiUsd = d.open_interest_usdt > 0 ? fmtUsd(d.open_interest_usdt) : `${Number(d.open_interest_coins || 0).toFixed(0)}`;
      document.getElementById('top-oi-val').textContent = oiUsd;
      const oiDelta = Number(d.oi_delta_1h_pct || 0);
      const oiDeltaEl = document.getElementById('top-oi-delta');
      oiDeltaEl.textContent = `(${oiDelta >= 0 ? '+' : ''}${oiDelta.toFixed(1)}%)`;
      oiDeltaEl.className = oiDelta >= 0 ? 'bull-txt' : 'bear-txt';

      const taker = Number(d.taker_buy_sell_ratio || 1.0);
      const takerEl = document.getElementById('top-taker-ratio');
      takerEl.textContent = taker.toFixed(2);
      takerEl.className = 'metric-val mono ' + (taker >= 1.05 ? 'bull-txt' : taker <= 0.95 ? 'bear-txt' : '');

      this._renderTrapPills(snap.traps, snap.squeeze_intel);

      // Silent 4H / 1D Macro Strip
      const b1d = document.getElementById('macro-1d-bias');
      b1d.textContent = m.bias_1d || 'RANGE';
      b1d.className =
        'chip-v ' + (m.bias_1d === 'BULLISH' ? 'badge-bull' : m.bias_1d === 'BEARISH' ? 'badge-bear' : 'badge-neutral');

      const t4h = document.getElementById('macro-4h-trend');
      t4h.textContent = m.trend_4h || 'RANGE';
      t4h.className =
        'chip-v ' + (m.trend_4h === 'UPTREND' ? 'badge-bull' : m.trend_4h === 'DOWNTREND' ? 'badge-bear' : 'badge-neutral');

      const stEl = document.getElementById('macro-4h-stretch');
      const s25 = Number(m.stretch_4h_ma25_pct || 0);
      const s99 = Number(m.stretch_4h_ma99_pct || 0);
      stEl.textContent = `MA25 ${s25 >= 0 ? '+' : ''}${s25.toFixed(1)}% | MA99 ${s99 >= 0 ? '+' : ''}${s99.toFixed(1)}%`;
      stEl.className = 'chip-v mono ' + (m.is_4h_overextended ? 'accent-txt' : '');

      document.getElementById('macro-btc-sync').textContent = m.btc_sync || '—';

      const ceil = m.nearest_ceiling;
      document.getElementById('macro-ceiling').textContent = ceil
        ? `${ceil.timeframe} ${Number(ceil.bottom).toFixed(prec)}–${Number(ceil.top).toFixed(prec)} (${ceil.distance_pct >= 0 ? '+' : ''}${ceil.distance_pct}%)`
        : 'Open Sky';

      const floor = m.nearest_floor;
      document.getElementById('macro-floor').textContent = floor
        ? `${floor.timeframe} ${Number(floor.bottom).toFixed(prec)}–${Number(floor.top).toFixed(prec)} (${floor.distance_pct}%)`
        : '—';

      const liqOv = snap.verdict?.liquidity_overview;
      const drawEl = document.getElementById('macro-liq-draw');
      if (drawEl && liqOv) {
        const d = liqOv.liquidity_draw || 'BALANCED_LIQ_RANGE';
        drawEl.textContent =
          d === 'SHORT_LIQ_MAGNET_UP'
            ? 'MAGNET ↑ SHORT LIQ'
            : d === 'LONG_LIQ_MAGNET_DOWN'
            ? 'MAGNET ↓ LONG LIQ'
            : '2-SIDED POOLS';
        drawEl.className =
          'chip-v mono ' +
          (d === 'SHORT_LIQ_MAGNET_UP' ? 'badge-bull' : d === 'LONG_LIQ_MAGNET_DOWN' ? 'badge-bear' : 'badge-neutral');
        drawEl.title = liqOv.draw_summary || '';
      }

      // Chart headers
      document.getElementById('hdr-15m-symbol').textContent = snap.symbol;
      document.getElementById('hdr-1h-symbol').textContent = snap.symbol;
      const s15 = snap.tf_15m?.summary || {};
      const s1h = snap.tf_1h?.summary || {};
      document.getElementById('hdr-15m-stats').textContent = `RSI(14): ${s15.rsi14 ?? '—'} | ATR: ${s15.atr_pct ?? '—'}% | RVOL: ${s15.rvol ?? '—'}x`;
      document.getElementById('hdr-1h-stats').textContent = `Trend: ${s1h.trend ?? '—'} | RSI(14): ${s1h.rsi14 ?? '—'} | RVOL: ${s1h.rvol ?? '—'}x`;

      this._renderChartSmcBadges('hdr-15m-smc', snap.tf_15m?.structure, prec);
      this._renderChartSmcBadges('hdr-1h-smc', snap.tf_1h?.structure, prec);
      const is1h = this.activeTab === 'tf1h';
      this._renderSmcVpSidebar(is1h ? snap.tf_1h?.structure : snap.tf_15m?.structure, prec, is1h ? '1H' : '15m');

      // Charts + Verdict + Calculator
      window.PerpPulseRiskCalc.updateSymbolContext(snap);
      this._renderVerdict(snap.verdict, isSymbolSwitch);
      window.PerpPulseCharts.loadSnapshot(snap, isSymbolSwitch);
    }

    _renderTopTicker(t, prec) {
      const px = Number(t.last_price || 0);
      const chg = Number(t.change_24h_pct || 0);
      const lastEl = document.getElementById('top-last-price');
      lastEl.textContent = px > 0 ? px.toFixed(prec) : '—';
      lastEl.className = 'metric-val mono ' + (chg >= 0 ? 'bull-txt' : 'bear-txt');

      const chgEl = document.getElementById('top-24h-chg');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = 'metric-sub mono ' + (chg >= 0 ? 'bull-txt' : 'bear-txt');

      document.getElementById('top-mark-price').textContent = t.mark_price ? Number(t.mark_price).toFixed(prec) : '—';
      document.getElementById('top-index-price').textContent = t.index_price ? Number(t.index_price).toFixed(prec) : '—';

      const basis = Number(t.basis_pct || 0);
      const basisEl = document.getElementById('top-basis');
      basisEl.textContent = `${basis >= 0 ? '+' : ''}${basis.toFixed(3)}%`;
      basisEl.className = 'metric-val mono ' + (Math.abs(basis) >= 1.5 ? 'bear-txt' : basis < -0.4 ? 'bull-txt' : '');

      document.getElementById('top-funding-interval').textContent = `${t.funding_interval_hours || 8}h`;
      const fund = Number(t.funding_rate_pct || 0);
      const fundEl = document.getElementById('top-funding-rate');
      fundEl.textContent = `${fund >= 0 ? '+' : ''}${fund.toFixed(4)}%`;
      fundEl.className = fund <= -0.05 ? 'bull-txt' : fund >= 0.08 ? 'bear-txt' : '';

      document.getElementById('top-funding-countdown').textContent = formatCountdown(t.next_funding_ms);
      if (t.quote_volume_24h !== undefined) {
        document.getElementById('top-24h-vol').textContent = fmtUsd(t.quote_volume_24h);
      }
    }

    _renderTrapPills(traps, squeezeIntel = null) {
      const wrap = document.getElementById('trap-pills-strip');
      if (!wrap) return;
      const pills = [];
      if (squeezeIntel && squeezeIntel.phase && squeezeIntel.phase !== 'NEUTRAL') {
        const cls = squeezeIntel.action_side === 'LONG' ? 'clear' : 'danger';
        pills.push(`<span class="trap-pill ${cls}" title="${squeezeIntel.reason || ''}">${squeezeIntel.badge}</span>`);
      }
      const flags = traps?.flags || [];
      for (const f of flags.slice(0, 2)) {
        pills.push(`<span class="trap-pill ${f.severity}" title="${f.detail}">${f.label}</span>`);
      }
      if (!pills.length) {
        wrap.innerHTML = '<span class="trap-pill clear">DERIVATIVES CLEAR</span>';
        return;
      }
      wrap.innerHTML = pills.join('');
    }

    _renderChartSmcBadges(elId, struct, prec = 4) {
      const wrap = document.getElementById(elId);
      if (!wrap || !struct) return;
      const pills = [];
      const sweeps = struct.sweeps || [];
      const bos = struct.bos_choch || [];
      const obs = struct.order_blocks || [];
      const vp = struct.volume_profile;
      const fvgs = struct.fvgs || [];
      const div = struct.rsi_divergence;
      if (sweeps.length) {
        const ls = sweeps[sweeps.length - 1];
        pills.push(`<span class="smc-mini-tag ${ls.direction === 'LONG' ? 'badge-bull' : 'badge-bear'}">⚡ ${ls.label}</span>`);
      }
      if (obs.length) {
        const activeOb = obs.find((b) => b.status === 'IN_ZONE') || obs[0];
        pills.push(`<span class="smc-mini-tag ${activeOb.direction === 'BULL' ? 'badge-bull' : 'badge-bear'}">📦 ${activeOb.label}</span>`);
      }
      if (vp?.poc) {
        pills.push(`<span class="smc-mini-tag badge-neutral" title="${vp.position_label || ''}">POC ${Number(vp.poc).toFixed(prec)}</span>`);
      }
      if (bos.length) {
        const lb = bos[bos.length - 1];
        pills.push(`<span class="smc-mini-tag ${lb.direction === 'BULL' ? 'badge-bull' : 'badge-bear'}">${lb.label}</span>`);
      }
      if (fvgs.length && pills.length < 4) {
        pills.push(`<span class="smc-mini-tag badge-neutral">${fvgs.length} FVG</span>`);
      }
      if (div && div.type !== 'NONE' && pills.length < 5) {
        pills.push(`<span class="smc-mini-tag badge-bull">${div.label}</span>`);
      }
      const lmap = struct.liquidity_map;
      if (lmap?.liquidity_draw === 'SHORT_LIQ_MAGNET_UP') {
        pills.push(`<span class="smc-mini-tag badge-bull">🧲 Short Liq ↑</span>`);
      } else if (lmap?.liquidity_draw === 'LONG_LIQ_MAGNET_DOWN') {
        pills.push(`<span class="smc-mini-tag badge-bear">🧲 Long Liq ↓</span>`);
      }
      wrap.innerHTML = pills.join('');
    }

    _renderSmcVpSidebar(struct, prec = 4, tfLabel = '15m') {
      if (!struct) return;
      const vp = struct.volume_profile || {};
      const obs = struct.order_blocks || [];
      const sweeps = struct.sweeps || [];

      const titleEl = document.getElementById('vp-card-title');
      if (titleEl) titleEl.textContent = `📊 VOLUME PROFILE, OB & LIQ SWEEPS (${tfLabel})`;

      const posBadge = document.getElementById('vp-pos-badge');
      if (posBadge) {
        const pCode = vp.price_position || 'NEUTRAL';
        posBadge.textContent =
          pCode === 'ABOVE_VAH'
            ? 'ABOVE VAH ↑'
            : pCode === 'BELOW_VAL'
            ? 'BELOW VAL ↓'
            : pCode === 'UPPER_VA'
            ? 'UPPER VA'
            : pCode === 'LOWER_VA'
            ? 'LOWER VA'
            : 'IN VA';
        posBadge.className =
          'smc-mini-tag mono ' +
          (pCode === 'ABOVE_VAH' || pCode === 'UPPER_VA'
            ? 'badge-bull'
            : pCode === 'BELOW_VAL' || pCode === 'LOWER_VA'
            ? 'badge-bear'
            : 'badge-neutral');
        posBadge.title = vp.position_label || '';
      }

      const pocEl = document.getElementById('vp-15m-poc');
      const vahEl = document.getElementById('vp-15m-vah');
      const valEl = document.getElementById('vp-15m-val');
      if (pocEl) pocEl.textContent = vp.poc ? `${Number(vp.poc).toFixed(prec)} (${vp.poc_distance_pct >= 0 ? '+' : ''}${vp.poc_distance_pct}%)` : '—';
      if (vahEl) vahEl.textContent = vp.vah ? Number(vp.vah).toFixed(prec) : '—';
      if (valEl) valEl.textContent = vp.val ? Number(vp.val).toFixed(prec) : '—';

      const bullOb = obs.find((b) => b.direction === 'BULL');
      const bearOb = obs.find((b) => b.direction === 'BEAR');
      const bullEl = document.getElementById('ob-15m-bull');
      const bearEl = document.getElementById('ob-15m-bear');
      if (bullEl) {
        bullEl.textContent = bullOb
          ? `${Number(bullOb.bottom).toFixed(prec)}–${Number(bullOb.top).toFixed(prec)} • ${bullOb.status === 'IN_ZONE' ? 'IN OB NOW' : bullOb.status} (${bullOb.distance_pct}%)`
          : 'None near price';
        bullEl.title = bullOb ? bullOb.label : '';
      }
      if (bearEl) {
        bearEl.textContent = bearOb
          ? `${Number(bearOb.bottom).toFixed(prec)}–${Number(bearOb.top).toFixed(prec)} • ${bearOb.status === 'IN_ZONE' ? 'IN OB NOW' : bearOb.status} (+${Math.abs(bearOb.distance_pct)}%)`
          : 'None near price';
        bearEl.title = bearOb ? bearOb.label : '';
      }

      const swpEl = document.getElementById('swp-15m-last');
      if (swpEl) {
        if (sweeps.length) {
          const ls = sweeps[sweeps.length - 1];
          const arrow = ls.direction === 'LONG' ? 'SSL ↑' : 'BSL ↓';
          swpEl.textContent = `${arrow} @ ${Number(ls.swept_level).toFixed(prec)} (${ls.rvol}x Vol • ${ls.bars_ago ?? 0}b ago)`;
          swpEl.className = 'ob-val ' + (ls.direction === 'LONG' ? 'bull-txt' : 'bear-txt');
        } else {
          swpEl.textContent = 'No recent sweep';
          swpEl.className = 'ob-val';
        }
      }
    }

    _renderVerdict(verdict, autoSelectDominant = false) {
      if (!verdict) return;
      document.getElementById('confluence-score').textContent = verdict.confluence_score;
      document.getElementById('long-score-val').textContent = verdict.long_score;
      document.getElementById('short-score-val').textContent = verdict.short_score;
      document.getElementById('long-score-bar').style.width = `${verdict.long_score}%`;
      document.getElementById('short-score-bar').style.width = `${verdict.short_score}%`;

      const vBadge = document.getElementById('verdict-badge');
      vBadge.textContent = verdict.verdict;
      if (verdict.verdict.includes('LONG')) vBadge.className = 'verdict-pill long';
      else if (verdict.verdict.includes('SHORT')) vBadge.className = 'verdict-pill short';
      else if (verdict.verdict === 'HIGH-RISK SQUEEZE') vBadge.className = 'verdict-pill squeeze';
      else vBadge.className = 'verdict-pill neutral';

      const ul = document.getElementById('verdict-rationale');
      ul.innerHTML = (verdict.rationale || []).map((r) => `<li>${r}</li>`).join('');

      if (autoSelectDominant) {
        this.selectedPlay = verdict.short_score > verdict.long_score ? 'B' : 'A';
      }
      this.selectPlay(this.selectedPlay, autoSelectDominant);
    }

    selectPlay(playKey, fillCalculator = false) {
      this.selectedPlay = playKey;
      const tabA = document.getElementById('tab-play-a');
      const tabB = document.getElementById('tab-play-b');
      tabA.className = 'play-tab' + (playKey === 'A' ? ' active-long' : '');
      tabB.className = 'play-tab' + (playKey === 'B' ? ' active-short' : '');

      const v = this.snapshot?.verdict;
      if (!v) return;
      const play = playKey === 'A' ? v.play_a : v.play_b;
      if (!play) return;

      const statusEl = document.getElementById('play-status');
      statusEl.textContent = play.status;
      statusEl.className = 'v mono ' + (play.valid ? 'bull-txt' : 'bear-txt');

      const probEl = document.getElementById('play-prob-stats');
      if (probEl && play.prediction) {
        const pr = play.prediction;
        const wf = pr.walk_forward || {};
        const wfPart = wf.sample_trades > 0 ? ` • BT ${wf.wins}W-${wf.losses}L` : '';
        probEl.textContent = `Grade ${pr.grade} • ${pr.win_prob_pct}% Win • E[R] ${pr.expected_r >= 0 ? '+' : ''}${pr.expected_r}R${wfPart}`;
      }

      document.getElementById('play-trigger').textContent = play.trigger;
      document.getElementById('play-entry-zone').textContent = `${play.entry_zone[0]} – ${play.entry_zone[1]}`;
      document.getElementById('play-sl').textContent = play.stop_loss;
      document.getElementById('play-tp1').textContent = play.tp1;
      document.getElementById('play-tp2').textContent = play.tp2;
      document.getElementById('play-rr').textContent = `1:${play.rr_ratio}`;
      document.getElementById('play-lev').textContent = `${play.max_leverage}x`;

      const liq = play.liquidity || {};
      const mgmt = play.management || {};
      const sLiq = liq.short_liq_above;
      const lLiq = liq.long_liq_below;
      const sLiqEl = document.getElementById('play-liq-short');
      const lLiqEl = document.getElementById('play-liq-long');
      const drawPill = document.getElementById('play-liq-draw');
      const slGuardEl = document.getElementById('play-sl-guard');
      const mgmtEl = document.getElementById('play-mgmt-plan');

      if (sLiqEl) {
        sLiqEl.textContent = sLiq
          ? `${sLiq.price} (+${Number(sLiq.distance_pct).toFixed(2)}% • ${sLiq.heat}🔥)`
          : 'Open Sky ↑';
        sLiqEl.title = sLiq ? sLiq.label : '';
      }
      if (lLiqEl) {
        lLiqEl.textContent = lLiq
          ? `${lLiq.price} (${Number(lLiq.distance_pct).toFixed(2)}% • ${lLiq.heat}🔥)`
          : 'Clear Below ↓';
        lLiqEl.title = lLiq ? lLiq.label : '';
      }
      if (drawPill) {
        const ld = liq.liquidity_draw || 'BALANCED_LIQ_RANGE';
        drawPill.textContent =
          ld === 'SHORT_LIQ_MAGNET_UP'
            ? 'MAGNET ↑ SHORT LIQ'
            : ld === 'LONG_LIQ_MAGNET_DOWN'
            ? 'MAGNET ↓ LONG LIQ'
            : '2-SIDED RANGE';
        drawPill.className =
          'liq-draw-pill ' +
          (ld === 'SHORT_LIQ_MAGNET_UP' ? 'UP' : ld === 'LONG_LIQ_MAGNET_DOWN' ? 'DOWN' : 'RANGE');
      }
      if (slGuardEl) {
        slGuardEl.textContent = liq.sl_guard || 'Structural ATR Guard';
      }
      if (mgmtEl) {
        mgmtEl.textContent = mgmt.be_lock_price
          ? `BE Lock @ ${mgmt.be_lock_price} • ${mgmt.tp1_plan || ''} • ${mgmt.time_stop_label || ''}`
          : 'Scale 50% TP1 -> Move SL to Breakeven -> Trail 50% Runner to TP2';
      }

      window.PerpPulseCharts.setSelectedPlay(playKey);
      if (fillCalculator) {
        window.PerpPulseRiskCalc.fillFromPlay(play);
      }
    }

    async togglePin(symbol) {
      try {
        const res = await fetch('/api/watchlist/pin', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ symbol }),
        });
        const data = await res.json();
        this.pinnedSymbols = data.pinned_symbols || this.pinnedSymbols;
        this._renderQuickWatchlist();
        if (symbol === this.activeSymbol) {
          document.getElementById('active-pin-btn')?.classList.toggle('pinned', !!data.pinned);
        }
        if (data.radar) window.PerpPulseRadarDrawer.update(data.radar);
      } catch (err) {
        console.error('Pin update failed:', err);
      }
    }

    async updateMinVolume(minVolUsdt) {
      try {
        const res = await fetch('/api/radar/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ min_volume_usdt: minVolUsdt }),
        });
        const radar = await res.json();
        window.PerpPulseRadarDrawer.update(radar);
      } catch (err) {
        console.error('Min volume update failed:', err);
      }
    }

    async runAISynthesis() {
      const out = document.getElementById('ai-output');
      const btn = document.getElementById('btn-ai-synthesis');
      if (!out) return;
      out.textContent = `Synthesizing tactical note for ${this.activeSymbol}...`;
      btn.disabled = true;
      try {
        const res = await fetch('/api/ai-synthesis', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ symbol: this.activeSymbol }),
        });
        const data = await res.json();
        out.textContent = data.note || 'No output.';
      } catch (err) {
        out.textContent = `Synthesis request failed: ${err}`;
      } finally {
        btn.disabled = false;
      }
    }

    _connectWebSocket() {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${location.host}/ws`;
      const dot = document.getElementById('ws-status-dot');

      const ws = new WebSocket(wsUrl);
      this.ws = ws;

      ws.onopen = () => {
        dot?.classList.remove('disconnected');
        ws.send(JSON.stringify({ action: 'set_active_tab', tab: this._backendTabFor(this.activeTab) }));
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === 'snapshot' && msg.data?.symbol === this.activeSymbol) {
            this._applySnapshot(msg.data, false);
          } else if (msg.type === 'scalp_snapshot' && msg.data?.symbol === this.activeSymbol) {
            if (this._isScalpActive()) {
              window.PerpPulseScalpTab.loadSnapshot(msg.data, false);
            }
          } else if (msg.type === 'scalp_kline' && msg.data?.symbol === this.activeSymbol) {
            if (this._isScalpActive()) {
              window.PerpPulseScalpTab.updateLiveKline(msg.data.interval, msg.data.candle);
            }
          } else if (msg.type === 'scalp_micro' && msg.data?.symbol === this.activeSymbol) {
            if (this._isScalpActive()) {
              window.PerpPulseScalpTab.updateLiveMicro(msg.data);
            }
          } else if (msg.type === 'kline_tick' && msg.data?.symbol === this.activeSymbol) {
            const c = msg.data.candle;
            window.PerpPulseCharts.updateLiveCandle(msg.data.interval, c);
            if (this.snapshot) {
              this.snapshot.ticker.last_price = c.close;
              this._renderTopTicker(this.snapshot.ticker, this.snapshot.meta?.pricePrecision ?? 4);
            }
          } else if (msg.type === 'mark_tick' && msg.data?.symbol === this.activeSymbol) {
            if (this.snapshot) {
              Object.assign(this.snapshot.ticker, msg.data);
              this._renderTopTicker(this.snapshot.ticker, this.snapshot.meta?.pricePrecision ?? 4);
              if (msg.data.traps) this._renderTrapPills(msg.data.traps);
            }
          } else if (msg.type === 'predictions_update') {
            window.PerpPulsePredictionsTab.update(msg.data);
          } else if (msg.type === 'movers_update') {
            window.PerpPulseMoversTab.update(msg.data);
          } else if (msg.type === 'squeezes_update') {
            window.PerpPulseSqueezesTab.update(msg.data);
          } else if (msg.type === 'autobot_update') {
            window.PerpPulseAutoBotTab.update(msg.data);
          } else if (msg.type === 'radar_update') {
            window.PerpPulseRadarDrawer.update(msg.data);
          } else if (msg.type === 'nav_counts' && msg.data) {
            if (msg.data.movers_count !== undefined) {
              const mEl = document.getElementById('nav-mov-count');
              if (mEl) mEl.textContent = msg.data.movers_count;
            }
            if (msg.data.squeezes_count !== undefined) {
              const sEl = document.getElementById('nav-sqz-count');
              if (sEl) sEl.textContent = msg.data.squeezes_count;
            }
          } else if (msg.type === 'radar_alert') {
            this._handleRadarAlert(msg.data);
          }
        } catch (err) {
          console.error('WS message parse error:', err);
        }
      };

      ws.onclose = () => {
        dot?.classList.add('disconnected');
        setTimeout(() => this._connectWebSocket(), 2500);
      };
    }

    _startCountdownTicker() {
      setInterval(() => {
        const nextMs = this.snapshot?.ticker?.next_funding_ms;
        if (nextMs) {
          document.getElementById('top-funding-countdown').textContent = formatCountdown(nextMs);
        }
      }, 1000);
    }

    _handleRadarAlert(alert) {
      if (!alert?.symbol) return;
      const key = `${alert.symbol}:${alert.alert_type}`;
      const now = Date.now();
      if (this._cooldowns.has(key) && now - this._cooldowns.get(key) < 180000) return;
      this._cooldowns.set(key, now);

      const detail = alert.reason ? ` • ${alert.reason}` : ` (${alert.change_24h_pct >= 0 ? '+' : ''}${Number(alert.change_24h_pct).toFixed(1)}% 24h)`;
      const text = `${alert.symbol} — ${alert.alert_type.replace(/_/g, ' ')}${detail}`;
      this._showToast(text, alert.symbol);
      if (this.audioEnabled) {
        const toneType = alert.alert_type === 'IGNITING_LONG' ? 'SHORT_SQUEEZE' : alert.alert_type === 'DUMPING_SHORT' ? 'LONG_SQUEEZE' : alert.alert_type;
        this._playTone(toneType);
      }
      if (this.notifEnabled && 'Notification' in window && Notification.permission === 'granted') {
        const n = new Notification(`PerpPulse Alert: ${alert.symbol}`, { body: text });
        n.onclick = () => {
          window.focus();
          this.switchSymbol(alert.symbol);
        };
      }
    }

    _playTone(alertType) {
      try {
        if (!this.audioCtx) {
          this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        const ctx = this.audioCtx;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);

        const now = ctx.currentTime;
        if (alertType === 'SHORT_SQUEEZE') {
          // Rising dual-tone siren
          osc.type = 'triangle';
          osc.frequency.setValueAtTime(520, now);
          osc.frequency.linearRampToValueAtTime(880, now + 0.22);
        } else if (alertType === 'LONG_SQUEEZE') {
          // Falling warning tone
          osc.type = 'sawtooth';
          osc.frequency.setValueAtTime(620, now);
          osc.frequency.linearRampToValueAtTime(330, now + 0.24);
        } else {
          // Crisp execution chime for 15m SWEEP_CONFIRMED
          osc.type = 'sine';
          osc.frequency.setValueAtTime(740, now);
          osc.frequency.setValueAtTime(987, now + 0.10);
        }
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.28);
        osc.start(now);
        osc.stop(now + 0.30);
      } catch (_) {}
    }

    _showToast(message, clickSymbol = null) {
      const wrap = document.getElementById('toast-container');
      if (!wrap) return;
      const div = document.createElement('div');
      div.className = 'toast-item';
      div.innerHTML = `<div style="font-weight:700;color:#f0b90b;font-size:10px;">RADAR SIGNAL</div><div style="margin-top:2px;">${message}</div>`;
      if (clickSymbol) {
        div.addEventListener('click', () => {
          this.switchSymbol(clickSymbol);
          div.remove();
        });
      }
      wrap.appendChild(div);
      setTimeout(() => div.remove(), 7000);
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    window.PerpPulse = new PerpPulseApp();
    window.PerpPulse.boot();
  });
})();
