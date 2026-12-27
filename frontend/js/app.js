/**
 * PerpPulse 15M/1H Execution Cockpit — Main State Controller, WebSocket Client & Audio/Desktop Alerts
 */
(function () {
  function fmtUsd(val) {
    const n = Number(val || 0);
    const a = Math.abs(n);
    const sign = n < 0 ? '-' : '';
    if (a >= 1e9) return `${sign}$${(a / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(1)}M`;
    if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(0)}K`;
    return `${sign}$${a.toFixed(0)}`;
  }

  function fmtSignedUsd(val) {
    const n = Number(val || 0);
    if (n === 0) return '$0';
    return `${n > 0 ? '+' : ''}${fmtUsd(n)}`;
  }

  function fmtCoins(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
    return n.toFixed(n < 10 ? 2 : 0);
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
      window.PerpPulseMajorsTab?.init({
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
      window.PerpPulseMajorsTab?.fetchLatest();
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
      document.getElementById('nav-tab-majors')?.addEventListener('click', () => this.switchWorkspaceTab('majors'));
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

      // Overlay checkboxes + localStorage persistence
      const savedPrefs = (() => {
        try {
          return JSON.parse(localStorage.getItem('perppulse_prefs_v4') || '{}') || {};
        } catch (_e) {
          return {};
        }
      })();
      const savePref = (k, v) => {
        try {
          savedPrefs[k] = v;
          localStorage.setItem('perppulse_prefs_v4', JSON.stringify(savedPrefs));
        } catch (_e) {}
      };
      this._savePref = savePref;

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
          if (typeof savedPrefs[id] === 'boolean') {
            el.checked = savedPrefs[id];
            window.PerpPulseCharts.setToggle(key, el.checked);
          }
          el.addEventListener('change', () => {
            savePref(id, el.checked);
            window.PerpPulseCharts.setToggle(key, el.checked);
          });
        }
      }

      // Restore & persist Equity / Risk % sizer inputs across reloads
      for (const id of ['calc-equity', 'calc-risk-pct', 'sc-equity', 'sc-risk-pct']) {
        const inp = document.getElementById(id);
        if (inp) {
          if (savedPrefs[id] !== undefined && savedPrefs[id] !== '') inp.value = savedPrefs[id];
          inp.addEventListener('change', () => savePref(id, inp.value));
        }
      }

      // Power-Trader Keyboard Shortcuts (ignored while typing in form inputs)
      document.addEventListener('keydown', (ev) => {
        const tag = (ev.target?.tagName || '').toUpperCase();
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || ev.ctrlKey || ev.metaKey || ev.altKey) {
          if (ev.key === 'Escape') {
            document.getElementById('symbol-dropdown')?.classList.add('hidden');
            ev.target?.blur?.();
          }
          return;
        }
        if (ev.key === '/') {
          ev.preventDefault();
          const sInp = document.getElementById('symbol-search-input');
          sInp?.focus();
          sInp?.select();
        } else if (ev.key === '1') {
          this.switchWorkspaceTab('tf1h');
        } else if (ev.key === '2') {
          this.switchWorkspaceTab('tf15m');
        } else if (ev.key === '3') {
          this.switchWorkspaceTab('tf5m');
        } else if (ev.key === '4') {
          this.switchWorkspaceTab('tf3m');
        } else if (ev.key === 'Escape') {
          document.getElementById('symbol-dropdown')?.classList.add('hidden');
          document.getElementById('radar-drawer')?.classList.remove('mobile-radar-open');
        }
      });

      // Play A / Play B tabs + Live Dollar Payoff Preview + Global 1-Click Copy
      document.getElementById('tab-play-a')?.addEventListener('click', () => this.selectPlay('A', true, true));
      document.getElementById('tab-play-b')?.addEventListener('click', () => this.selectPlay('B', true, true));
      document.getElementById('btn-apply-play')?.addEventListener('click', () => this.selectPlay(this.selectedPlay, true, true));
      for (const id of ['calc-equity', 'calc-risk-pct']) {
        document.getElementById(id)?.addEventListener('input', () => {
          if (this._activeSwingVerdict()) this.selectPlay(this.selectedPlay, false, false);
        });
      }
      document.addEventListener('click', (e) => {
        const copyBtn = e.target.closest('[data-copy-val]');
        if (!copyBtn) return;
        const val = copyBtn.dataset.copyVal;
        const lbl = copyBtn.dataset.copyLabel || 'Value';
        if (!val) return;
        this._copyTextSafe(val).then((ok) => {
          if (!ok) return;
          const orig = copyBtn.textContent;
          copyBtn.textContent = '✓';
          setTimeout(() => {
            copyBtn.textContent = orig;
          }, 900);
          this._showToast(`Copied ${lbl}: ${val}`);
        });
      });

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

    _copyTextSafe(val) {
      if (navigator.clipboard && window.isSecureContext) {
        return navigator.clipboard
          .writeText(val)
          .then(() => true)
          .catch(() => this._fallbackExecCopy(val));
      }
      return Promise.resolve(this._fallbackExecCopy(val));
    }

    _fallbackExecCopy(val) {
      try {
        const ta = document.createElement('textarea');
        ta.value = val;
        ta.setAttribute('readonly', '');
        ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand('copy');
        document.body.removeChild(ta);
        return Boolean(ok);
      } catch (_err) {
        return false;
      }
    }

    async openPredictedSetup(sig) {
      const tfRaw = String(sig.timeframe || '').toLowerCase();
      let targetTab = 'tf15m';
      if (tfRaw === '3m') targetTab = 'tf3m';
      else if (tfRaw === '5m' || sig.tab_target === 'scalp') targetTab = 'tf5m';
      else if (tfRaw === '1h') targetTab = 'tf1h';

      const playKey = sig.side === 'SHORT' ? 'B' : 'A';
      const isStopTrig = sig.order_kind === 'STOP_TRIGGER';
      this.activeSymbol = sig.symbol.toUpperCase();
      await this.switchWorkspaceTab(targetTab, { skipInitialScalpFetch: true });
      await this.switchSymbol(sig.symbol);
      const prec = this.snapshot?.meta?.pricePrecision ?? sig.price_precision ?? 4;
      const fmtS = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(prec) : '');
      if (this._isScalpActive()) {
        window.PerpPulseScalpTab.selectPlay(playKey, false);
        window.PerpPulseScalpTab.setPinnedSignal(sig);
        const scEntryEl = document.getElementById('sc-entry');
        if (scEntryEl) {
          scEntryEl.value = fmtS(sig.entry_price);
          const lblSpan = scEntryEl.closest('label')?.querySelector('span');
          if (lblSpan) lblSpan.textContent = isStopTrig ? '⚡ Stop-Trigger Entry' : 'Entry Price';
        }
        document.getElementById('sc-sl').value = fmtS(sig.active_stop_loss || sig.stop_loss);
        document.getElementById('sc-tp').value = fmtS(sig.tp2);
        window.PerpPulseScalpTab.recalculateSizer();
        if (isStopTrig) {
          this._showToast(`⚡ ${sig.symbol}: Use STOP-MARKET Trigger @ ${fmtS(sig.entry_price)} (do NOT place passive limit)`);
        }
      } else if (sig.fromMover5m) {
        // v5.2: Never inject tight 5m Mover/Major scalp stop into 15m/1H Swing risk/leverage calculator!
        this.selectPlay(playKey, true);
      } else {
        this.selectPlay(playKey, false);
        window.PerpPulseCharts.setPinnedSignal(sig);
        document.getElementById('calc-entry').value = fmtS(sig.entry_price);
        document.getElementById('calc-sl').value = fmtS(sig.active_stop_loss || sig.stop_loss);
        window.PerpPulseRiskCalc.recalculate();
      }
    }

    async switchWorkspaceTab(tab, opts = {}) {
      const aliasMap = {
        swing: 'tf15m',
        '15m': 'tf15m',
        '1h': 'tf1h',
        scalp: 'tf5m',
        '5m': 'tf5m',
        '3m': 'tf3m',
      };
      const normalized = aliasMap[tab] || tab;
      const validTabs = ['tf1h', 'tf15m', 'tf5m', 'tf3m', 'predictions', 'majors', 'movers', 'squeezes', 'autobot'];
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
      document.getElementById('nav-tab-majors')?.classList.toggle('active', target === 'majors');
      document.getElementById('nav-tab-squeezes')?.classList.toggle('active', target === 'squeezes');
      document.getElementById('nav-tab-autobot')?.classList.toggle('active', target === 'autobot');

      document.getElementById('tab-swing-view')?.classList.toggle('hidden', backendTab !== 'swing');
      document.getElementById('tab-scalp-view')?.classList.toggle('hidden', backendTab !== 'scalp');
      document.getElementById('tab-predictions-view')?.classList.toggle('hidden', target !== 'predictions');
      document.getElementById('tab-movers-view')?.classList.toggle('hidden', target !== 'movers');
      document.getElementById('tab-majors-view')?.classList.toggle('hidden', target !== 'majors');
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
        if (
          !opts.skipInitialScalpFetch &&
          (prevBackendTab !== 'scalp' || !window.PerpPulseScalpTab.snapshot || window.PerpPulseScalpTab.snapshot.symbol !== this.activeSymbol)
        ) {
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
      } else if (target === 'majors') {
        window.PerpPulseScalpTab.onTabHide();
        if (window.PerpPulseMajorsTab?.payload) window.PerpPulseMajorsTab.update(window.PerpPulseMajorsTab.payload);
        await window.PerpPulseMajorsTab?.fetchLatest();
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
          window.PerpPulseRiskCalc.updateSymbolContext(this.snapshot, target);
          const activeV = this._activeSwingVerdict();
          if (activeV) {
            this._renderVerdict(activeV, true);
          }
        }
      }
    }

    _activeSwingVerdict() {
      if (!this.snapshot) return null;
      if (this.activeTab === 'tf1h' && this.snapshot.verdict_1h) {
        return this.snapshot.verdict_1h;
      }
      return this.snapshot.verdict || null;
    }

    async _fetchScalpSnapshot(symbol, fitCharts = true) {
      const targetSym = symbol.toUpperCase();
      this._scalpReqSeq = (this._scalpReqSeq || 0) + 1;
      const reqId = this._scalpReqSeq;
      try {
        const res = await fetch(`/api/scalp/snapshot?symbol=${encodeURIComponent(targetSym)}`);
        const data = await res.json();
        if (reqId !== this._scalpReqSeq || this.activeSymbol !== targetSym) return;
        if (res.ok && !data.error) {
          window.PerpPulseScalpTab.loadSnapshot(data, fitCharts);
          if (this._isScalpActive()) {
            window.PerpPulseScalpTab.onTabReveal();
          }
        } else if (this._isScalpActive()) {
          this._showToast(`Scalp Chart Warning: ${data.error || 'Temporary rate limit — retrying'}`);
        }
      } catch (err) {
        console.error('Scalp snapshot fetch failed:', err);
      }
    }

    async switchSymbol(symbol) {
      const sym = symbol.toUpperCase();
      this._switchSeq = (this._switchSeq || 0) + 1;
      const reqSeq = this._switchSeq;
      this.activeSymbol = sym;
      const input = document.getElementById('symbol-search-input');
      if (input) input.value = sym;
      window.PerpPulseRadarDrawer.setActiveSymbol(sym);
      this._renderQuickWatchlist();

      try {
        const res = await fetch(`/api/snapshot?symbol=${encodeURIComponent(sym)}`);
        const data = await res.json();
        if (reqSeq !== this._switchSeq || this.activeSymbol !== sym) return;
        if (!res.ok || data.error) {
          this._showToast(`Symbol Error: ${data.error || 'Failed loading symbol'}`);
          return;
        }
        this._applySnapshot(data, true);
        // Server's switch_active_symbol pushes scalp_snapshot over WS when Tab 2 is active; only REST-fetch if WS did not populate it
        if (this._isScalpActive() && window.PerpPulseScalpTab.snapshot?.symbol !== sym) {
          await this._fetchScalpSnapshot(sym, true);
        }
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

      // Silent 4H / 1D Macro Strip + 90D Cycle Chip
      const b1d = document.getElementById('macro-1d-bias');
      b1d.textContent = m.bias_1d || 'RANGE';
      b1d.className =
        'chip-v ' + (m.bias_1d === 'BULLISH' ? 'badge-bull' : m.bias_1d === 'BEARISH' ? 'badge-bear' : 'badge-neutral');

      const cyc90 = snap.coin_intel?.cycle_90d || m.cycle_90d || {};
      const cycChip = document.getElementById('macro-90d-cycle');
      if (cycChip) {
        if (cyc90.available !== false && cyc90.cycle_pos_90d_pct !== undefined) {
          const pos = Number(cyc90.cycle_pos_90d_pct);
          const ph = cyc90.cycle_phase || '';
          const tag =
            ph === 'REVERSING_UP_FROM_LOW'
              ? `🟢 ${pos.toFixed(0)}% (REVERSING ↑)`
              : ph === 'AT_90D_LOWEST_FLOOR'
              ? `💎 ${pos.toFixed(0)}% (90D LOW)`
              : ph === 'MULTI_MONTH_BASE_BREAKOUT'
              ? `🚀 ${pos.toFixed(0)}% (BASE BRK ↑)`
              : ph === 'CYCLE_TOP_EXHAUSTION'
              ? `⚠️ ${pos.toFixed(0)}% (90D HIGH)`
              : `${pos.toFixed(0)}% OF 90D`;
          cycChip.textContent = tag;
          cycChip.className =
            'chip-v mono ' +
            (ph === 'REVERSING_UP_FROM_LOW' || ph === 'MULTI_MONTH_BASE_BREAKOUT' || ph === 'AT_90D_LOWEST_FLOOR'
              ? 'badge-bull'
              : ph === 'CYCLE_TOP_EXHAUSTION'
              ? 'badge-bear'
              : 'badge-neutral');
          cycChip.title = cyc90.reversal_summary || '';
        } else {
          cycChip.textContent = '—';
        }
      }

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
      this._renderCoinIntel(snap, prec);

      // Charts + Verdict + Calculator (timeframe-matched: 1H verdict on tf1h, 15m verdict on tf15m)
      window.PerpPulseRiskCalc.updateSymbolContext(snap, this.activeTab);
      this._renderVerdict(this._activeSwingVerdict(), isSymbolSwitch);
      window.PerpPulseCharts.loadSnapshot(snap, isSymbolSwitch);
    }

    _renderCoinIntel(snap, prec = 4) {
      const ci = snap.coin_intel || {};
      const d = snap.derivatives || {};
      const t = snap.ticker || {};
      const m = snap.macro || {};
      const cyc = ci.cycle_90d || m.cycle_90d || {};
      const setTxt = (id, txt, cls = null, title = null) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.textContent = txt;
        if (cls !== null) el.className = cls;
        if (title !== null) el.title = title;
      };

      const oiUsd = Number(ci.open_interest_usdt ?? d.open_interest_usdt ?? 0);
      const oiCoins = Number(ci.open_interest_coins ?? d.open_interest_coins ?? 0);
      const oiPctile = Number(ci.oi_30d_percentile ?? d.oi_30d_percentile ?? 50);
      const baseSym = ci.base_asset || snap.meta?.baseAsset || snap.symbol.replace(/USDT$/, '');

      setTxt('ci-oi-usd', oiUsd > 0 ? fmtUsd(oiUsd) : '—');
      setTxt(
        'ci-oi-sub',
        `${fmtCoins(oiCoins)} ${baseSym} • 30D ${oiPctile.toFixed(0)}%ile`,
        'sub muted',
        `OI/24h Vol Ratio: ${ci.oi_to_vol_ratio_pct ?? '—'}%`
      );

      const d24Pct = Number(ci.oi_delta_24h_pct ?? d.oi_delta_24h_pct ?? 0);
      const d24Usd = Number(ci.oi_delta_24h_usd ?? d.oi_delta_24h_usd ?? 0);
      const d1hPct = Number(ci.oi_delta_1h_pct ?? d.oi_delta_1h_pct ?? 0);
      const d7dPct = Number(ci.oi_delta_7d_pct ?? d.oi_delta_7d_pct ?? 0);
      setTxt(
        'ci-oi-flow-main',
        `24H ${d24Pct >= 0 ? '+' : ''}${d24Pct.toFixed(1)}% (${fmtSignedUsd(d24Usd)})`,
        'v ' + (d24Pct > 0.5 ? 'bull-txt' : d24Pct < -0.5 ? 'bear-txt' : '')
      );
      setTxt(
        'ci-oi-flow-sub',
        `1H ${d1hPct >= 0 ? '+' : ''}${d1hPct.toFixed(1)}% • 7D ${d7dPct >= 0 ? '+' : ''}${d7dPct.toFixed(1)}%`,
        'sub muted'
      );

      const perpVol = Number(ci.perp_vol_24h_usd ?? t.quote_volume_24h ?? 0);
      const spotVol = Number(ci.spot_vol_24h_usd ?? 0);
      const combVol = Number(ci.combined_vol_24h_usd || perpVol + spotVol);
      setTxt('ci-comb-vol', fmtUsd(combVol));
      setTxt(
        'ci-vol-split',
        ci.has_spot ? `Perp ${fmtUsd(perpVol)} • Spot ${fmtUsd(spotVol)}` : `Perp ${fmtUsd(perpVol)} (Perp-Only)`,
        'sub muted'
      );

      const net24 = Number(ci.net_taker_24h_usd ?? 0);
      const net1h = Number(ci.net_taker_1h_usd ?? 0);
      const tbPct = Number(ci.taker_buy_24h_pct ?? 50);
      setTxt(
        'ci-net-taker',
        `${fmtSignedUsd(net24)} ${net24 >= 0 ? 'Buy' : 'Sell'}`,
        'v ' + (net24 > 0 ? 'bull-txt' : net24 < 0 ? 'bear-txt' : '')
      );
      setTxt('ci-taker-sub', `1H ${fmtSignedUsd(net1h)} • ${tbPct.toFixed(1)}% Buyers`, 'sub muted');

      const bid20 = Number(ci.bid_depth_20_usd ?? d.bid_depth_20_usd ?? 0);
      const ask20 = Number(ci.ask_depth_20_usd ?? d.ask_depth_20_usd ?? 0);
      setTxt(
        'ci-book-walls',
        bid20 > 0 || ask20 > 0 ? `B ${fmtUsd(bid20)} / A ${fmtUsd(ask20)}` : '—',
        'v ' + (bid20 > ask20 * 1.15 ? 'bull-txt' : ask20 > bid20 * 1.15 ? 'bear-txt' : '')
      );
      const bWall = ci.largest_bid_wall || d.largest_bid_wall;
      const aWall = ci.largest_ask_wall || d.largest_ask_wall;
      const bWallUsd = Number(bWall?.usd ?? bWall?.notional_usd ?? 0);
      const aWallUsd = Number(aWall?.usd ?? aWall?.notional_usd ?? 0);
      const wallTxt =
        bWallUsd > 0 || aWallUsd > 0
          ? (bWallUsd >= aWallUsd
              ? `Bid Wall ${fmtUsd(bWallUsd)} @ ${Number(bWall.price).toFixed(prec)}`
              : `Ask Wall ${fmtUsd(aWallUsd)} @ ${Number(aWall.price).toFixed(prec)}`)
          : 'Top-20 resting liquidity';
      setTxt('ci-wall-sub', wallTxt, 'sub muted');

      const apr = Number(ci.funding_apr_pct ?? t.funding_apr_pct ?? 0);
      const avgTr = Number(ci.avg_trade_usd ?? t.avg_trade_usd ?? 0);
      const trCnt = Number(ci.trades_24h ?? t.trades_24h ?? 0);
      setTxt(
        'ci-carry-apr',
        `${apr >= 0 ? '+' : ''}${apr.toFixed(1)}% APR`,
        'v ' + (apr <= -15 ? 'bull-txt' : apr >= 35 ? 'bear-txt' : '')
      );
      setTxt(
        'ci-trade-sub',
        avgTr > 0 ? `Avg $${avgTr.toFixed(0)}/trade • ${fmtCoins(trCnt)} fills` : '—',
        'sub muted'
      );

      // Whales vs Crowd L/S Bar (maps all 5 smart_money_bias states + explicit edge %)
      const wLong = Number(ci.whale_long_pct ?? d.whale_long_pct ?? 50);
      const cLong = Number(ci.crowd_long_pct ?? d.crowd_long_pct ?? 50);
      const wEdge = Number(ci.whale_vs_crowd_diff_pct ?? d.whale_vs_crowd_diff_pct ?? (wLong - cLong));
      const smBias = ci.smart_money_bias || d.smart_money_bias || 'BALANCED';
      setTxt('ci-whale-lbl', `🐋 Whales ${wLong.toFixed(1)}% L`, wLong >= 52 ? 'bull-txt' : wLong <= 48 ? 'bear-txt' : '');
      const smLabelMap = {
        WHALES_LONG_VS_CROWD: `Whales Accumulating (${wEdge >= 0 ? '+' : ''}${wEdge.toFixed(1)}%) ↑`,
        WHALES_SHORT_VS_CROWD: `Whales Hedging (${wEdge >= 0 ? '+' : ''}${wEdge.toFixed(1)}%) ↓`,
        WHALES_NET_LONG: `Whales Net Long (${wLong.toFixed(0)}%) ↑`,
        WHALES_NET_SHORT: `Whales Net Short (${(100 - wLong).toFixed(0)}%) ↓`,
      };
      setTxt('ci-smart-bias', smLabelMap[smBias] || `Balanced (${wEdge >= 0 ? '+' : ''}${wEdge.toFixed(1)}%)`);
      setTxt('ci-crowd-lbl', `👥 Crowd ${cLong.toFixed(1)}% L`);
      const wFill = document.getElementById('ci-whale-fill');
      if (wFill) wFill.style.width = `${Math.max(5, Math.min(95, wLong))}%`;

      // 90-Day (3-Month) Cycle & Bottom Reversal Box
      const cPos = Number(cyc.cycle_pos_90d_pct ?? 50);
      const lo90 = cyc.low_90d ? Number(cyc.low_90d).toFixed(prec) : '—';
      const hi90 = cyc.high_90d ? Number(cyc.high_90d).toFixed(prec) : '—';
      const hDays = cyc.history_days ? `${Math.round(cyc.history_days)}D` : '90D';
      const phase = cyc.cycle_phase || 'MID_CYCLE_RANGE';
      const badgeCls =
        phase === 'REVERSING_UP_FROM_LOW' || phase === 'MULTI_MONTH_BASE_BREAKOUT' || phase === 'AT_90D_LOWEST_FLOOR'
          ? 'smc-mini-tag badge-bull mono'
          : phase === 'CYCLE_TOP_EXHAUSTION'
          ? 'smc-mini-tag badge-bear mono'
          : 'smc-mini-tag badge-neutral mono';
      setTxt('ci-cycle-badge', cyc.cycle_badge || `${hDays} SCAN`, badgeCls, cyc.reversal_summary || '');
      setTxt('ci-90d-low', lo90);
      setTxt('ci-90d-high', hi90);
      const gain90 = Number(cyc.gain_from_90d_low_pct || 0);
      setTxt(
        'ci-90d-pos',
        `${hDays} Pos: ${cPos.toFixed(1)}% (${gain90 >= 0 ? '+' : ''}${gain90.toFixed(1)}% off low)`
      );
      const rFill = document.getElementById('ci-90d-fill');
      const rDot = document.getElementById('ci-90d-dot');
      if (rFill) rFill.style.width = `${Math.max(2, Math.min(98, cPos))}%`;
      if (rDot) rDot.style.left = `${Math.max(2, Math.min(98, cPos))}%`;

      const flr = cyc.accumulation_floor;
      const upFrom = cyc.going_up_from_price;
      let flrLine = 'Scanning multi-month swing lows...';
      if (flr && upFrom) {
        flrLine = `↑ From ${Number(upFrom).toFixed(prec)} (${flr.bounces}x Floor • Avg +${flr.avg_rally_pct}% bounce)`;
      } else if (flr) {
        flrLine = `Floor ${Number(flr.bottom).toFixed(prec)}–${Number(flr.top).toFixed(prec)} (${flr.bounces}x • Avg +${flr.avg_rally_pct}%)`;
      } else if (upFrom) {
        flrLine = `↑ Turning up from ${Number(upFrom).toFixed(prec)} (+${Number(cyc.going_up_gain_pct || 0).toFixed(1)}%)`;
      }
      setTxt('ci-going-up', flrLine, 'bull-txt', cyc.reversal_summary || '');

      const lo30 = cyc.low_30d ? Number(cyc.low_30d).toFixed(prec) : '—';
      const hi30 = cyc.high_30d ? Number(cyc.high_30d).toFixed(prec) : '—';
      const poc90 = cyc.poc_90d ? Number(cyc.poc_90d).toFixed(prec) : '—';
      setTxt('ci-30d-poc', `30D ${lo30}–${hi30} • POC ${poc90}`);

      const wf90L = cyc.wf_90d_long || m.wf_90d_long;
      const wf90S = cyc.wf_90d_short || m.wf_90d_short;
      if (wf90L && wf90L.sample_trades > 0) {
        const sPart = wf90S && wf90S.sample_trades > 0 ? ` | S: ${wf90S.win_rate_pct}% (${wf90S.sample_trades})` : '';
        setTxt('ci-90d-bt', `L: ${wf90L.wins}W-${wf90L.losses}L (${wf90L.win_rate_pct}% WR)${sPart}`, 'accent-txt');
      } else {
        setTxt('ci-90d-bt', `${hDays} history loaded (${cyc.bars_4h || 0}×4H bars)`, 'accent-txt');
      }

      // Mirror compact summary to 3m/5m Scalp sidebar too
      setTxt('sc-ci-badge', cyc.cycle_badge || `${cPos.toFixed(0)}% 90D`, badgeCls);
      setTxt('sc-ci-oi', oiUsd > 0 ? fmtUsd(oiUsd) : '—');
      setTxt(
        'sc-ci-flow',
        `${d24Pct >= 0 ? '+' : ''}${d24Pct.toFixed(1)}% OI • ${fmtSignedUsd(net24)}`,
        d24Pct >= 0 && net24 >= 0 ? 'bull-txt' : d24Pct < 0 && net24 < 0 ? 'bear-txt' : ''
      );
      setTxt('sc-ci-pos', `${cPos.toFixed(1)}% (Lo ${lo90})`);
      setTxt('sc-ci-floor', upFrom ? `↑ ${Number(upFrom).toFixed(prec)}` : lo90, 'bull-txt');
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
      const inst = this.snapshot?.verdict?.institutional_intel;
      if (inst?.oi_quadrant?.quadrant && inst.oi_quadrant.quadrant !== 'BALANCED_FLOW') {
        const qCls = inst.oi_quadrant.quadrant === 'FRESH_LONGS_BUILDING' ? 'clear' : inst.oi_quadrant.quadrant === 'FRESH_SHORTS_BUILDING' ? 'danger' : 'info';
        pills.push(`<span class="trap-pill ${qCls}" title="${inst.oi_quadrant.summary || ''}">${inst.oi_quadrant.badge}</span>`);
      }
      if (inst?.pdh_pdl?.sweep_badge) {
        pills.push(`<span class="trap-pill info">${inst.pdh_pdl.sweep_badge}</span>`);
      }
      if (inst?.weekly_levels?.weekly_badge) {
        pills.push(`<span class="trap-pill info">${inst.weekly_levels.weekly_badge}</span>`);
      }
      if (inst?.vwap_band_regime && inst.vwap_band_regime !== 'IN_BANDS') {
        pills.push(`<span class="trap-pill warning">VWAP ${Number(inst.vwap_zscore || 0) >= 0 ? '+' : ''}${Number(inst.vwap_zscore || 0).toFixed(1)}σ</span>`);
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
      const whRev = struct.whale_reversals;
      if (whRev && (whRev.signal === 'TOP_REVERSAL' || whRev.signal === 'BOTTOM_REVERSAL')) {
        const isBot = whRev.signal === 'BOTTOM_REVERSAL';
        pills.push(`<span class="smc-mini-tag ${isBot ? 'badge-bull' : 'badge-bear'}">🐋 ${whRev.badge || (isBot ? 'SPRING' : 'UTAD')} (${whRev.score})</span>`);
      }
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

      const whBanner = document.getElementById('whale-reversal-banner');
      if (whBanner) {
        const wr = verdict.institutional_intel?.whale_reversal;
        if (wr && (wr.signal === 'TOP_REVERSAL' || wr.signal === 'BOTTOM_REVERSAL')) {
          const isBot = wr.signal === 'BOTTOM_REVERSAL';
          whBanner.className = `whale-rev-banner ${isBot ? 'bottom' : 'top'} mono`;
          whBanner.innerHTML = `<strong>🐋 ${wr.badge || (isBot ? 'WHALE BOTTOM' : 'WHALE TOP')} (${wr.score})</strong> <span>${wr.summary || ''}</span>`;
        } else {
          whBanner.className = 'whale-rev-banner hidden mono';
          whBanner.innerHTML = '';
        }
      }

      const ul = document.getElementById('verdict-rationale');
      ul.innerHTML = (verdict.rationale || []).map((r) => `<li>${r}</li>`).join('');

      if (autoSelectDominant) {
        this.selectedPlay = verdict.short_score > verdict.long_score ? 'B' : 'A';
      }
      this.selectPlay(this.selectedPlay, autoSelectDominant, false);
    }

    selectPlay(playKey, fillCalculator = false, clearPin = false) {
      this.selectedPlay = playKey;
      const tabA = document.getElementById('tab-play-a');
      const tabB = document.getElementById('tab-play-b');
      tabA.className = 'play-tab' + (playKey === 'A' ? ' active-long' : '');
      tabB.className = 'play-tab' + (playKey === 'B' ? ' active-short' : '');

      const v = this._activeSwingVerdict();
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

      const prec = this.snapshot?.meta?.pricePrecision ?? 4;
      const fmtP = (val) => (Number.isFinite(Number(val)) ? Number(val).toFixed(prec) : '—');
      document.getElementById('play-trigger').textContent = play.trigger;
      const lad = play.entry_ladder;
      const entryNum = Number(play.entry_price || 0);
      const e1Num = Number(lad?.e1_price || 0);
      const e2Num = Number(lad?.e2_price || 0);
      const e2Weight = Number(lad?.e2_weight ?? 0);
      const e1Weight = Number(lad?.e1_weight ?? 1);
      const hasDeepE2 = e2Weight > 0.01 && e2Num > 0 && Math.abs(e2Num - entryNum) > 1e-12;
      const hasLegacyE1 = !hasDeepE2 && e1Weight < 0.99 && e1Num > 0 && Math.abs(e1Num - entryNum) > 1e-12;
      const entryStr = fmtP(entryNum);
      const e1Str = hasLegacyE1 ? fmtP(e1Num) : entryStr;
      const e2Str = hasDeepE2 ? fmtP(e2Num) : entryStr;
      const slStr = fmtP(play.stop_loss);
      const tp1Str = fmtP(play.tp1);
      const tp2Str = fmtP(play.tp2);
      document.getElementById('play-entry-zone').textContent = hasDeepE2
        ? `60% @ ${entryStr} • 40% @ ${e2Str}`
        : hasLegacyE1
        ? `40% @ ${e1Str} • 60% @ ${entryStr}`
        : `${entryStr} (${fmtP(play.entry_zone?.[0])}–${fmtP(play.entry_zone?.[1])})`;
      document.getElementById('play-sl').textContent = slStr;
      document.getElementById('play-tp1').textContent = tp1Str;
      document.getElementById('play-tp2').textContent = tp2Str;
      document.getElementById('play-rr').textContent = `1:${play.rr_ratio}`;
      document.getElementById('play-lev').textContent = `${play.max_leverage}x`;

      // Bind exact fixed-decimal tick-rounded prices for 1-click Copy buttons (never scientific notation!)
      const setCopy = (id, val, lbl) => {
        const b = document.getElementById(id);
        if (b) {
          b.dataset.copyVal = String(val ?? '');
          b.dataset.copyLabel = lbl;
        }
      };
      setCopy('btn-copy-entry', entryStr, `${this.activeSymbol} Entry`);
      setCopy('btn-copy-sl', slStr, `${this.activeSymbol} SL`);
      setCopy('btn-copy-tp1', tp1Str, `${this.activeSymbol} TP1`);
      setCopy('btn-copy-tp2', tp2Str, `${this.activeSymbol} TP2`);
      const ticketBtn = document.getElementById('btn-copy-ticket');
      if (ticketBtn) {
        const ladTxt = hasDeepE2
          ? `E1 (60%): ${entryStr}, E2 (40% Deep): ${e2Str}`
          : hasLegacyE1
          ? `E1 (40%): ${e1Str}, E2 (60%): ${entryStr}`
          : `Limit Entry: ${entryStr}`;
        ticketBtn.dataset.copyVal = `${this.activeSymbol} ${play.side} | ${ladTxt} | Mark SL: ${slStr} | TP1 (50%): ${tp1Str} | TP2: ${tp2Str} | Max Lev: ${play.max_leverage}x`;
        ticketBtn.dataset.copyLabel = `${this.activeSymbol} Ticket`;
      }

      // Render 6-Point Pre-Trade Confidence Checklist & Live Distance / Dollar Preview
      const chk = play.checklist;
      const mcBox = document.getElementById('manual-checklist-box');
      const mcBadge = document.getElementById('mc-badge');
      const mcGuide = document.getElementById('mc-guidance');
      const mcList = document.getElementById('mc-checks-list');
      const distEl = document.getElementById('play-entry-dist');
      const livePxNow = Number(this.snapshot?.ticker?.last_price || play.entry_price || 0);
      const distPctNow = livePxNow > 0 ? ((Number(play.entry_price) - livePxNow) / livePxNow) * 100 : 0;
      if (distEl) {
        distEl.textContent = Math.abs(distPctNow) <= 0.25 ? 'IN ZONE NOW' : `${distPctNow >= 0 ? '+' : ''}${distPctNow.toFixed(2)}%`;
      }
      if (chk && mcBox && mcBadge && mcGuide && mcList) {
        const isReady = chk.tier === 'SNIPER_READY' || chk.tier === 'HIGH_CONFIDENCE';
        mcBox.className = 'manual-checklist-box ' + (isReady ? 'tier-ready' : chk.tier === 'WAIT' ? 'tier-wait' : '');
        mcBadge.textContent = chk.badge || `${chk.passed}/6 CHECKS`;
        mcBadge.className =
          'smc-mini-tag mono ' + (isReady ? 'badge-bull' : chk.tier === 'WAIT' ? 'badge-bear' : 'badge-neutral');
        mcGuide.textContent = chk.guidance || '';
        mcList.innerHTML = (chk.checks || [])
          .map(
            (c) =>
              `<div class="mc-check-item ${c.ok ? 'ok' : 'fail'}" title="${c.detail || ''}"><span>${c.ok ? '✓' : '✗'}</span><span>${c.label}</span></div>`
          )
          .join('');
      }

      // Compute exact after-fee & margin-capped $ Risk, $ TP1, and $ TP2 matching RiskCalculatorUI
      const eqIn = parseFloat(document.getElementById('calc-equity')?.value || '1000');
      const rkIn = parseFloat(document.getElementById('calc-risk-pct')?.value || '1');
      const elR = document.getElementById('mp-risk-usd');
      const elT1 = document.getElementById('mp-tp1-usd');
      const elT2 = document.getElementById('mp-tp2-usd');
      if (Number.isFinite(eqIn) && eqIn > 0 && Number.isFinite(rkIn) && rkIn > 0) {
        const riskBudget = eqIn * (Math.max(rkIn, 0.05) / 100.0);
        const stopDist = Math.abs(entryNum - Number(play.stop_loss));
        if (stopDist > 0 && entryNum > 0) {
          const levMp = Math.max(1, Number(play.max_leverage || window.PerpPulseRiskCalc?.recommendLeverage?.() || 3));
          const feePerCoin = entryNum * 0.0008;
          const effLossPerCoin = stopDist + feePerCoin;
          let rawQty = riskBudget / effLossPerCoin;
          const maxNotional = eqIn * 0.95 * levMp;
          if (rawQty * entryNum > maxNotional) rawQty = maxNotional / entryNum;
          const stepMp = Number(this.snapshot?.meta?.stepSize || 0);
          const qtyMp = stepMp > 0 ? Math.floor((rawQty + 1e-12) / stepMp) * stepMp : rawQty;
          const actualRiskMp = qtyMp * stopDist + qtyMp * entryNum * 0.0008;
          const tp1Dist = Math.abs(Number(play.tp1) - entryNum);
          const tp2Dist = Math.abs(Number(play.tp2) - entryNum);
          const tp1HalfUsd = Math.max(0, 0.5 * qtyMp * (tp1Dist - feePerCoin));
          const blendTp2Usd = Math.max(0, 0.5 * qtyMp * (tp1Dist - feePerCoin) + 0.5 * qtyMp * (tp2Dist - feePerCoin));
          if (elR) elR.textContent = `-$${actualRiskMp.toFixed(2)}`;
          if (elT1) elT1.textContent = `+$${tp1HalfUsd.toFixed(2)} (50%)`;
          if (elT2) elT2.textContent = `+$${blendTp2Usd.toFixed(2)} total`;
        } else {
          if (elR) elR.textContent = '—';
          if (elT1) elT1.textContent = '—';
          if (elT2) elT2.textContent = '—';
        }
      }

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

      window.PerpPulseCharts.setSelectedPlay(playKey, clearPin);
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
        if (this._wsConnectedOnce && this.activeSymbol) {
          ws.send(JSON.stringify({ action: 'switch_symbol', symbol: this.activeSymbol }));
        }
        this._wsConnectedOnce = true;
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
              const prec = this.snapshot.meta?.pricePrecision ?? 4;
              this._renderTopTicker(this.snapshot.ticker, prec);
              const actV = this._activeSwingVerdict();
              const actPlay = actV ? (this.selectedPlay === 'A' ? actV.play_a : actV.play_b) : null;
              const distElLive = document.getElementById('play-entry-dist');
              if (actPlay && distElLive && Number(c.close) > 0) {
                const dPct = ((Number(actPlay.entry_price) - Number(c.close)) / Number(c.close)) * 100;
                distElLive.textContent = Math.abs(dPct) <= 0.25 ? 'IN ZONE NOW' : `${dPct >= 0 ? '+' : ''}${dPct.toFixed(2)}%`;
              }
              const ci = this.snapshot.coin_intel;
              if (ci) {
                if (ci.open_interest_coins > 0) {
                  ci.open_interest_usdt = ci.open_interest_coins * c.close;
                  const elOi = document.getElementById('ci-oi-usd');
                  if (elOi) elOi.textContent = fmtUsd(ci.open_interest_usdt);
                  const elTopOi = document.getElementById('top-oi-val');
                  if (elTopOi) elTopOi.textContent = fmtUsd(ci.open_interest_usdt);
                }
                const c90 = ci.cycle_90d;
                if (c90 && c90.high_90d > c90.low_90d) {
                  const pos = Math.max(0, Math.min(100, ((c.close - c90.low_90d) / (c90.high_90d - c90.low_90d)) * 100));
                  const gain = ((c.close - c90.low_90d) / Math.max(c90.low_90d, 1e-12)) * 100;
                  c90.cycle_pos_90d_pct = pos;
                  c90.gain_from_90d_low_pct = gain;
                  const posEl = document.getElementById('ci-90d-pos');
                  const hDays = c90.history_days ? `${Math.round(c90.history_days)}D` : '90D';
                  if (posEl) posEl.textContent = `${hDays} Pos: ${pos.toFixed(1)}% (${gain >= 0 ? '+' : ''}${gain.toFixed(1)}% off low)`;
                  const rFill = document.getElementById('ci-90d-fill');
                  const rDot = document.getElementById('ci-90d-dot');
                  if (rFill) rFill.style.width = `${Math.max(2, Math.min(98, pos))}%`;
                  if (rDot) rDot.style.left = `${Math.max(2, Math.min(98, pos))}%`;
                }
              }
            }
          } else if (msg.type === 'mark_tick' && msg.data?.symbol === this.activeSymbol) {
            if (this.snapshot) {
              const td = msg.data;
              if (td.mark_price !== undefined) this.snapshot.ticker.mark_price = td.mark_price;
              if (td.index_price !== undefined) this.snapshot.ticker.index_price = td.index_price;
              if (td.funding_rate_pct !== undefined) this.snapshot.ticker.funding_rate_pct = td.funding_rate_pct;
              if (td.next_funding_ms !== undefined) this.snapshot.ticker.next_funding_ms = td.next_funding_ms;
              if (td.basis_pct !== undefined && td.basis_pct !== null) this.snapshot.ticker.basis_pct = td.basis_pct;
              if (td.funding_interval_hours !== undefined) this.snapshot.ticker.funding_interval_hours = td.funding_interval_hours;
              this._renderTopTicker(this.snapshot.ticker, this.snapshot.meta?.pricePrecision ?? 4);
              if (td.live_oi_usdt && this.snapshot.coin_intel) {
                this.snapshot.coin_intel.open_interest_usdt = td.live_oi_usdt;
                for (const id of ['ci-oi-usd', 'top-oi-val', 'sc-ci-oi']) {
                  const el = document.getElementById(id);
                  if (el) el.textContent = fmtUsd(td.live_oi_usdt);
                }
              }
              if (td.funding_apr_pct !== undefined && td.funding_apr_pct !== null) {
                const apr = Number(td.funding_apr_pct);
                const aprEl = document.getElementById('ci-carry-apr');
                if (aprEl) {
                  aprEl.textContent = `${apr >= 0 ? '+' : ''}${apr.toFixed(1)}% APR`;
                  aprEl.className = `v mono ${apr >= 35 ? 'bear-txt' : apr <= -15 ? 'bull-txt' : ''}`;
                }
              }
              if (td.traps) {
                this.snapshot.traps = td.traps;
                this._renderTrapPills(td.traps, this.snapshot.squeeze_intel);
              }
              window.PerpPulseRiskCalc.updateSymbolContext(this.snapshot, this.activeTab);
            }
          } else if (msg.type === 'predictions_update') {
            window.PerpPulsePredictionsTab.update(msg.data);
          } else if (msg.type === 'movers_update') {
            window.PerpPulseMoversTab.update(msg.data);
          } else if (msg.type === 'majors_update') {
            window.PerpPulseMajorsTab?.update(msg.data);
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
            if (msg.data.majors_count !== undefined) {
              const majEl = document.getElementById('nav-maj-count');
              if (majEl) majEl.textContent = msg.data.majors_count;
            }
            if (msg.data.squeezes_count !== undefined) {
              const sEl = document.getElementById('nav-sqz-count');
              if (sEl) sEl.textContent = msg.data.squeezes_count;
            }
          } else if (msg.type === 'radar_alert') {
            this._handleRadarAlert(msg.data);
          } else if (msg.type === 'manual_trade_alert' && msg.data) {
            this._handleManualTradeAlert(msg.data);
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

    _handleManualTradeAlert(al) {
      const wrap = document.getElementById('toast-container');
      if (wrap) {
        const div = document.createElement('div');
        div.className = 'toast-item';
        const col = al.severity === 'danger' ? '#f6465d' : al.severity === 'clear' ? '#0ecb81' : '#f0b90b';
        div.style.borderLeft = `3px solid ${col}`;
        div.innerHTML = `<div style="font-weight:700;color:${col};font-size:10.5px;">${al.title}</div><div style="margin-top:3px;font-size:11px;color:#f8fafc;">${al.message}</div>`;
        if (al.symbol) {
          div.addEventListener('click', () => {
            this.switchSymbol(al.symbol);
            div.remove();
          });
        }
        wrap.appendChild(div);
        setTimeout(() => div.remove(), 14000);
      }
      if (this.audioEnabled) {
        this._playTone(al.severity === 'danger' ? 'LONG_SQUEEZE' : 'SHORT_SQUEEZE');
      }
      if ('Notification' in window && Notification.permission === 'granted') {
        const n = new Notification(al.title, { body: al.message });
        n.onclick = () => {
          window.focus();
          if (al.symbol) this.switchSymbol(al.symbol);
        };
      }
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
        const toneType = (alert.alert_type === 'IGNITING_LONG' || alert.alert_type === 'PRE_PUMP_LONG')
          ? 'SHORT_SQUEEZE'
          : (alert.alert_type === 'DUMPING_SHORT' || alert.alert_type === 'PRE_DUMP_SHORT')
            ? 'LONG_SQUEEZE'
            : alert.alert_type;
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
