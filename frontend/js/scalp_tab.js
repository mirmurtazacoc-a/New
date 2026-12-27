/**
 * Tab 2 Controller: 3m / 5m Scalping Workspace, Synced CVD Sub-Pane,
 * Live Top-10 OBI & Spread Guard, Fee-Adjusted Sizer (0.5% Risk), and Stale/Tilt Guards.
 */
(function () {
  function fmtUsdShort(val) {
    const n = Number(val || 0);
    const sign = n < 0 ? '-' : '';
    const a = Math.abs(n);
    if (a >= 1e9) return `${sign}$${(a / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(2)}M`;
    if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(1)}K`;
    return `${sign}$${a.toFixed(0)}`;
  }

  class ScalpTabController {
    constructor() {
      this.initialized = false;
      this.isActive = false;
      this.activeTf = '3m';
      this.splitMode = false;
      this.showCvd = false;
      this.snapshot = null;
      this.selectedPlay = 'A';
      this.toggles = {
        vp: true,
        ob: true,
        liq: true,
        zones: true,
        emas: true,
        smc: true,
        fvg: true,
        plays: true,
      };
      this.panels = {};
      this.cvdPanel = null;
      this._syncing = false;

      // Stale-Trade & 3-Loss Tilt Guard state
      this.holdStartMs = null;
      this.wins = 0;
      this.losses = 0;
      this.consecutiveLosses = 0;
      this.cooldownUntilMs = 0;
      this._loadGuardState();
    }

    init() {
      if (this.initialized) return;
      this.initialized = true;

      this.panels['3m'] = this._createPricePanel('3m', 'chart-3m', 'overlay-3m', 'stage-3m');
      this.panels['5m'] = this._createPricePanel('5m', 'chart-5m', 'overlay-5m', 'stage-5m');
      this.cvdPanel = this._createCvdPanel('chart-cvd', 'stage-cvd');
      this._wireSync();
      this._bindControls();
      this._startGuardClock();
      this._renderGuardStats();
    }

    _createPricePanel(tf, containerId, canvasId, stageId) {
      const stage = document.getElementById(stageId);
      const container = document.getElementById(containerId);
      const canvas = document.getElementById(canvasId);

      const chart = LightweightCharts.createChart(container, {
        autoSize: false,
        layout: {
          background: { type: 'solid', color: '#131720' },
          textColor: '#848e9c',
          fontSize: 10.5,
          fontFamily: 'JetBrains Mono, monospace',
        },
        grid: {
          vertLines: { color: 'rgba(38, 46, 61, 0.42)' },
          horzLines: { color: 'rgba(38, 46, 61, 0.42)' },
        },
        crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
        rightPriceScale: {
          borderColor: '#262e3d',
          scaleMargins: { top: 0.08, bottom: 0.18 },
        },
        timeScale: {
          borderColor: '#262e3d',
          timeVisible: true,
          secondsVisible: false,
          rightOffset: 6,
        },
      });

      const candleSeries = chart.addCandlestickSeries({
        upColor: '#0ecb81',
        downColor: '#f6465d',
        borderUpColor: '#0ecb81',
        borderDownColor: '#f6465d',
        wickUpColor: '#0ecb81',
        wickDownColor: '#f6465d',
      });

      const volumeSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: '',
      });
      volumeSeries.priceScale().applyOptions({
        scaleMargins: { top: 0.84, bottom: 0 },
      });

      const ema9Series = chart.addLineSeries({
        color: '#00e676',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      const ema21Series = chart.addLineSeries({
        color: '#ff9800',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      const vwapSeries = chart.addLineSeries({
        color: '#00d2ff',
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
      });

      const panel = {
        tf,
        stage,
        card: stage?.closest('.chart-card'),
        container,
        canvas,
        chart,
        candleSeries,
        volumeSeries,
        ema9Series,
        ema21Series,
        vwapSeries,
        priceLines: [],
        tfData: null,
        _rafId: 0,
        _lastLiveOverlayMs: 0,
        _needsInitialFit: false,
      };

      const redraw = () => this._scheduleRedraw(panel);
      chart.timeScale().subscribeVisibleLogicalRangeChange(redraw);
      if (stage) {
        stage.addEventListener('wheel', redraw, { passive: true });
        stage.addEventListener('pointermove', (ev) => {
          if (ev.buttons !== 0) redraw();
        }, { passive: true });
        stage.addEventListener('pointerup', redraw, { passive: true });
        stage.addEventListener('dblclick', redraw, { passive: true });
      }

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const { width, height } = entry.contentRect;
          if (width > 0 && height > 0) {
            const w = Math.floor(width);
            const h = Math.floor(height);
            chart.resize(w, h);
            const dpr = window.devicePixelRatio || 1;
            canvas.width = Math.floor(w * dpr);
            canvas.height = Math.floor(h * dpr);
            canvas.style.width = w + 'px';
            canvas.style.height = h + 'px';
            if (panel._needsInitialFit && panel.tfData?.candles?.length) {
              this._fitPanelRange(panel);
              panel._needsInitialFit = false;
            }
            this._scheduleRedraw(panel);
          }
        }
      });
      ro.observe(stage);
      return panel;
    }

    _withSyncLock(fn) {
      this._syncing = true;
      if (this._syncUnlockRaf) cancelAnimationFrame(this._syncUnlockRaf);
      try {
        fn();
      } catch (_) {}
      this._syncUnlockRaf = requestAnimationFrame(() => {
        this._syncUnlockRaf = 0;
        this._syncing = false;
      });
    }

    _fitPanelRange(panel, barsToShow = 96) {
      const candles = panel?.tfData?.candles || [];
      if (!candles.length) return;
      const rect = panel.stage?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) {
        panel._needsInitialFit = true;
        return;
      }
      this._withSyncLock(() => {
        const lastIdx = candles.length - 1;
        panel.chart.timeScale().setVisibleLogicalRange({
          from: Math.max(0, lastIdx - barsToShow),
          to: lastIdx + 8,
        });
      });
      panel._needsInitialFit = false;
    }

    _isPanelVisible(panel) {
      if (!this.isActive || !panel) return false;
      if (panel.card && panel.card.classList.contains('hidden')) return false;
      return true;
    }

    _scheduleRedraw(panel) {
      if (!panel || panel._rafId || !this._isPanelVisible(panel)) return;
      panel._rafId = requestAnimationFrame(() => {
        panel._rafId = 0;
        if (this._isPanelVisible(panel)) {
          this._drawOverlay(panel);
        }
      });
    }

    _createCvdPanel(containerId, stageId) {
      const stage = document.getElementById(stageId);
      const container = document.getElementById(containerId);
      const chart = LightweightCharts.createChart(container, {
        autoSize: false,
        layout: {
          background: { type: 'solid', color: '#11161f' },
          textColor: '#848e9c',
          fontSize: 10,
          fontFamily: 'JetBrains Mono, monospace',
        },
        grid: {
          vertLines: { color: 'rgba(38, 46, 61, 0.35)' },
          horzLines: { color: 'rgba(38, 46, 61, 0.35)' },
        },
        rightPriceScale: {
          borderColor: '#262e3d',
          scaleMargins: { top: 0.12, bottom: 0.12 },
        },
        timeScale: {
          borderColor: '#262e3d',
          timeVisible: true,
          secondsVisible: false,
          rightOffset: 6,
        },
      });

      const baselineSeries = chart.addBaselineSeries({
        baseValue: { type: 'price', price: 0 },
        topLineColor: '#0ecb81',
        topFillColor1: 'rgba(14, 203, 129, 0.28)',
        topFillColor2: 'rgba(14, 203, 129, 0.04)',
        bottomLineColor: '#f6465d',
        bottomFillColor1: 'rgba(246, 70, 93, 0.04)',
        bottomFillColor2: 'rgba(246, 70, 93, 0.28)',
        lineWidth: 1.5,
        priceFormat: { type: 'volume' },
      });

      const cvdObj = { stage, container, chart, series: baselineSeries, data: [], _needsInitialFit: false };
      if (stage) {
        const roCvd = new ResizeObserver((entries) => {
          for (const entry of entries) {
            const { width, height } = entry.contentRect;
            if (width > 0 && height > 0) {
              chart.resize(Math.floor(width), Math.floor(height));
              if (cvdObj._needsInitialFit && cvdObj.data.length) {
                this._withSyncLock(() => {
                  const lastIdx = cvdObj.data.length - 1;
                  chart.timeScale().setVisibleLogicalRange({
                    from: Math.max(0, lastIdx - 96),
                    to: lastIdx + 8,
                  });
                });
                cvdObj._needsInitialFit = false;
              }
            }
          }
        });
        roCvd.observe(stage);
      }
      return cvdObj;
    }

    _wireSync() {
      const p3 = this.panels['3m'];
      const p5 = this.panels['5m'];
      const pCvd = this.cvdPanel;
      if (!p3 || !p5 || !pCvd) return;

      const mapLogicalRange = (range, srcArr, srcSec, dstArr, dstSec) => {
        if (!srcArr?.length || !dstArr?.length) return range;
        const sLastIdx = srcArr.length - 1;
        const sLastT = srcArr[sLastIdx].time;
        const dLastIdx = dstArr.length - 1;
        const dLastT = dstArr[dLastIdx].time;
        const tFrom = sLastT + (range.from - sLastIdx) * srcSec;
        const tTo = sLastT + (range.to - sLastIdx) * srcSec;
        return {
          from: dLastIdx + (tFrom - dLastT) / dstSec,
          to: dLastIdx + (tTo - dLastT) / dstSec,
        };
      };

      // Invertible logical-range sync strictly when CVD pane is visible (eliminates 60fps zoom-ratchet collapse!)
      p3.chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (!this.isActive || !this.showCvd || this._syncing || !range) return;
        if (!this.splitMode && this.activeTf !== '3m') return;
        this._withSyncLock(() => {
          pCvd.chart.timeScale().setVisibleLogicalRange(range);
        });
      });

      p5.chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (!this.isActive || !this.showCvd || this._syncing || !range) return;
        if (this.splitMode || this.activeTf !== '5m') return;
        const cvdSec = this._cvdBarSec();
        const mapped = cvdSec === 300 ? range : mapLogicalRange(range, p5.tfData?.candles, 300, pCvd.data, cvdSec);
        this._withSyncLock(() => {
          pCvd.chart.timeScale().setVisibleLogicalRange(mapped);
        });
      });

      pCvd.chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (!this.isActive || !this.showCvd || this._syncing || !range) return;
        this._withSyncLock(() => {
          if (this.activeTf === '5m' && !this.splitMode) {
            const cvdSec = this._cvdBarSec();
            const mapped = cvdSec === 300 ? range : mapLogicalRange(range, pCvd.data, cvdSec, p5.tfData?.candles, 300);
            p5.chart.timeScale().setVisibleLogicalRange(mapped);
          } else {
            p3.chart.timeScale().setVisibleLogicalRange(range);
          }
        });
      });

      // Bidirectional visibility-guarded crosshair sync across 3m, 5m, and CVD
      const syncCrosshairFrom = (srcKey, param) => {
        if (!this.isActive || this._syncing) return;
        this._syncing = true;
        try {
          const show3 = this.splitMode || this.activeTf === '3m';
          const show5 = this.splitMode || this.activeTf === '5m';
          const cvdSec = this._cvdBarSec();
          if (param && param.time) {
            if (srcKey !== 'cvd' && this.showCvd) {
              const tCvd = Math.floor(param.time / cvdSec) * cvdSec;
              const cvdBar = (this.cvdPanel?.data || []).find((b) => b.time === tCvd);
              if (cvdBar) pCvd.chart.setCrosshairPosition(cvdBar.value, tCvd, pCvd.series);
            }
            if (srcKey !== '5m' && show5) {
              const t5 = Math.floor(param.time / 300) * 300;
              const c5Bar = (p5.tfData?.candles || []).find((b) => b.time === t5);
              if (c5Bar) p5.chart.setCrosshairPosition(c5Bar.close, t5, p5.candleSeries);
            }
            if (srcKey !== '3m' && show3) {
              const t3 = Math.floor(param.time / 180) * 180;
              const c3Bar = (p3.tfData?.candles || []).find((b) => b.time === t3);
              if (c3Bar) p3.chart.setCrosshairPosition(c3Bar.close, t3, p3.candleSeries);
            }
          } else {
            if (srcKey !== 'cvd' && this.showCvd) pCvd.chart.clearCrosshairPosition();
            if (srcKey !== '5m' && show5) p5.chart.clearCrosshairPosition();
            if (srcKey !== '3m' && show3) p3.chart.clearCrosshairPosition();
          }
        } catch (_) {}
        this._syncing = false;
      };

      p3.chart.subscribeCrosshairMove((p) => syncCrosshairFrom('3m', p));
      p5.chart.subscribeCrosshairMove((p) => syncCrosshairFrom('5m', p));
      pCvd.chart.subscribeCrosshairMove((p) => syncCrosshairFrom('cvd', p));
    }

    _bindControls() {
      const togMap = {
        'tog-sc-vp': 'vp',
        'tog-sc-ob': 'ob',
        'tog-sc-liq': 'liq',
        'tog-sc-zones': 'zones',
        'tog-sc-emas': 'emas',
        'tog-sc-smc': 'smc',
        'tog-sc-fvg': 'fvg',
        'tog-sc-plays': 'plays',
      };
      for (const [id, key] of Object.entries(togMap)) {
        document.getElementById(id)?.addEventListener('change', (e) => {
          this.toggles[key] = e.target.checked;
          if (key === 'emas') {
            for (const p of Object.values(this.panels)) {
              p.ema9Series.applyOptions({ visible: e.target.checked });
              p.ema21Series.applyOptions({ visible: e.target.checked });
              p.vwapSeries.applyOptions({ visible: e.target.checked });
            }
          }
          this._refreshMarkersAndPlayLines();
          this.redrawAll();
        });
      }

      document.getElementById('tog-sc-cvd')?.addEventListener('change', (e) => {
        this.showCvd = !!e.target.checked;
        this._applyPaneVisibility();
      });
      document.getElementById('tog-sc-split')?.addEventListener('change', (e) => {
        this.splitMode = !!e.target.checked;
        this._applyPaneVisibility();
      });
      document.getElementById('btn-max-chart-scalp')?.addEventListener('click', () => {
        const drawer = document.getElementById('radar-drawer');
        if (drawer) {
          drawer.classList.toggle('collapsed');
          const btn = document.getElementById('btn-drawer-collapse');
          if (btn) btn.textContent = drawer.classList.contains('collapsed') ? '▴' : '▾';
          setTimeout(() => this.onTabReveal(), 200);
        }
      });

      document.getElementById('sc-tab-a')?.addEventListener('click', () => {
        this.pinnedSignal = null;
        this.selectPlay('A', true);
      });
      document.getElementById('sc-tab-b')?.addEventListener('click', () => {
        this.pinnedSignal = null;
        this.selectPlay('B', true);
      });
      document.getElementById('btn-sc-apply')?.addEventListener('click', () => this.selectPlay(this.selectedPlay, true));

      const calcInputs = ['sc-equity', 'sc-risk-pct', 'sc-entry', 'sc-sl', 'sc-tp', 'sc-fee-mode', 'sc-bnb-discount'];
      for (const id of calcInputs) {
        const el = document.getElementById(id);
        el?.addEventListener('input', () => this.recalculateSizer());
        el?.addEventListener('change', () => this.recalculateSizer());
      }

      // Stale-Trade & Tilt Guard buttons
      document.getElementById('btn-sc-timer-start')?.addEventListener('click', () => {
        if (this.holdStartMs) {
          this.holdStartMs = null;
          document.getElementById('btn-sc-timer-start').textContent = '▶ Start Timer';
        } else {
          this.holdStartMs = Date.now();
          document.getElementById('btn-sc-timer-start').textContent = '⏸ Pause';
        }
        this._updateTimerDisplay();
      });
      document.getElementById('btn-sc-timer-reset')?.addEventListener('click', () => {
        this.holdStartMs = null;
        document.getElementById('btn-sc-timer-start').textContent = '▶ Start Timer';
        this._updateTimerDisplay();
      });

      document.getElementById('btn-sc-win')?.addEventListener('click', () => this._recordOutcome('WIN'));
      document.getElementById('btn-sc-loss')?.addEventListener('click', () => this._recordOutcome('LOSS'));
      document.getElementById('btn-sc-scratch')?.addEventListener('click', () => this._recordOutcome('SCRATCH'));
      document.getElementById('btn-sc-unlock')?.addEventListener('click', () => {
        this.consecutiveLosses = 0;
        this.cooldownUntilMs = 0;
        this._saveGuardState();
        this._renderGuardStats();
      });
    }

    _activeVerdict() {
      if (!this.snapshot) return null;
      if (this.activeTf === '5m' && this.snapshot.verdict_5m) {
        return this.snapshot.verdict_5m;
      }
      return this.snapshot.verdict_3m || this.snapshot.verdict || null;
    }

    _activeCvdPkg() {
      if (!this.snapshot) return null;
      if (this.activeTf === '5m' && !this.splitMode && this.snapshot.cvd_5m?.series?.length) {
        return this.snapshot.cvd_5m;
      }
      return this.snapshot.cvd || null;
    }

    _cvdBarSec() {
      return this.activeTf === '5m' && !this.splitMode && this.snapshot?.cvd_5m?.series?.length ? 300 : 180;
    }

    _populateCvdFromActive(fitCharts = false) {
      if (!this.snapshot || !this.cvdPanel) return;
      const cvdPkg = this._activeCvdPkg();
      const cvdPts = (cvdPkg?.series || []).map((pt) => ({ time: pt.time, value: pt.value }));
      this.cvdPanel.data = cvdPts;
      this._withSyncLock(() => {
        this.cvdPanel.series.setData(cvdPts);
        if (fitCharts && cvdPts.length) {
          const cvdRect = this.cvdPanel.stage?.getBoundingClientRect();
          if (cvdRect && cvdRect.width > 0 && cvdRect.height > 0) {
            const lastIdx = cvdPts.length - 1;
            this.cvdPanel.chart.timeScale().setVisibleLogicalRange({
              from: Math.max(0, lastIdx - 96),
              to: lastIdx + 8,
            });
            this.cvdPanel._needsInitialFit = false;
          } else {
            this.cvdPanel._needsInitialFit = true;
          }
        }
      });
      const div = cvdPkg?.meta?.divergence || 'NONE';
      const divEl = document.getElementById('hdr-cvd-div');
      if (divEl) {
        divEl.textContent = div === 'NONE' ? 'CVD IN-GEAR' : div.replace('_', ' ');
        divEl.className =
          'smc-mini-tag ' +
          (div === 'BULL_ABSORPTION' ? 'badge-bull' : div === 'BEAR_EXHAUSTION' ? 'badge-bear' : 'badge-neutral');
      }
    }

    setTimeframeMode(tf, splitMode = null) {
      if (tf === '3m' || tf === '5m') {
        this.activeTf = tf;
      }
      if (splitMode !== null) {
        this.splitMode = !!splitMode;
      }
      this._applyPaneVisibility();
      this.init();
      const splitChk = document.getElementById('tog-sc-split');
      if (splitChk) splitChk.checked = this.splitMode;
      if (this.snapshot) {
        const prec = this.snapshot.meta?.pricePrecision ?? 4;
        const activeStruct = this.activeTf === '5m' ? this.snapshot.tf_5m?.structure : this.snapshot.tf_3m?.structure;
        this._renderMicroSmcVpSidebar(activeStruct, prec, this.activeTf);
        this._populateCvdFromActive(true);
        const activeV = this._activeVerdict();
        if (activeV) {
          this._renderVerdict(activeV, true);
        }
        this.recalculateSizer();
      }
    }

    _applyPaneVisibility() {
      const card3 = document.getElementById('card-3m');
      const card5 = document.getElementById('card-5m');
      const cardCvd = document.getElementById('card-cvd');
      const show3 = this.splitMode || this.activeTf === '3m';
      const show5 = this.splitMode || this.activeTf === '5m';
      card3?.classList.toggle('hidden', !show3);
      card5?.classList.toggle('hidden', !show5);
      cardCvd?.classList.toggle('hidden', !this.showCvd);

      const pureSingle = !this.splitMode && !this.showCvd;
      card3?.classList.toggle('single-full-chart', pureSingle);
      card5?.classList.toggle('single-full-chart', pureSingle);
      if (!this.splitMode && this.showCvd) {
        if (card3) card3.style.flex = '78';
        if (card5) card5.style.flex = '78';
        if (cardCvd) cardCvd.style.flex = '22';
      } else {
        if (card3) card3.style.flex = '';
        if (card5) card5.style.flex = '';
        if (cardCvd) cardCvd.style.flex = '';
      }
      if (this.isActive) this.onTabReveal();
    }

    onTabReveal() {
      this.init();
      this.isActive = true;
      const pill = document.getElementById('sc-stream-pill');
      if (pill && pill.textContent.includes('PAUSED')) {
        pill.textContent = 'LIVE SYNCING';
        pill.className = 'chip-v badge-bull mono';
      }
      requestAnimationFrame(() => {
        for (const panel of Object.values(this.panels)) {
          const rect = panel.stage?.getBoundingClientRect();
          if (rect && rect.width > 0 && rect.height > 0) {
            const w = Math.floor(rect.width);
            const h = Math.floor(rect.height);
            panel.chart.resize(w, h);
            const dpr = window.devicePixelRatio || 1;
            panel.canvas.width = Math.floor(w * dpr);
            panel.canvas.height = Math.floor(h * dpr);
            panel.canvas.style.width = w + 'px';
            panel.canvas.style.height = h + 'px';
            if (panel._needsInitialFit && panel.tfData?.candles?.length) {
              this._fitPanelRange(panel);
            }
            requestAnimationFrame(() => this._drawOverlay(panel));
          }
        }
        const cvdRect = this.cvdPanel?.stage?.getBoundingClientRect();
        if (cvdRect && cvdRect.width > 0 && cvdRect.height > 0) {
          this.cvdPanel.chart.resize(Math.floor(cvdRect.width), Math.floor(cvdRect.height));
          if (this.cvdPanel._needsInitialFit && this.cvdPanel.data.length) {
            this._withSyncLock(() => {
              const lastIdx = this.cvdPanel.data.length - 1;
              this.cvdPanel.chart.timeScale().setVisibleLogicalRange({
                from: Math.max(0, lastIdx - 96),
                to: lastIdx + 8,
              });
            });
            this.cvdPanel._needsInitialFit = false;
          }
        }
      });
    }

    onTabHide() {
      this.isActive = false;
      const pill = document.getElementById('sc-stream-pill');
      if (pill) {
        pill.textContent = 'PAUSED (TAB 1)';
        pill.className = 'chip-v badge-neutral mono';
      }
    }

    loadSnapshot(snap, fitCharts = true) {
      this.init();
      if (this.pinnedSignal && this.pinnedSignal.symbol !== snap.symbol) {
        this.pinnedSignal = null;
      }
      this.snapshot = snap;
      const prec = snap.meta?.pricePrecision ?? 4;
      const minMove = snap.meta?.tickSize ?? 0.0001;

      this._populatePricePanel(this.panels['3m'], snap.tf_3m, prec, minMove, fitCharts);
      this._populatePricePanel(this.panels['5m'], snap.tf_5m, prec, minMove, fitCharts);

      // Populate active timeframe CVD sub-pane (5m CVD on pure 5m mode, 3m CVD on 3m/split)
      this._populateCvdFromActive(fitCharts);

      // Guardrails Strip
      const g = snap.guardrails || {};
      this._setBiasBadge('sc-bias-15m', g.bias_15m);
      this._setBiasBadge('sc-bias-1h', g.bias_1h);
      this._setBiasBadge('sc-bias-4h', g.bias_4h);
      const cDist = Number(g.nearest_ceiling?.distance_pct || 0);
      const fDist = Number(g.nearest_floor?.distance_pct || 0);
      document.getElementById('sc-ceiling').textContent = g.nearest_ceiling
        ? `${g.nearest_ceiling.timeframe} ${Number(g.nearest_ceiling.bottom).toFixed(prec)} (${cDist >= 0 ? '+' : ''}${cDist.toFixed(2)}%)`
        : 'Clear';
      document.getElementById('sc-floor').textContent = g.nearest_floor
        ? `${g.nearest_floor.timeframe} ${Number(g.nearest_floor.top).toFixed(prec)} (${fDist >= 0 ? '+' : ''}${fDist.toFixed(2)}%)`
        : '—';

      // Headers
      document.getElementById('hdr-3m-symbol').textContent = snap.symbol;
      document.getElementById('hdr-5m-symbol').textContent = snap.symbol;
      const s3 = snap.tf_3m?.summary || {};
      const s5 = snap.tf_5m?.summary || {};
      document.getElementById('hdr-3m-stats').textContent = `EMA(9/21): ${s3.ema_alignment ?? '—'} | RSI: ${s3.rsi14 ?? '—'} | ATR: ${s3.atr_pct ?? '—'}%`;
      document.getElementById('hdr-5m-stats').textContent = `EMA(9/21): ${s5.ema_alignment ?? '—'} | RSI: ${s5.rsi14 ?? '—'} | RVOL: ${s5.rvol ?? '—'}x`;
      this._renderMicroSmcTags('hdr-3m-smc', snap.tf_3m?.structure, prec);
      this._renderMicroSmcTags('hdr-5m-smc', snap.tf_5m?.structure, prec);
      const activeStruct = this.activeTf === '5m' ? snap.tf_5m?.structure : snap.tf_3m?.structure;
      this._renderMicroSmcVpSidebar(activeStruct, prec, this.activeTf);

      // Initial Orderbook + CVD readout
      const activeCvd = this._activeCvdPkg();
      this.updateLiveMicro({
        ...snap.orderbook,
        cvd_live: activeCvd?.meta?.cvd_now ?? snap.cvd?.meta?.cvd_now ?? 0,
        bar_delta_live: activeCvd?.meta?.delta_last_bar ?? snap.cvd?.meta?.delta_last_bar ?? 0,
      });

      // Verdict & Play Cards (timeframe-matched: 5m verdict on 5m tab, 3m verdict on 3m tab)
      this._renderVerdict(this._activeVerdict(), fitCharts);
      this._refreshMarkersAndPlayLines();
      if (this.isActive) this.redrawAll();
    }

    _setBiasBadge(id, val) {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = val || 'RANGE';
      el.className = 'chip-v ' + (val === 'BULLISH' ? 'badge-bull' : val === 'BEARISH' ? 'badge-bear' : 'badge-neutral');
    }

    _renderMicroSmcTags(elId, struct, prec = 4) {
      const wrap = document.getElementById(elId);
      if (!wrap || !struct) return;
      const tags = [];
      const sweeps = struct.sweeps || [];
      const obs = struct.order_blocks || [];
      const vp = struct.volume_profile;
      const bos = struct.bos_choch || [];
      const lmap = struct.liquidity_map;
      const whRev = struct.whale_reversals;
      if (whRev && (whRev.signal === 'TOP_REVERSAL' || whRev.signal === 'BOTTOM_REVERSAL')) {
        const isBot = whRev.signal === 'BOTTOM_REVERSAL';
        tags.push(`<span class="smc-mini-tag ${isBot ? 'badge-bull' : 'badge-bear'}">🐋 ${whRev.badge || (isBot ? 'SPRING' : 'UTAD')} (${whRev.score})</span>`);
      }
      if (sweeps.length) {
        const ls = sweeps[sweeps.length - 1];
        tags.push(`<span class="smc-mini-tag ${ls.direction === 'LONG' ? 'badge-bull' : 'badge-bear'}">⚡ ${ls.label}</span>`);
      }
      if (obs.length) {
        const b = obs.find((x) => x.status === 'IN_ZONE') || obs[0];
        tags.push(`<span class="smc-mini-tag ${b.direction === 'BULL' ? 'badge-bull' : 'badge-bear'}">📦 ${b.label}</span>`);
      }
      if (vp?.poc) {
        tags.push(`<span class="smc-mini-tag badge-neutral">POC ${Number(vp.poc).toFixed(prec)}</span>`);
      }
      if (bos.length && tags.length < 4) {
        const lb = bos[bos.length - 1];
        tags.push(`<span class="smc-mini-tag ${lb.direction === 'BULL' ? 'badge-bull' : 'badge-bear'}">${lb.label}</span>`);
      }
      if (lmap?.liquidity_draw === 'SHORT_LIQ_MAGNET_UP') {
        tags.push(`<span class="smc-mini-tag badge-bull">🧲 Short Liq ↑</span>`);
      } else if (lmap?.liquidity_draw === 'LONG_LIQ_MAGNET_DOWN') {
        tags.push(`<span class="smc-mini-tag badge-bear">🧲 Long Liq ↓</span>`);
      }
      wrap.innerHTML = tags.join('');
    }

    _renderMicroSmcVpSidebar(struct, prec = 4, tfLabel = '3m') {
      if (!struct) return;
      const vp = struct.volume_profile || {};
      const obs = struct.order_blocks || [];
      const sweeps = struct.sweeps || [];

      const titleEl = document.getElementById('sc-vp-card-title');
      if (titleEl) titleEl.textContent = `📊 MICRO VOL PROFILE, OB & SWEEPS (${tfLabel})`;
      const lPoc = document.getElementById('sc-vp-poc-lbl');
      const lVah = document.getElementById('sc-vp-vah-lbl');
      const lVal = document.getElementById('sc-vp-val-lbl');
      if (lPoc) lPoc.textContent = `${tfLabel} POC`;
      if (lVah) lVah.textContent = `${tfLabel} VAH`;
      if (lVal) lVal.textContent = `${tfLabel} VAL`;

      const posEl = document.getElementById('sc-vp-pos-badge');
      if (posEl) {
        const pCode = vp.price_position || 'NEUTRAL';
        posEl.textContent = pCode === 'ABOVE_VAH' ? 'ABOVE VAH ↑' : pCode === 'BELOW_VAL' ? 'BELOW VAL ↓' : pCode.replace('_', ' ');
        posEl.className =
          'smc-mini-tag mono ' +
          (pCode === 'ABOVE_VAH' || pCode === 'UPPER_VA'
            ? 'badge-bull'
            : pCode === 'BELOW_VAL' || pCode === 'LOWER_VA'
            ? 'badge-bear'
            : 'badge-neutral');
      }
      const pocEl = document.getElementById('sc-vp-poc');
      const vahEl = document.getElementById('sc-vp-vah');
      const valEl = document.getElementById('sc-vp-val');
      if (pocEl) pocEl.textContent = vp.poc ? Number(vp.poc).toFixed(prec) : '—';
      if (vahEl) vahEl.textContent = vp.vah ? Number(vp.vah).toFixed(prec) : '—';
      if (valEl) valEl.textContent = vp.val ? Number(vp.val).toFixed(prec) : '—';

      const bullOb = obs.find((b) => b.direction === 'BULL');
      const bearOb = obs.find((b) => b.direction === 'BEAR');
      const bEl = document.getElementById('sc-ob-bull');
      const sEl = document.getElementById('sc-ob-bear');
      if (bEl) {
        bEl.textContent = bullOb
          ? `${Number(bullOb.bottom).toFixed(prec)}–${Number(bullOb.top).toFixed(prec)} (${bullOb.status === 'IN_ZONE' ? 'IN OB' : bullOb.status})`
          : 'None near price';
      }
      if (sEl) {
        sEl.textContent = bearOb
          ? `${Number(bearOb.bottom).toFixed(prec)}–${Number(bearOb.top).toFixed(prec)} (${bearOb.status === 'IN_ZONE' ? 'IN OB' : bearOb.status})`
          : 'None near price';
      }
      const swEl = document.getElementById('sc-swp-last');
      if (swEl) {
        if (sweeps.length) {
          const ls = sweeps[sweeps.length - 1];
          swEl.textContent = `${ls.direction === 'LONG' ? 'SSL ↑' : 'BSL ↓'} @ ${Number(ls.swept_level).toFixed(prec)} (${ls.rvol}x)`;
          swEl.className = 'ob-val ' + (ls.direction === 'LONG' ? 'bull-txt' : 'bear-txt');
        } else {
          swEl.textContent = 'No recent sweep';
          swEl.className = 'ob-val';
        }
      }
    }

    _populatePricePanel(panel, tfPkg, precision, minMove, fitContent) {
      if (!panel || !tfPkg) return;
      panel.tfData = tfPkg;
      const pFmt = { priceFormat: { type: 'price', precision, minMove } };
      panel.candleSeries.applyOptions(pFmt);
      panel.ema9Series.applyOptions(pFmt);
      panel.ema21Series.applyOptions(pFmt);
      panel.vwapSeries.applyOptions(pFmt);

      const candles = tfPkg.candles || [];
      this._withSyncLock(() => {
        panel.candleSeries.setData(
          candles.map((c) => ({ time: c.time, open: c.open, high: c.high, low: c.low, close: c.close }))
        );
        panel.volumeSeries.setData(
          candles.map((c) => ({
            time: c.time,
            value: c.volume,
            color: c.close >= c.open ? 'rgba(14, 203, 129, 0.35)' : 'rgba(246, 70, 93, 0.35)',
          }))
        );

        const ind = tfPkg.indicators || {};
        panel.ema9Series.setData(ind.ema9 || []);
        panel.ema21Series.setData(ind.ema21 || []);
        panel.vwapSeries.setData(ind.vwap || []);
      });

      const vis = this.toggles.emas;
      panel.ema9Series.applyOptions({ visible: vis });
      panel.ema21Series.applyOptions({ visible: vis });
      panel.vwapSeries.applyOptions({ visible: vis });

      if (fitContent) {
        this._fitPanelRange(panel);
      }
    }

    updateLiveKline(interval, candle) {
      if (!this.initialized) return;
      const panel = this.panels[interval];
      if (!panel || !panel.tfData) return;
      const arr = panel.tfData.candles || [];
      if (arr.length && candle.time < arr[arr.length - 1].time) return;
      try {
        panel.candleSeries.update({
          time: candle.time,
          open: candle.open,
          high: candle.high,
          low: candle.low,
          close: candle.close,
        });
        panel.volumeSeries.update({
          time: candle.time,
          value: candle.volume,
          color: candle.close >= candle.open ? 'rgba(14, 203, 129, 0.35)' : 'rgba(246, 70, 93, 0.35)',
        });
      } catch (_) {
        return;
      }
      if (arr.length && arr[arr.length - 1].time === candle.time) {
        arr[arr.length - 1] = candle;
      } else {
        arr.push(candle);
      }
      // Incrementally update live EMA(9) and EMA(21) on forming bar so lines never freeze!
      const ind = panel.tfData.indicators || {};
      const stepEma = (series, eArr, period) => {
        if (!eArr || !eArr.length) return;
        const k = 2 / (period + 1);
        const lastPt = eArr[eArr.length - 1];
        const prevPt = lastPt.time === candle.time ? (eArr[eArr.length - 2] || lastPt) : lastPt;
        const nextVal = candle.close * k + prevPt.value * (1 - k);
        try {
          series.update({ time: candle.time, value: nextVal });
          if (lastPt.time === candle.time) lastPt.value = nextVal;
          else eArr.push({ time: candle.time, value: nextVal });
        } catch (_) {}
      };
      stepEma(panel.ema9Series, ind.ema9, 9);
      stepEma(panel.ema21Series, ind.ema21, 21);

      // Trim or retire live 3m/5m FVGs as forming wicks fill >= 75% of the gap
      const fvgs = panel.tfData.structure?.fvgs;
      if (Array.isArray(fvgs) && fvgs.length) {
        panel.tfData.structure.fvgs = fvgs.filter((f) => {
          const orig = Number(f._origSize || (f.top - f.bottom) || 1e-9);
          f._origSize = orig;
          if (f.direction === 'BULL') {
            if (candle.low <= f.bottom) return false;
            if (candle.low < f.top) f.top = candle.low;
          } else {
            if (candle.high >= f.top) return false;
            if (candle.high > f.bottom) f.bottom = candle.high;
          }
          return (f.top - f.bottom) >= 0.25 * orig;
        });
      }

      // Step 5m CVD live when viewing pure 5m mode
      if (interval === '5m' && this._cvdBarSec() === 300 && this.cvdPanel?.series) {
        const qv = Number(candle.quote_volume || 0);
        const tb = candle.taker_buy_quote !== undefined && candle.taker_buy_quote !== null ? Number(candle.taker_buy_quote) : qv * 0.5;
        const barDelta = 2.0 * tb - qv;
        const cvdArr = this.cvdPanel.data || [];
        const lastPt = cvdArr.length ? cvdArr[cvdArr.length - 1] : null;
        const prevBase =
          lastPt && lastPt.time === candle.time
            ? (cvdArr.length >= 2 && Math.floor(cvdArr[cvdArr.length - 2].time / 86400) === Math.floor(candle.time / 86400)
                ? cvdArr[cvdArr.length - 2].value
                : 0)
            : (lastPt && Math.floor(lastPt.time / 86400) === Math.floor(candle.time / 86400) ? lastPt.value : 0);
        const nextCvd = prevBase + barDelta;
        this._withSyncLock(() => {
          try {
            this.cvdPanel.series.update({ time: candle.time, value: nextCvd });
            if (lastPt && lastPt.time === candle.time) lastPt.value = nextCvd;
            else cvdArr.push({ time: candle.time, value: nextCvd });
          } catch (_) {}
        });
      }
      if (!this._isPanelVisible(panel)) return;
      const now = performance.now();
      if (now - (panel._lastLiveOverlayMs || 0) >= 320) {
        panel._lastLiveOverlayMs = now;
        this._scheduleRedraw(panel);
      }
    }

    updateLiveMicro(micro) {
      if (!micro) return;
      if (this.snapshot) {
        this.snapshot.orderbook = { ...(this.snapshot.orderbook || {}), ...micro };
      }
      const prec = this.snapshot?.meta?.pricePrecision ?? 4;
      if (micro.best_bid > 0) document.getElementById('sc-best-bid').textContent = Number(micro.best_bid).toFixed(prec);
      if (micro.best_ask > 0) document.getElementById('sc-best-ask').textContent = Number(micro.best_ask).toFixed(prec);

      const sp = Number(micro.spread_pct || 0);
      document.getElementById('sc-spread-pct').textContent = `${sp.toFixed(4)}%`;
      const spBadge = document.getElementById('sc-spread-badge');
      const vBadge = document.getElementById('sc-verdict-badge');
      if (micro.spread_warning) {
        spBadge.textContent = `SPREAD > 0.04% (${sp.toFixed(3)}%)`;
        spBadge.className = 'trap-pill danger';
        if (vBadge) {
          vBadge.textContent = 'SPREAD BLOCKED';
          vBadge.className = 'verdict-pill squeeze';
        }
      } else {
        spBadge.textContent = `SPREAD OK (${sp.toFixed(3)}%)`;
        spBadge.className = 'trap-pill clear';
        const baseV = this._activeVerdict();
        if (vBadge && baseV && baseV.verdict !== 'SPREAD BLOCKED' && vBadge.textContent === 'SPREAD BLOCKED') {
          vBadge.textContent = baseV.verdict;
          vBadge.className =
            'verdict-pill ' + (baseV.verdict.includes('LONG') ? 'long' : baseV.verdict.includes('SHORT') ? 'short' : 'neutral');
        }
      }

      const bidShare = Number(micro.bid_share_pct ?? 50);
      document.getElementById('sc-obi-fill').style.width = `${Math.max(4, Math.min(96, bidShare))}%`;
      document.getElementById('sc-bid-depth').textContent = `Bids ${fmtUsdShort(micro.bid_10_usd)} (${bidShare.toFixed(0)}%)`;
      document.getElementById('sc-ask-depth').textContent = `Asks ${fmtUsdShort(micro.ask_10_usd)} (${(100 - bidShare).toFixed(0)}%)`;
      const obi = Number(micro.obi || 0);
      const obiEl = document.getElementById('sc-obi-state');
      obiEl.textContent = `OBI ${obi >= 0 ? '+' : ''}${obi.toFixed(2)} ${micro.obi_state || ''}`;
      obiEl.className = obi >= 0.2 ? 'bull-txt' : obi <= -0.2 ? 'bear-txt' : 'accent-txt';

      if (micro.cvd_live !== undefined) {
        const cvdEl = document.getElementById('sc-cvd-val');
        cvdEl.textContent = fmtUsdShort(micro.cvd_live);
        cvdEl.className = micro.cvd_live >= 0 ? 'bull-txt' : 'bear-txt';
      }
      if (micro.bar_delta_live !== undefined) {
        const dEl = document.getElementById('sc-bar-delta');
        dEl.textContent = (micro.bar_delta_live >= 0 ? '+' : '') + fmtUsdShort(micro.bar_delta_live);
        dEl.className = micro.bar_delta_live >= 0 ? 'bull-txt' : 'bear-txt';
      }

      if (this._cvdBarSec() === 180 && micro.current_bar_time && this.cvdPanel?.series && micro.cvd_live !== undefined) {
        const cvdArr = this.cvdPanel.data || [];
        const lastCvdT = cvdArr.length ? cvdArr[cvdArr.length - 1].time : 0;
        if (micro.current_bar_time >= lastCvdT) {
          this._withSyncLock(() => {
            this.cvdPanel.series.update({ time: micro.current_bar_time, value: micro.cvd_live });
            if (cvdArr.length && lastCvdT === micro.current_bar_time) {
              cvdArr[cvdArr.length - 1].value = micro.cvd_live;
            } else {
              cvdArr.push({ time: micro.current_bar_time, value: micro.cvd_live });
            }
          });
        }
      }

      const pill = document.getElementById('sc-stream-pill');
      if (pill && micro.is_streaming) {
        const wallEv = micro.wall_event && micro.wall_event !== 'NONE' ? micro.wall_event : '';
        const wBias = micro.whale_tape_bias && micro.whale_tape_bias !== 'BALANCED' ? micro.whale_tape_bias : '';
        if (wallEv) {
          pill.textContent = `🐋 ${wallEv.replace(/_/g, ' ')}`;
          pill.className = 'chip-v mono ' + (wallEv.includes('ASK_WALL_EATEN') ? 'badge-bull' : 'badge-bear');
        } else if (wBias) {
          pill.textContent = wBias === 'WHALE_SWEEPING_ASKS' ? '🐋 WHALE BUY SWEEP' : '🐋 WHALE BID DUMP';
          pill.className = 'chip-v mono ' + (wBias === 'WHALE_SWEEPING_ASKS' ? 'badge-bull' : 'badge-bear');
        } else {
          const fc = micro.frame_counts || {};
          pill.textContent = `LIVE T:${fc.aggTrade || 0} D:${fc.depth10 || 0}`;
          pill.className = 'chip-v badge-bull mono';
        }
      }
    }

    _renderVerdict(v, autoSelect = false) {
      if (!v) return;
      document.getElementById('sc-score').textContent = v.confluence_score;
      const b = document.getElementById('sc-verdict-badge');
      b.textContent = v.verdict;
      b.className =
        'verdict-pill ' +
        (v.verdict.includes('LONG')
          ? 'long'
          : v.verdict.includes('SHORT')
          ? 'short'
          : v.verdict === 'SPREAD BLOCKED'
          ? 'squeeze'
          : 'neutral');

      const whEl = document.getElementById('sc-whale-reversal-banner');
      if (whEl) {
        const wr = v.whale_reversal;
        if (wr && (wr.signal === 'TOP_REVERSAL' || wr.signal === 'BOTTOM_REVERSAL')) {
          const isBot = wr.signal === 'BOTTOM_REVERSAL';
          whEl.className = `whale-rev-banner ${isBot ? 'bottom' : 'top'} mono`;
          whEl.innerHTML = `<strong>🐋 ${wr.badge || (isBot ? 'WHALE BOTTOM' : 'WHALE TOP')} (${wr.score})</strong> <span>${wr.summary || ''}</span>`;
        } else {
          whEl.className = 'whale-rev-banner hidden mono';
          whEl.innerHTML = '';
        }
      }

      document.getElementById('sc-rationale').innerHTML = (v.rationale || []).map((r) => `<li>${r}</li>`).join('');
      if (autoSelect) {
        this.selectedPlay = v.short_score > v.long_score ? 'B' : 'A';
      }
      this.selectPlay(this.selectedPlay, autoSelect);
    }

    selectPlay(key, fillSizer = false) {
      this.selectedPlay = key;
      document.getElementById('sc-tab-a').className = 'play-tab' + (key === 'A' ? ' active-long' : '');
      document.getElementById('sc-tab-b').className = 'play-tab' + (key === 'B' ? ' active-short' : '');

      const v = this._activeVerdict();
      if (!v) return;
      const play = key === 'A' ? v.play_a : v.play_b;
      if (!play) return;

      const stEl = document.getElementById('sc-play-status');
      stEl.textContent = play.status;
      stEl.className = 'v mono ' + (play.valid ? 'bull-txt' : 'bear-txt');
      const probEl = document.getElementById('sc-play-prob');
      if (probEl && play.prediction) {
        const pr = play.prediction;
        const wf = pr.walk_forward || {};
        const wfPart = wf.sample_trades > 0 ? ` • BT ${wf.wins}W-${wf.losses}L` : '';
        probEl.textContent = `Grade ${pr.grade} • ${pr.win_prob_pct}% Win • E[R] ${pr.expected_r >= 0 ? '+' : ''}${pr.expected_r}R${wfPart}`;
      }
      const prec = this.snapshot?.meta?.pricePrecision ?? 4;
      const fmtP = (val) => (Number.isFinite(Number(val)) ? Number(val).toFixed(prec) : '—');
      document.getElementById('sc-play-trigger').textContent = play.trigger;
      document.getElementById('sc-play-entry').textContent = fmtP(play.entry_price);
      document.getElementById('sc-play-sl').textContent = fmtP(play.stop_loss);
      document.getElementById('sc-play-tp1').textContent = fmtP(play.tp1);
      document.getElementById('sc-play-tp2').textContent = fmtP(play.tp2);
      document.getElementById('sc-play-grr').textContent = `1:${play.gross_rr}`;
      document.getElementById('sc-play-nrr').textContent = `1:${play.net_rr}`;

      const liq = play.liquidity || {};
      const mgmt = play.management || {};
      const sLiq = liq.short_liq_above;
      const lLiq = liq.long_liq_below;
      const scShortEl = document.getElementById('sc-liq-short');
      const scLongEl = document.getElementById('sc-liq-long');
      const scDrawEl = document.getElementById('sc-liq-draw');
      const scGuardEl = document.getElementById('sc-sl-guard');
      const scMgmtEl = document.getElementById('sc-mgmt-plan');

      if (scShortEl) {
        const sDist = Number(sLiq?.distance_pct || 0);
        scShortEl.textContent = sLiq ? `${fmtP(sLiq.price)} (${sDist >= 0 ? '+' : ''}${sDist.toFixed(2)}% • ${sLiq.heat}🔥)` : 'Open ↑';
        scShortEl.title = sLiq ? sLiq.label : '';
      }
      if (scLongEl) {
        const lDist = Number(lLiq?.distance_pct || 0);
        scLongEl.textContent = lLiq ? `${fmtP(lLiq.price)} (${lDist >= 0 ? '+' : ''}${lDist.toFixed(2)}% • ${lLiq.heat}🔥)` : 'Clear ↓';
        scLongEl.title = lLiq ? lLiq.label : '';
      }
      if (scDrawEl) {
        const ld = liq.liquidity_draw || 'BALANCED_LIQ_RANGE';
        scDrawEl.textContent =
          ld === 'SHORT_LIQ_MAGNET_UP' ? 'MAGNET ↑ SHORT LIQ' : ld === 'LONG_LIQ_MAGNET_DOWN' ? 'MAGNET ↓ LONG LIQ' : '2-SIDED';
        scDrawEl.className =
          'liq-draw-pill ' + (ld === 'SHORT_LIQ_MAGNET_UP' ? 'UP' : ld === 'LONG_LIQ_MAGNET_DOWN' ? 'DOWN' : 'RANGE');
      }
      if (scGuardEl) scGuardEl.textContent = liq.sl_guard || 'Micro ATR Guard';
      if (scMgmtEl) {
        scMgmtEl.textContent = mgmt.be_lock_price
          ? `BE Lock @ ${mgmt.be_lock_price} • ${mgmt.tp1_plan || ''} • ${mgmt.time_stop_label || ''}`
          : 'Scale 50% TP1 -> SL to BE+Fees -> Ride 50% to Liq Magnet';
      }

      this._refreshMarkersAndPlayLines();
      if (this.isActive) this.redrawAll();

      if (fillSizer) {
        document.getElementById('sc-entry').value = fmtP(play.entry_price);
        document.getElementById('sc-sl').value = fmtP(play.stop_loss);
        document.getElementById('sc-tp').value = fmtP(play.tp2);
        this.recalculateSizer();
      }
    }

    recalculateSizer() {
      const equity = parseFloat(document.getElementById('sc-equity')?.value || '1000');
      const riskPct = parseFloat(document.getElementById('sc-risk-pct')?.value || '0.5');
      const entry = parseFloat(document.getElementById('sc-entry')?.value || '0');
      const sl = parseFloat(document.getElementById('sc-sl')?.value || '0');
      const tp = parseFloat(document.getElementById('sc-tp')?.value || '0');
      const feeMode = document.getElementById('sc-fee-mode')?.value || 'MAKER_TAKER';
      const bnb = !!document.getElementById('sc-bnb-discount')?.checked;

      if (equity <= 0 || entry <= 0 || sl <= 0 || entry === sl) return;

      const side = entry > sl ? 'LONG' : 'SHORT';
      const sideEl = document.getElementById('sc-calc-side');
      sideEl.textContent = side;
      sideEl.className = 'side-tag ' + (side === 'LONG' ? 'bull' : 'bear');

      const [eMode, xMode] = feeMode.split('_');
      let eFee = eMode === 'MAKER' ? 0.02 : 0.05;
      let xFee = xMode === 'MAKER' ? 0.02 : 0.05;
      if (bnb) {
        eFee *= 0.9;
        xFee *= 0.9;
      }
      const rtFeePct = eFee + xFee;
      const feePerCoin = entry * (rtFeePct / 100.0);
      const stopDist = Math.abs(entry - sl);
      const effLossPerCoin = stopDist + feePerCoin;

      const targetRisk = equity * (Math.max(riskPct, 0.05) / 100.0);
      const atrPct =
        (this.activeTf === '5m' ? this.snapshot?.tf_5m?.summary?.atr_pct : this.snapshot?.tf_3m?.summary?.atr_pct) ??
        this.snapshot?.tf_3m?.summary?.atr_pct ??
        0.4;
      const spreadPct = this.snapshot?.orderbook?.spread_pct ?? 0.01;
      const lev = spreadPct > 0.04 || atrPct > 1.2 ? 2 : atrPct > 0.7 ? 3 : 5;

      let rawQty = targetRisk / effLossPerCoin;
      const maxNotional = equity * 0.95 * lev;
      if (rawQty * entry > maxNotional) rawQty = maxNotional / entry;

      const step = this.snapshot?.meta?.stepSize || 0.001;
      const qPrec = this.snapshot?.meta?.quantityPrecision ?? 3;
      const minQty = Number(this.snapshot?.meta?.minQty || 0);
      const minNotional = Number(this.snapshot?.meta?.minNotional || 0);
      const qty = step > 0 ? Math.floor((rawQty + 1e-12) / step) * step : rawQty;
      const notional = qty * entry;
      const belowMin = (minQty > 0 && qty + 1e-12 < minQty) || (minNotional > 0 && notional + 1e-9 < minNotional);
      const rtFeeUsd = notional * (rtFeePct / 100.0);
      const netRiskUsd = qty * stopDist + rtFeeUsd;
      const dragPct = (rtFeeUsd / Math.max(netRiskUsd, 1e-9)) * 100.0;

      let netRrText = '—';
      if (tp > 0) {
        const tpDist = side === 'LONG' ? tp - entry : entry - tp;
        if (tpDist > 0) {
          const netWinPerCoin = Math.max(0, tpDist - feePerCoin);
          const netRr = netWinPerCoin / effLossPerCoin;
          netRrText = `1:${netRr.toFixed(2)}`;
        }
      }

      const qtyResEl = document.getElementById('sc-res-qty');
      qtyResEl.textContent = `${qty.toFixed(qPrec)} coins` + (belowMin ? ' (Below Min!)' : '');
      qtyResEl.className = 'mono' + (belowMin ? ' bear-txt' : '');
      document.getElementById('sc-res-notional').textContent = `$${notional.toFixed(2)} (${lev}x)`;
      document.getElementById('sc-res-fees').textContent = `$${rtFeeUsd.toFixed(2)} (${dragPct.toFixed(0)}% of 1R)`;
      document.getElementById('sc-res-netrisk').textContent = `$${netRiskUsd.toFixed(2)}`;
      document.getElementById('sc-res-be').textContent = `${rtFeePct.toFixed(3)}%`;
      document.getElementById('sc-res-netrr').textContent = netRrText;
    }

    setPinnedSignal(sig) {
      this.pinnedSignal = sig || null;
      this._refreshMarkersAndPlayLines();
    }

    _refreshMarkersAndPlayLines() {
      if (!this.snapshot) return;
      for (const panel of Object.values(this.panels)) {
        if (!panel.tfData) continue;
        if (this.toggles.smc) {
          const byKey = new Map();
          const sweeps = (panel.tfData.structure?.sweeps || []).slice(-4);
          for (const s of sweeps) {
            byKey.set(`${s.time}_SWP_${s.direction}`, {
              time: s.time,
              position: s.direction === 'LONG' ? 'belowBar' : 'aboveBar',
              color: s.direction === 'LONG' ? '#0ecb81' : '#f6465d',
              shape: s.direction === 'LONG' ? 'arrowUp' : 'arrowDown',
              text: s.direction === 'LONG' ? 'SWP↑' : 'SWP↓',
            });
          }
          const whEvents = (panel.tfData.structure?.whale_reversals?.events || []).slice(-4);
          for (const ev of whEvents) {
            const isBot = ev.signal === 'BOTTOM_REVERSAL';
            byKey.set(`${ev.time}_WH_${ev.signal}`, {
              time: ev.time,
              position: isBot ? 'belowBar' : 'aboveBar',
              color: isBot ? '#00f5d4' : '#ff4081',
              shape: isBot ? 'arrowUp' : 'arrowDown',
              text: ev.marker_text || (isBot ? 'SPRING' : 'UTAD'),
            });
          }
          panel.candleSeries.setMarkers(Array.from(byKey.values()).sort((a, b) => a.time - b.time));
        } else {
          panel.candleSeries.setMarkers([]);
        }

        for (const pl of panel.priceLines) panel.candleSeries.removePriceLine(pl);
        panel.priceLines = [];

        const panelVerdict =
          panel.tf === '5m' && this.snapshot.verdict_5m
            ? this.snapshot.verdict_5m
            : this.snapshot.verdict_3m || this.snapshot.verdict;
        if (this.toggles.plays && panelVerdict) {
          const pinned = this.pinnedSignal && this.pinnedSignal.symbol === this.snapshot.symbol ? this.pinnedSignal : null;
          const play = pinned || (this.selectedPlay === 'A' ? panelVerdict.play_a : panelVerdict.play_b);
          if (play) {
            const entryPx = Number(play.entry_price || 0);
            const e1Px = Number(play.entry_ladder?.e1_price || 0);
            const e2Px = Number(play.entry_ladder?.e2_price || 0);
            const e2Weight = Number(play.entry_ladder?.e2_weight ?? (pinned ? 0.4 : 0));
            const hasDeepE2 = e2Weight > 0.01 && e2Px > 0 && Math.abs(e2Px - entryPx) > 1e-12;
            const hasLegacyE1 = !hasDeepE2 && Number(play.entry_ladder?.e1_weight ?? 1) < 0.99 && e1Px > 0 && Math.abs(e1Px - entryPx) > 1e-12;
            const slPx = Number(play.active_stop_loss || play.stop_loss || 0);
            const slLbl =
              pinned && play.ratchet_stage === 'LOCKED_TP1'
                ? '🔒 RATCHET SL'
                : pinned && play.lifecycle === 'TP1_LOCKED'
                ? '🔒 BE SL'
                : 'TIGHT SL';
            const defs = [];
            if (hasDeepE2) {
              defs.push({ price: entryPx, color: '#00d2ff', title: `SCALP E1 (60%)`, style: LightweightCharts.LineStyle.Solid });
              defs.push({ price: e2Px, color: '#38bdf8', title: 'E2 (40% Deep)', style: LightweightCharts.LineStyle.Dotted });
            } else if (hasLegacyE1) {
              defs.push({ price: e1Px, color: '#38bdf8', title: 'E1 (40%)', style: LightweightCharts.LineStyle.Dotted });
              defs.push({ price: entryPx, color: '#00d2ff', title: 'E2 (60%)', style: LightweightCharts.LineStyle.Solid });
            } else {
              defs.push({ price: entryPx, color: '#00d2ff', title: `SCALP ${this.selectedPlay} IN`, style: LightweightCharts.LineStyle.Solid });
            }
            defs.push(
              { price: slPx, color: '#f6465d', title: slLbl, style: LightweightCharts.LineStyle.Dashed },
              { price: Number(play.tp1 || 0), color: '#0ecb81', title: 'TP1', style: LightweightCharts.LineStyle.Dotted },
              { price: Number(play.tp2 || 0), color: '#00e676', title: 'TP2', style: LightweightCharts.LineStyle.Dashed }
            );
            if (pinned && play.runner_enabled && Number(play.tp3 || 0) > 0) {
              defs.push({ price: Number(play.tp3), color: '#a855f7', title: '🚀 TP3 RUNNER (25%)', style: LightweightCharts.LineStyle.Dotted });
            }
            for (const l of defs) {
              if (l.price > 0) {
                panel.priceLines.push(
                  panel.candleSeries.createPriceLine({
                    price: l.price,
                    color: l.color,
                    lineWidth: 1,
                    lineStyle: l.style,
                    axisLabelVisible: true,
                    title: l.title,
                  })
                );
              }
            }
          }
        }
      }
    }

    redrawAll() {
      for (const panel of Object.values(this.panels)) {
        this._scheduleRedraw(panel);
      }
    }

    _drawOverlay(panel) {
      const canvas = panel.canvas;
      if (!canvas || !panel.tfData || !this.snapshot) return;
      const ctx = canvas.getContext('2d');
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.width / dpr;
      const height = canvas.height / dpr;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const axisRightW = Math.max(64, Number(panel.chart.priceScale('right')?.width?.() || 64));
      const axisBotH = Math.max(24, Number(panel.chart.timeScale()?.height?.() || 24));
      const plotW = Math.max(0, width - axisRightW);
      const plotH = Math.max(0, height - axisBotH);
      ctx.beginPath();
      ctx.rect(0, 0, plotW, plotH);
      ctx.clip();

      const series = panel.candleSeries;
      const timeScale = panel.chart.timeScale();
      const prec = this.snapshot.meta?.pricePrecision ?? 4;
      const renderer = window.PerpPulseSmcVpRenderer;
      const usedYs = [];

      // 0. Micro Session Volume Profile (POC, VAH/VAL, Buy/Sell Bins)
      if (this.toggles.vp && renderer && panel.tfData.structure?.volume_profile) {
        renderer.drawVolumeProfile(ctx, series, timeScale, panel.tfData.structure.volume_profile, plotW, plotH, prec);
      }

      // 1. Silent 15m / 1H / 4H Guardrail Zones
      if (this.toggles.zones && this.snapshot.guardrails?.projected_zones) {
        for (const z of this.snapshot.guardrails.projected_zones) {
          const yTop = series.priceToCoordinate(z.top);
          const yBot = series.priceToCoordinate(z.bottom);
          if (yTop === null || yBot === null) continue;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(Math.abs(yBot - yTop), 3);
          if (y1 > plotH || y1 + h < 0) continue;

          const isSup = z.role === 'SUPPORT';
          const isAct = z.role === 'ACTIVE_ZONE';
          ctx.fillStyle = isAct ? 'rgba(240,185,11,0.13)' : isSup ? 'rgba(14,203,129,0.10)' : 'rgba(246,70,93,0.10)';
          ctx.strokeStyle = isAct ? 'rgba(240,185,11,0.45)' : isSup ? 'rgba(14,203,129,0.38)' : 'rgba(246,70,93,0.38)';
          ctx.fillRect(0, y1, plotW, h);
          ctx.strokeRect(0, y1, plotW, h);

          let ly = Math.max(11, y1 + 10);
          while (usedYs.some((u) => Math.abs(u - ly) < 11)) ly += 11;
          if (ly < plotH - 4) {
            usedYs.push(ly);
            ctx.font = '600 9.5px JetBrains Mono, monospace';
            ctx.fillStyle = isAct ? '#f0b90b' : isSup ? '#0ecb81' : '#f6465d';
            ctx.fillText(z.label, 6, ly);
          }
        }
      }

      // 2. Micro FVGs
      if (this.toggles.fvg && panel.tfData.structure?.fvgs) {
        for (const fvg of panel.tfData.structure.fvgs) {
          const yTop = series.priceToCoordinate(fvg.top);
          const yBot = series.priceToCoordinate(fvg.bottom);
          if (yTop === null || yBot === null) continue;
          const xStart = timeScale.timeToCoordinate(fvg.start_time);
          const x1 = xStart !== null ? Math.max(0, xStart) : plotW * 0.5;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(Math.abs(yBot - yTop), 2);

          const isBull = fvg.direction === 'BULL';
          ctx.fillStyle = isBull ? 'rgba(0,210,255,0.13)' : 'rgba(255,152,0,0.13)';
          ctx.strokeStyle = isBull ? 'rgba(0,210,255,0.4)' : 'rgba(255,152,0,0.4)';
          ctx.fillRect(x1, y1, Math.max(0, plotW - x1), h);
          ctx.strokeRect(x1, y1, Math.max(0, plotW - x1), h);
        }
      }

      // 2b. Micro Order Blocks & Breakers
      if (this.toggles.ob && renderer && panel.tfData.structure?.order_blocks) {
        renderer.drawOrderBlocks(ctx, series, timeScale, panel.tfData.structure.order_blocks, plotW, plotH);
      }

      // 3. Micro Liquidity Sweep Rays + Whale Reversal Highlights + BOS / CHoCH
      if (this.toggles.smc && renderer && panel.tfData.structure?.sweeps) {
        renderer.drawLiquiditySweeps(ctx, series, timeScale, panel.tfData.structure.sweeps, plotW, plotH);
      }
      if (this.toggles.smc && renderer && panel.tfData.structure?.whale_reversals) {
        renderer.drawWhaleReversals(ctx, series, timeScale, panel.tfData.structure.whale_reversals, plotW, plotH);
      }
      if (this.toggles.liq && renderer?.drawWhaleWalls && this.snapshot?.orderbook) {
        renderer.drawWhaleWalls(ctx, series, this.snapshot.orderbook, plotW, plotH, this.snapshot?.meta?.pricePrecision ?? 4);
      }
      if (this.toggles.smc && panel.tfData.structure?.bos_choch) {
        for (const ev of panel.tfData.structure.bos_choch) {
          const y = series.priceToCoordinate(ev.price);
          const x1 = timeScale.timeToCoordinate(ev.from_time);
          const x2 = timeScale.timeToCoordinate(ev.to_time);
          if (y === null || x2 === null) continue;
          const sx = x1 !== null ? Math.max(0, x1) : Math.max(0, x2 - 40);
          const ex = Math.min(plotW, x2);
          if (ex <= sx) continue;
          ctx.save();
          ctx.strokeStyle = ev.direction === 'BULL' ? '#0ecb81' : '#f6465d';
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, y);
          ctx.lineTo(ex, y);
          ctx.stroke();
          ctx.restore();
        }
      }

      // 4. Micro Whale Short & Long Liquidity Pools (EQH/EQL + 100x/50x Scalp Liq Pockets)
      const liqMap = panel.tfData.structure?.liquidity_map;
      if (this.toggles.liq && liqMap) {
        const rightYs = [];
        const renderPools = (pools, isShort) => {
          for (const p of (pools || []).slice(0, 3)) {
            const yMid = series.priceToCoordinate(p.price);
            if (yMid === null || yMid < 4 || yMid > plotH - 4) continue;
            const xStart = p.start_time ? timeScale.timeToCoordinate(p.start_time) : null;
            const sx = xStart !== null ? Math.max(plotW * 0.22, xStart) : plotW * 0.35;

            ctx.save();
            ctx.strokeStyle = isShort ? 'rgba(255, 105, 180, 0.85)' : 'rgba(0, 245, 212, 0.85)';
            ctx.lineWidth = p.heat >= 78 ? 1.4 : 1.0;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(sx, yMid);
            ctx.lineTo(plotW, yMid);
            ctx.stroke();

            let ry = Math.max(10, Math.min(plotH - 5, yMid - 3));
            while (rightYs.some((uy) => Math.abs(uy - ry) < 11)) {
              ry += isShort ? -11 : 11;
            }
            if (ry >= 9 && ry <= plotH - 4) {
              rightYs.push(ry);
              const txt = `${isShort ? 'BSL ↑' : 'SSL ↓'} ${p.leverage_tag} (${p.heat}🔥)`;
              ctx.font = '700 8.5px JetBrains Mono, monospace';
              const tw = ctx.measureText(txt).width;
              const bx = Math.max(6, plotW - tw - 8);
              ctx.fillStyle = 'rgba(13, 17, 24, 0.84)';
              ctx.fillRect(bx - 2, ry - 8, tw + 4, 10);
              ctx.fillStyle = isShort ? '#ff79c6' : '#00f5d4';
              ctx.fillText(txt, bx, ry);
            }
            ctx.restore();
          }
        };
        renderPools(liqMap.short_liq_pools, true);
        renderPools(liqMap.long_liq_pools, false);
      }

      ctx.restore();
    }

    // -----------------------------------------------------------------------
    // Stale-Trade & 3-Loss Tilt Guard Persistence & Timer
    // -----------------------------------------------------------------------
    _loadGuardState() {
      try {
        const raw = localStorage.getItem('perppulse_scalp_guard');
        if (raw) {
          const st = JSON.parse(raw);
          this.wins = st.wins || 0;
          this.losses = st.losses || 0;
          this.consecutiveLosses = st.consecutiveLosses || 0;
          this.cooldownUntilMs = st.cooldownUntilMs || 0;
        }
      } catch (_) {}
    }

    _saveGuardState() {
      try {
        localStorage.setItem(
          'perppulse_scalp_guard',
          JSON.stringify({
            wins: this.wins,
            losses: this.losses,
            consecutiveLosses: this.consecutiveLosses,
            cooldownUntilMs: this.cooldownUntilMs,
          })
        );
      } catch (_) {}
    }

    _recordOutcome(kind) {
      if (kind === 'WIN') {
        this.wins += 1;
        this.consecutiveLosses = 0;
      } else if (kind === 'LOSS') {
        this.losses += 1;
        this.consecutiveLosses += 1;
        if (this.consecutiveLosses >= 3) {
          this.cooldownUntilMs = Date.now() + 15 * 60 * 1000;
        }
      } else {
        // Scratch resets hold timer without altering loss streak
      }
      this.holdStartMs = null;
      const startBtn = document.getElementById('btn-sc-timer-start');
      if (startBtn) startBtn.textContent = '▶ Start Timer';
      this._saveGuardState();
      this._renderGuardStats();
    }

    _renderGuardStats() {
      const wl = document.getElementById('sc-wl-record');
      if (wl) wl.textContent = `${this.wins}W - ${this.losses}L`;
      const st = document.getElementById('sc-streak');
      if (st) {
        st.textContent = `${this.consecutiveLosses}/3`;
        st.className = this.consecutiveLosses >= 2 ? 'bear-txt' : '';
      }
      this._updateTimerDisplay();
    }

    _startGuardClock() {
      setInterval(() => this._updateTimerDisplay(), 1000);
    }

    _updateTimerDisplay() {
      const now = Date.now();
      const badge = document.getElementById('sc-guard-status');
      const lockout = document.getElementById('sc-tilt-lockout');

      // 3-Loss Cooldown check
      if (this.cooldownUntilMs > now) {
        const remSec = Math.ceil((this.cooldownUntilMs - now) / 1000);
        const m = String(Math.floor(remSec / 60)).padStart(2, '0');
        const s = String(remSec % 60).padStart(2, '0');
        lockout?.classList.remove('hidden');
        document.getElementById('sc-cooldown-timer').textContent = `${m}:${s}`;
        if (badge) {
          badge.textContent = '3-LOSS COOLDOWN';
          badge.className = 'trap-pill danger';
        }
        return;
      } else {
        lockout?.classList.add('hidden');
      }

      // Active Scalp Hold Timer (Stale > 15m)
      const timerEl = document.getElementById('sc-hold-timer');
      if (!this.holdStartMs) {
        if (timerEl) {
          timerEl.textContent = '00:00';
          timerEl.className = 'mono';
        }
        if (badge) {
          badge.textContent = 'DISCIPLINE OK';
          badge.className = 'trap-pill clear';
        }
        return;
      }

      const elapsedSec = Math.floor((now - this.holdStartMs) / 1000);
      const em = String(Math.floor(elapsedSec / 60)).padStart(2, '0');
      const es = String(elapsedSec % 60).padStart(2, '0');
      if (timerEl) timerEl.textContent = `${em}:${es}`;

      if (elapsedSec >= 15 * 60) {
        if (timerEl) timerEl.className = 'mono bear-txt';
        if (badge) {
          badge.textContent = 'STALE SCALP (>15m)';
          badge.className = 'trap-pill danger';
        }
      } else if (elapsedSec >= 10 * 60) {
        if (timerEl) timerEl.className = 'mono accent-txt';
        if (badge) {
          badge.textContent = 'AGING HOLD (>10m)';
          badge.className = 'trap-pill warning';
        }
      } else {
        if (timerEl) timerEl.className = 'mono bull-txt';
        if (badge) {
          badge.textContent = 'IN SCALP';
          badge.className = 'trap-pill info';
        }
      }
    }
  }

  window.PerpPulseScalpTab = new ScalpTabController();
})();
