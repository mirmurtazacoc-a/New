/**
 * Complete Binance Spot Trading Cockpit Controller (frontend/js/spot_page.js)
 * Dual Synced 1H + 4H Spot Charts, 3-Tranche DCA Overlays, 1x Spot Fee Sizer, Paper Spot Bags & Scanner.
 */
(function () {
  function fmtUsd(val) {
    const n = Number(val || 0);
    if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `$${(n / 1e3).toFixed(1).replace(/\.0$/, '')}K`;
    return `$${n.toFixed(2)}`;
  }

  class SpotTradingCockpit {
    constructor() {
      this.activeSymbol = 'BTCUSDT';
      this.watchlist = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'SUIUSDT', 'LINKUSDT', 'AVAXUSDT'];
      this.snapshot = null;
      this.overview = null;
      this.filter = 'ALL';
      this.minVol = 5000000;
      this.activeTf = '1h';
      this.splitMode = false;
      this.toggles = { vp: true, ob: true, dca: true, zones: true, mas: true, fvg: true };
      this.panels = {};
      this._syncing = false;
    }

    async boot() {
      const params = new URLSearchParams(window.location.search);
      const qSym = (params.get('symbol') || '').trim().toUpperCase();
      if (qSym) this.activeSymbol = qSym.endsWith('USDT') ? qSym : `${qSym}USDT`;

      this.panels['1h'] = this._createChartPanel('1h', 'sp-chart-1h', 'sp-overlay-1h', 'sp-stage-1h');
      this.panels['4h'] = this._createChartPanel('4h', 'sp-chart-4h', 'sp-overlay-4h', 'sp-stage-4h');
      this._wireCrosshairSync();
      this._bindControls();
      this._renderWatchlist();

      await Promise.all([this.loadOverview(), this.switchSymbol(this.activeSymbol)]);
      setInterval(() => this.loadOverview(), 15000);
      setInterval(() => this.switchSymbol(this.activeSymbol, false), 20000);
    }

    _createChartPanel(tf, containerId, canvasId, stageId) {
      const stage = document.getElementById(stageId);
      const container = document.getElementById(containerId);
      const canvas = document.getElementById(canvasId);

      const chart = LightweightCharts.createChart(container, {
        autoSize: true,
        layout: {
          background: { type: 'solid', color: '#131720' },
          textColor: '#848e9c',
          fontSize: 11,
          fontFamily: 'JetBrains Mono, monospace',
        },
        grid: {
          vertLines: { color: 'rgba(38, 46, 61, 0.45)' },
          horzLines: { color: 'rgba(38, 46, 61, 0.45)' },
        },
        crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
        rightPriceScale: { borderColor: '#262e3d', scaleMargins: { top: 0.08, bottom: 0.20 } },
        timeScale: { borderColor: '#262e3d', timeVisible: true, secondsVisible: false, rightOffset: 8 },
      });

      const candleSeries = chart.addCandlestickSeries({
        upColor: '#0ecb81',
        downColor: '#f6465d',
        borderUpColor: '#0ecb81',
        borderDownColor: '#f6465d',
        wickUpColor: '#0ecb81',
        wickDownColor: '#f6465d',
      });

      const volumeSeries = chart.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: '' });
      volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.83, bottom: 0 } });

      const ma7Series = chart.addLineSeries({ color: '#f0b90b', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
      const ma25Series = chart.addLineSeries({ color: '#e040fb', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
      const ma99Series = chart.addLineSeries({ color: '#536dfe', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
      const vwapSeries = chart.addLineSeries({
        color: '#00d2ff',
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
      });

      const panel = { tf, stage, container, canvas, chart, candleSeries, volumeSeries, ma7Series, ma25Series, ma99Series, vwapSeries, priceLines: [], tfData: null };
      const redraw = () => requestAnimationFrame(() => this._drawOverlay(panel));
      chart.timeScale().subscribeVisibleLogicalRangeChange(redraw);
      chart.timeScale().subscribeVisibleTimeRangeChange(redraw);

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const { width, height } = entry.contentRect;
          if (width > 0 && height > 0) {
            const dpr = window.devicePixelRatio || 1;
            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
            canvas.style.width = `${width}px`;
            canvas.style.height = `${height}px`;
            this._drawOverlay(panel);
          }
        }
      });
      ro.observe(stage);
      return panel;
    }

    _wireCrosshairSync() {
      const p1 = this.panels['1h'];
      const p4 = this.panels['4h'];
      p1.chart.subscribeCrosshairMove((param) => {
        if (this._syncing) return;
        this._syncing = true;
        try {
          if (param && param.time) {
            p4.chart.setCrosshairPosition(0, Math.floor(param.time / 14400) * 14400, p4.candleSeries);
          } else {
            p4.chart.clearCrosshairPosition();
          }
        } catch (_) {}
        this._syncing = false;
      });
    }

    _bindControls() {
      const input = document.getElementById('spot-symbol-input');
      const dd = document.getElementById('spot-symbol-dropdown');
      input?.addEventListener('focus', () => {
        input.select();
        this._renderDropdown(input.value);
      });
      input?.addEventListener('input', () => this._renderDropdown(input.value));
      input?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          let q = input.value.trim().toUpperCase();
          if (q && !q.endsWith('USDT')) q += 'USDT';
          dd?.classList.add('hidden');
          if (q) this.switchSymbol(q, true);
        } else if (e.key === 'Escape') {
          dd?.classList.add('hidden');
        }
      });
      document.addEventListener('click', (e) => {
        if (!e.target.closest('.symbol-search-box')) dd?.classList.add('hidden');
      });

      const togMap = {
        'sp-tog-vp': 'vp',
        'sp-tog-ob': 'ob',
        'sp-tog-dca': 'dca',
        'sp-tog-zones': 'zones',
        'sp-tog-mas': 'mas',
        'sp-tog-fvg': 'fvg',
      };
      for (const [id, key] of Object.entries(togMap)) {
        document.getElementById(id)?.addEventListener('change', (e) => {
          this.toggles[key] = e.target.checked;
          if (key === 'mas') {
            for (const p of Object.values(this.panels)) {
              p.ma7Series.applyOptions({ visible: e.target.checked });
              p.ma25Series.applyOptions({ visible: e.target.checked });
              p.ma99Series.applyOptions({ visible: e.target.checked });
              p.vwapSeries.applyOptions({ visible: e.target.checked });
            }
          }
          this._refreshDcaLines();
          for (const p of Object.values(this.panels)) this._drawOverlay(p);
        });
      }

      const applySpotTf = (tf, split = null) => {
        if (tf) this.activeTf = tf;
        if (split !== null) this.splitMode = !!split;
        document.getElementById('sp-tab-1h')?.classList.toggle('active', !this.splitMode && this.activeTf === '1h');
        document.getElementById('sp-tab-4h')?.classList.toggle('active', !this.splitMode && this.activeTf === '4h');
        const c1 = document.getElementById('sp-card-1h');
        const c4 = document.getElementById('sp-card-4h');
        c1?.classList.toggle('hidden', !(this.splitMode || this.activeTf === '1h'));
        c4?.classList.toggle('hidden', !(this.splitMode || this.activeTf === '4h'));
        c1?.classList.toggle('single-full-chart', !this.splitMode);
        c4?.classList.toggle('single-full-chart', !this.splitMode);
        const spChk = document.getElementById('sp-tog-split');
        if (spChk) spChk.checked = this.splitMode;
        requestAnimationFrame(() => {
          for (const p of Object.values(this.panels)) {
            const rect = p.stage?.getBoundingClientRect();
            if (rect && rect.width > 0 && rect.height > 0) {
              p.chart.applyOptions({ width: rect.width, height: rect.height });
              const dpr = window.devicePixelRatio || 1;
              p.canvas.width = Math.floor(rect.width * dpr);
              p.canvas.height = Math.floor(rect.height * dpr);
              p.canvas.style.width = rect.width + 'px';
              p.canvas.style.height = rect.height + 'px';
              p.chart.timeScale().fitContent();
              this._drawOverlay(p);
            }
          }
        });
      };
      document.getElementById('sp-tab-1h')?.addEventListener('click', () => applySpotTf('1h', false));
      document.getElementById('sp-tab-4h')?.addEventListener('click', () => applySpotTf('4h', false));
      document.getElementById('sp-tog-split')?.addEventListener('change', (e) => applySpotTf(null, e.target.checked));

      for (const id of ['sp-calc-port', 'sp-calc-alloc', 'sp-calc-entry', 'sp-calc-sl', 'sp-bnb-disc']) {
        document.getElementById(id)?.addEventListener('input', () => this.recalcAllocation());
        document.getElementById(id)?.addEventListener('change', () => this.recalcAllocation());
      }

      document.getElementById('btn-sp-fill-plan')?.addEventListener('click', () => {
        if (!this.snapshot?.plan) return;
        document.getElementById('sp-calc-entry').value = this.snapshot.plan.avg_entry;
        document.getElementById('sp-calc-sl').value = this.snapshot.plan.stop_loss;
        this.recalcAllocation();
      });

      document.getElementById('btn-sp-buy-paper')?.addEventListener('click', () => this.executePaperBuy());
      document.getElementById('btn-sp-reset-wallet')?.addEventListener('click', () => this.resetPaperWallet());

      document.querySelectorAll('#sp-scanner-tabs .r-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#sp-scanner-tabs .r-tab').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.spf || 'ALL';
          this.renderScanner();
        });
      });

      document.getElementById('sp-minvol-sel')?.addEventListener('change', (e) => {
        this.minVol = Number(e.target.value || 5000000);
        this.loadOverview();
      });
      document.getElementById('btn-sp-refresh-scan')?.addEventListener('click', () => this.loadOverview());

      const colBtn = document.getElementById('btn-sp-collapse');
      const drawer = document.getElementById('spot-scanner-drawer');
      colBtn?.addEventListener('click', () => {
        drawer.classList.toggle('collapsed');
        colBtn.textContent = drawer.classList.contains('collapsed') ? '▴' : '▾';
      });
    }

    _renderWatchlist() {
      const wrap = document.getElementById('spot-quick-watchlist');
      if (!wrap) return;
      wrap.innerHTML = this.watchlist
        .map((s) => `<button class="qw-pill ${s === this.activeSymbol ? 'active' : ''}" data-sym="${s}">${s.replace('USDT', '')}</button>`)
        .join('');
      wrap.querySelectorAll('.qw-pill').forEach((b) => b.addEventListener('click', () => this.switchSymbol(b.dataset.sym, true)));
    }

    _renderDropdown(query) {
      const dd = document.getElementById('spot-symbol-dropdown');
      if (!dd || !this.overview?.rows) return;
      const q = (query || '').trim().toUpperCase();
      const matches = this.overview.rows.filter((r) => !q || r.symbol.includes(q)).slice(0, 25);
      if (!matches.length) {
        dd.classList.add('hidden');
        return;
      }
      dd.innerHTML = matches
        .map((r) => `<div class="sym-opt" data-sym="${r.symbol}"><span>${r.symbol}</span><span class="muted">SPOT</span></div>`)
        .join('');
      dd.classList.remove('hidden');
      dd.querySelectorAll('.sym-opt').forEach((el) => {
        el.addEventListener('click', () => {
          dd.classList.add('hidden');
          this.switchSymbol(el.dataset.sym, true);
        });
      });
    }

    async loadOverview() {
      try {
        const res = await fetch(`/api/spot/overview?min_vol=${this.minVol}`);
        const data = await res.json();
        if (!res.ok || data.error) return;
        this.overview = data;
        const s = data.summary || {};
        document.getElementById('sp-market-summary-pill').textContent =
          `Spot USDT Pairs: ${s.total_spot_pairs || 0} (${s.liquid_pairs || 0} Liquid) • Whale Accum: ${s.whale_accum_count || 0} • Updated ${new Date().toLocaleTimeString()}`;

        document.getElementById('sp-cnt-all').textContent = (data.rows || []).length;
        document.getElementById('sp-cnt-dip').textContent = s.dip_buy_count ?? 0;
        document.getElementById('sp-cnt-brk').textContent = s.breakout_count ?? 0;
        document.getElementById('sp-cnt-pb').textContent = s.pullback_count ?? 0;
        document.getElementById('sp-cnt-wh').textContent = s.whale_accum_count ?? 0;
        document.getElementById('sp-cnt-tp').textContent = s.take_profit_count ?? 0;

        this.renderScanner();
        if (data.portfolio) this.renderPortfolio(data.portfolio);
      } catch (err) {
        console.error('Spot overview error:', err);
      }
    }

    async switchSymbol(symbol, fitCharts = true) {
      const sym = symbol.toUpperCase();
      this.activeSymbol = sym;
      const inp = document.getElementById('spot-symbol-input');
      if (inp && document.activeElement !== inp) inp.value = sym;
      this._renderWatchlist();

      try {
        const res = await fetch(`/api/spot/snapshot?symbol=${encodeURIComponent(sym)}`);
        const data = await res.json();
        if (!res.ok || data.error) {
          this._toast(`Spot Error: ${data.error || 'Could not load pair'}`);
          return;
        }
        this.snapshot = data;
        this._renderSnapshot(data, fitCharts);
        this.renderScanner();
      } catch (err) {
        console.error('Spot snapshot failed:', err);
      }
    }

    _renderSnapshot(snap, fitCharts) {
      const prec = snap.meta?.pricePrecision ?? 4;
      const minMove = snap.meta?.tickSize ?? 0.0001;
      const t = snap.ticker || {};
      const intel = snap.spot_intel || {};
      const m = snap.macro || {};
      const ob = snap.orderbook || {};
      const plan = snap.plan || {};

      const px = Number(t.last_price || 0);
      const chg = Number(t.change_24h_pct || 0);
      const lastEl = document.getElementById('sp-last-price');
      lastEl.textContent = px.toFixed(prec);
      lastEl.className = 'metric-val mono ' + (chg >= 0 ? 'bull-txt' : 'bear-txt');

      const chgEl = document.getElementById('sp-24h-chg');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = 'metric-sub mono ' + (chg >= 0 ? 'bull-txt' : 'bear-txt');

      document.getElementById('sp-high').textContent = Number(t.high_24h || 0).toFixed(prec);
      document.getElementById('sp-low').textContent = Number(t.low_24h || 0).toFixed(prec);
      document.getElementById('sp-vwap').textContent = Number(t.vwap_24h || 0).toFixed(prec);
      document.getElementById('sp-vol').textContent = fmtUsd(t.quote_volume_24h);
      document.getElementById('sp-spread').textContent = `${Number(t.spread_pct || 0).toFixed(4)}%`;

      const flowEl = document.getElementById('sp-flow-pill');
      flowEl.textContent = intel.flow_tag || 'SPOT READY';
      flowEl.className =
        'trap-pill ' +
        (String(intel.flow_tag).includes('WHALE')
          ? 'clear'
          : String(intel.flow_tag).includes('FROTH')
          ? 'warning'
          : 'info');

      const b1d = document.getElementById('sp-bias-1d');
      b1d.textContent = m.bias_1d || 'RANGE';
      b1d.className = 'chip-v ' + (m.bias_1d === 'BULLISH' ? 'badge-bull' : m.bias_1d === 'BEARISH' ? 'badge-bear' : 'badge-neutral');

      const t4h = document.getElementById('sp-trend-4h');
      t4h.textContent = m.trend_4h || 'RANGE';
      t4h.className = 'chip-v ' + (m.trend_4h === 'UPTREND' ? 'badge-bull' : m.trend_4h === 'DOWNTREND' ? 'badge-bear' : 'badge-neutral');

      const obi = Number(ob.obi || 0);
      const obiEl = document.getElementById('sp-obi-chip');
      obiEl.textContent = `${obi >= 0 ? '+' : ''}${obi.toFixed(2)} (${Number(ob.bid_share_pct || 50).toFixed(0)}% Bids)`;
      obiEl.className = 'chip-v mono ' + (obi >= 0.15 ? 'bull-txt' : obi <= -0.15 ? 'bear-txt' : '');

      document.getElementById('sp-ceiling').textContent = m.nearest_ceiling
        ? `${m.nearest_ceiling.timeframe} ${Number(m.nearest_ceiling.bottom).toFixed(prec)} (+${m.nearest_ceiling.distance_pct}%)`
        : 'Open Sky';
      document.getElementById('sp-floor').textContent = m.nearest_floor
        ? `${m.nearest_floor.timeframe} ${Number(m.nearest_floor.top).toFixed(prec)} (${m.nearest_floor.distance_pct}%)`
        : '—';

      // Headers
      document.getElementById('sp-hdr-1h-sym').textContent = snap.symbol;
      document.getElementById('sp-hdr-4h-sym').textContent = snap.symbol;
      const s1h = snap.tf_1h?.summary || {};
      const s4h = snap.tf_4h?.summary || {};
      document.getElementById('sp-hdr-1h-stats').textContent = `Trend: ${s1h.trend || '—'} | RSI(14): ${s1h.rsi14 ?? '—'} | RVOL: ${s1h.rvol ?? '—'}x`;
      document.getElementById('sp-hdr-4h-stats').textContent = `Trend: ${s4h.trend || '—'} | RSI(14): ${s4h.rsi14 ?? '—'} | ATR: ${s4h.atr_pct ?? '—'}%`;

      const cvdNow = Number(snap.cvd?.meta?.cvd_now || 0);
      const cvdEl = document.getElementById('sp-hdr-cvd');
      cvdEl.textContent = `Spot CVD: ${cvdNow >= 0 ? '+' : '-'}${fmtUsd(Math.abs(cvdNow))}`;
      cvdEl.className = 'smc-mini-tag mono ' + (cvdNow >= 0 ? 'badge-bull' : 'badge-bear');

      document.getElementById('sp-hdr-phase').textContent = intel.badge || '—';

      // Plan Card
      const vb = document.getElementById('sp-verdict-badge');
      vb.textContent = plan.verdict || 'SCANNING';
      vb.className = 'verdict-pill ' + (String(plan.verdict).includes('TAKE PROFIT') ? 'squeeze' : 'long');

      document.getElementById('sp-score').textContent = plan.confluence_score ?? '--';
      document.getElementById('sp-grade').textContent = plan.grade || '—';
      document.getElementById('sp-winprob').textContent = `${plan.win_prob_pct ?? 55}%`;
      const wf = plan.walk_forward || {};
      document.getElementById('sp-wf-txt').textContent =
        wf.sample_trades > 0
          ? `1H Spot Backtest: ${wf.wins}W-${wf.losses}L (${wf.win_rate_pct}% WR, PF ${wf.profit_factor}) • R:R 1:${plan.rr_ratio}`
          : `Bayesian Calibrated • R:R 1:${plan.rr_ratio}`;
      document.getElementById('sp-avg-entry-line').textContent = `Weighted Avg DCA Entry: ${plan.avg_entry}`;

      const tr = plan.tranches || [];
      document.getElementById('sp-t1').textContent = tr[0]?.price ?? '—';
      document.getElementById('sp-t2').textContent = tr[1]?.price ?? '—';
      document.getElementById('sp-t3').textContent = tr[2]?.price ?? '—';
      document.getElementById('sp-sl').textContent = plan.stop_loss ?? '—';
      document.getElementById('sp-tp1').textContent = plan.tp1 ?? '—';
      document.getElementById('sp-tp2').textContent = plan.tp2 ?? '—';
      document.getElementById('sp-tp3').textContent = plan.tp3 ?? '—';
      document.getElementById('sp-rationale').innerHTML = (plan.rationale || []).map((r) => `<li>${r}</li>`).join('');

      if (fitCharts || Number(document.getElementById('sp-calc-entry').value) <= 0) {
        document.getElementById('sp-calc-entry').value = px;
        document.getElementById('sp-calc-sl').value = plan.stop_loss;
      }
      this.recalcAllocation();

      this._populatePanel(this.panels['1h'], snap.tf_1h, prec, minMove, fitCharts);
      this._populatePanel(this.panels['4h'], snap.tf_4h, prec, minMove, fitCharts);
      this._refreshDcaLines();
      for (const p of Object.values(this.panels)) this._drawOverlay(p);

      if (snap.portfolio) this.renderPortfolio(snap.portfolio);
    }

    _populatePanel(panel, tfPkg, precision, minMove, fit) {
      if (!panel || !tfPkg) return;
      panel.tfData = tfPkg;
      panel.candleSeries.applyOptions({ priceFormat: { type: 'price', precision, minMove } });
      const candles = tfPkg.candles || [];
      panel.candleSeries.setData(candles.map((c) => ({ time: c.time, open: c.open, high: c.high, low: c.low, close: c.close })));
      panel.volumeSeries.setData(
        candles.map((c) => ({
          time: c.time,
          value: c.volume,
          color: c.close >= c.open ? 'rgba(14,203,129,0.36)' : 'rgba(246,70,93,0.36)',
        }))
      );
      const ind = tfPkg.indicators || {};
      panel.ma7Series.setData(ind.ma7 || []);
      panel.ma25Series.setData(ind.ma25 || []);
      panel.ma99Series.setData(ind.ma99 || []);
      panel.vwapSeries.setData(ind.vwap || []);
      if (fit) panel.chart.timeScale().fitContent();
    }

    _refreshDcaLines() {
      const plan = this.snapshot?.plan;
      for (const panel of Object.values(this.panels)) {
        for (const pl of panel.priceLines) panel.candleSeries.removePriceLine(pl);
        panel.priceLines = [];
        if (!this.toggles.dca || !plan) continue;
        const tr = plan.tranches || [];
        const lines = [
          { price: tr[0]?.price, color: '#00d2ff', title: 'DCA 1 (40%)', style: LightweightCharts.LineStyle.Solid },
          { price: tr[1]?.price, color: '#29b6f6', title: 'DCA 2 (35%)', style: LightweightCharts.LineStyle.Dotted },
          { price: tr[2]?.price, color: '#00bcd4', title: 'DCA 3 (25%)', style: LightweightCharts.LineStyle.Dotted },
          { price: plan.stop_loss, color: '#f6465d', title: 'TREND STOP', style: LightweightCharts.LineStyle.Dashed },
          { price: plan.tp1, color: '#0ecb81', title: 'TP1 (40%)', style: LightweightCharts.LineStyle.Dotted },
          { price: plan.tp2, color: '#00e676', title: 'TP2 (40%)', style: LightweightCharts.LineStyle.Dashed },
        ];
        for (const l of lines) {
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

      const plotW = Math.max(0, width - 64);
      const plotH = Math.max(0, height - 26);
      ctx.beginPath();
      ctx.rect(0, 0, plotW, plotH);
      ctx.clip();

      const series = panel.candleSeries;
      const timeScale = panel.chart.timeScale();
      const prec = this.snapshot.meta?.pricePrecision ?? 4;
      const renderer = window.PerpPulseSmcVpRenderer;

      if (this.toggles.vp && renderer && panel.tfData.structure?.volume_profile) {
        renderer.drawVolumeProfile(ctx, series, timeScale, panel.tfData.structure.volume_profile, plotW, plotH, prec);
      }

      if (this.toggles.zones && this.snapshot.macro?.projected_zones) {
        for (const z of this.snapshot.macro.projected_zones) {
          const yTop = series.priceToCoordinate(z.top);
          const yBot = series.priceToCoordinate(z.bottom);
          if (yTop === null || yBot === null) continue;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(3, Math.abs(yBot - yTop));
          if (y1 > plotH || y1 + h < 0) continue;
          const isSup = z.role === 'SUPPORT';
          ctx.fillStyle = isSup ? 'rgba(14,203,129,0.12)' : 'rgba(246,70,93,0.11)';
          ctx.strokeStyle = isSup ? 'rgba(14,203,129,0.42)' : 'rgba(246,70,93,0.42)';
          ctx.fillRect(0, y1, plotW, h);
          ctx.strokeRect(0, y1, plotW, h);
          ctx.font = '600 10px JetBrains Mono, monospace';
          ctx.fillStyle = isSup ? '#0ecb81' : '#f6465d';
          ctx.fillText(z.label, 8, Math.max(12, y1 + 11));
        }
      }

      if (this.toggles.ob && renderer && panel.tfData.structure?.order_blocks) {
        renderer.drawOrderBlocks(ctx, series, timeScale, panel.tfData.structure.order_blocks, plotW, plotH);
      }

      if (this.toggles.fvg && renderer && panel.tfData.structure?.sweeps) {
        renderer.drawLiquiditySweeps(ctx, series, timeScale, panel.tfData.structure.sweeps, plotW, plotH);
      }

      if (this.toggles.fvg && panel.tfData.structure?.fvgs) {
        for (const fvg of panel.tfData.structure.fvgs) {
          const yTop = series.priceToCoordinate(fvg.top);
          const yBot = series.priceToCoordinate(fvg.bottom);
          if (yTop === null || yBot === null) continue;
          const xStart = timeScale.timeToCoordinate(fvg.start_time);
          const x1 = xStart !== null ? Math.max(0, xStart) : plotW * 0.45;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(2, Math.abs(yBot - yTop));
          const isBull = fvg.direction === 'BULL';
          ctx.fillStyle = isBull ? 'rgba(0,210,255,0.14)' : 'rgba(255,152,0,0.14)';
          ctx.fillRect(x1, y1, Math.max(0, plotW - x1), h);
        }
      }
      ctx.restore();
    }

    async recalcAllocation() {
      const port = parseFloat(document.getElementById('sp-calc-port')?.value || '1000');
      const alloc = parseFloat(document.getElementById('sp-calc-alloc')?.value || '20');
      const entry = parseFloat(document.getElementById('sp-calc-entry')?.value || '0');
      const sl = parseFloat(document.getElementById('sp-calc-sl')?.value || '0');
      const bnb = !!document.getElementById('sp-bnb-disc')?.checked;
      if (port <= 0 || entry <= 0) return;

      const tp1 = this.snapshot?.plan?.tp1 || entry * 1.05;
      const tp2 = this.snapshot?.plan?.tp2 || entry * 1.10;
      try {
        const res = await fetch('/api/spot/calc', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            symbol: this.activeSymbol,
            portfolio_usdt: port,
            allocation_pct: alloc,
            entry_price: entry,
            stop_loss: sl,
            tp1,
            tp2,
            bnb_discount: bnb,
          }),
        });
        const d = await res.json();
        if (!d.valid) return;
        const qPrec = this.snapshot?.meta?.quantityPrecision ?? 4;
        document.getElementById('sp-res-spend').textContent = `$${Number(d.capital_deployed_usdt).toFixed(2)} (${d.allocation_pct}%)`;
        document.getElementById('sp-res-qty').textContent = `${Number(d.qty_coins).toFixed(qPrec)} ${this.activeSymbol.replace('USDT', '')}`;
        document.getElementById('sp-res-fees').textContent = `$${Number(d.round_trip_fees_usd).toFixed(2)} (${d.fee_rate_pct}%/side)`;
        document.getElementById('sp-res-risk').textContent = `-$${Number(d.downside_if_stopped_usd).toFixed(2)} (${d.portfolio_risk_pct}% of port)`;
        document.getElementById('sp-res-profit').textContent = `+$${Number(d.net_profit_tp1_usd).toFixed(2)} / +$${Number(d.net_profit_tp2_usd).toFixed(2)}`;
      } catch (_) {}
    }

    async executePaperBuy() {
      const port = parseFloat(document.getElementById('sp-calc-port')?.value || '1000');
      const alloc = parseFloat(document.getElementById('sp-calc-alloc')?.value || '20');
      const bnb = !!document.getElementById('sp-bnb-disc')?.checked;
      const spend = Math.max(5, port * (alloc / 100.0));
      const plan = this.snapshot?.plan || {};

      try {
        const res = await fetch('/api/spot/paper/buy', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            symbol: this.activeSymbol,
            usdt_amount: spend,
            bnb_discount: bnb,
            tp1: plan.tp1 || 0,
            tp2: plan.tp2 || 0,
            stop_loss: plan.stop_loss || 0,
          }),
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          this._toast(`Order Rejected: ${data.error}`);
          return;
        }
        this.renderPortfolio(data);
        this._toast(`Bought $${spend.toFixed(2)} of ${this.activeSymbol} Spot (1x, Zero Liq)`);
      } catch (err) {
        this._toast(`Spot buy failed: ${err}`);
      }
    }

    async executePaperSell(sym, pct) {
      const bnb = !!document.getElementById('sp-bnb-disc')?.checked;
      try {
        const res = await fetch('/api/spot/paper/sell', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ symbol: sym, sell_pct: pct, bnb_discount: bnb }),
        });
        const data = await res.json();
        if (res.ok && !data.error) {
          this.renderPortfolio(data);
          this._toast(`Sold ${pct}% of ${sym} Spot bag`);
        }
      } catch (_) {}
    }

    async resetPaperWallet() {
      const res = await fetch('/api/spot/paper/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ starting_cash: 1000 }),
      });
      const data = await res.json();
      this.renderPortfolio(data);
      this._toast('Demo Spot Wallet reset to $1,000.00 USDT');
    }

    renderPortfolio(port) {
      document.getElementById('sp-bag-cash').textContent = `$${Number(port.cash_usdt || 0).toFixed(2)}`;
      document.getElementById('sp-bag-eq').textContent = `$${Number(port.total_equity_usdt || 0).toFixed(2)}`;
      const pnl = Number(port.total_pnl_usd || 0);
      const pnlEl = document.getElementById('sp-bag-pnl');
      pnlEl.textContent = `${pnl >= 0 ? '+' : ''}$${pnl.toFixed(2)} (${port.total_pnl_pct >= 0 ? '+' : ''}${port.total_pnl_pct}%)`;
      pnlEl.className = pnl >= 0 ? 'bull-txt' : 'bear-txt';

      const list = document.getElementById('sp-bags-list');
      const bags = port.bags || [];
      if (!bags.length) {
        list.innerHTML = `<div class="muted" style="text-align:center;padding:12px;font-size:11px">No active Spot bags yet — click "💎 Buy Spot Bag" above to test 1x Spot accumulation.</div>`;
        return;
      }
      list.innerHTML = bags
        .map((b) => {
          const p = b.price_precision ?? 4;
          const upnl = Number(b.unrealized_pnl_usd || 0);
          return `<div class="bag-item mono">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <strong style="cursor:pointer;color:#00d2ff" data-bag-sym="${b.symbol}">${b.symbol} (${b.dca_count}x DCA)</strong>
              <strong class="${upnl >= 0 ? 'bull-txt' : 'bear-txt'}">${upnl >= 0 ? '+' : ''}$${upnl.toFixed(2)} (${b.unrealized_pnl_pct >= 0 ? '+' : ''}${b.unrealized_pnl_pct}%)</strong>
            </div>
            <div class="muted" style="font-size:10px">Avg ${Number(b.avg_entry).toFixed(p)} → Live ${Number(b.last_price).toFixed(p)} • Val $${Number(b.market_value_usdt).toFixed(2)}</div>
            <div style="display:flex;gap:5px">
              <button class="icon-pill active" data-sell-sym="${b.symbol}" data-sell-pct="50">Sell 50% (TP)</button>
              <button class="icon-pill" data-sell-sym="${b.symbol}" data-sell-pct="100">Sell 100%</button>
            </div>
          </div>`;
        })
        .join('');

      list.querySelectorAll('[data-bag-sym]').forEach((el) => el.addEventListener('click', () => this.switchSymbol(el.dataset.bagSym, true)));
      list.querySelectorAll('[data-sell-sym]').forEach((btn) => {
        btn.addEventListener('click', () => this.executePaperSell(btn.dataset.sellSym, Number(btn.dataset.sellPct)));
      });
    }

    renderScanner() {
      const tbody = document.getElementById('sp-scanner-tbody');
      if (!tbody || !this.overview?.rows) return;

      const filtered = this.overview.rows.filter((r) => {
        if (this.filter === 'ALL') return true;
        if (this.filter === 'WHALE_SPOT') return String(r.intel?.flow_tag || '').includes('WHALE SPOT');
        return r.intel?.phase === this.filter;
      });

      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:16px">No Spot pairs match filter "${this.filter}" at this volume floor.</td></tr>`;
        return;
      }

      tbody.innerHTML = filtered
        .map((r) => {
          const prec = r.price_precision ?? 4;
          const intel = r.intel || {};
          const c24 = Number(r.change_24h_pct || 0);
          const isTakeProfit = intel.phase === 'TAKE_PROFIT_ZONE';
          const pillCls = isTakeProfit ? 'go-short' : 'go-long';
          const sel = r.symbol === this.activeSymbol ? 'selected-row' : '';
          return `<tr class="${sel}" data-spot-row="${r.symbol}">
            <td class="mono"><strong>${r.symbol}</strong></td>
            <td><span class="sqz-pill ${pillCls}">${intel.badge}</span></td>
            <td class="num"><strong>${intel.score}</strong></td>
            <td class="num">${Number(r.last_price).toFixed(prec)}</td>
            <td class="num ${c24 >= 0 ? 'bull-txt' : 'bear-txt'}">${c24 >= 0 ? '+' : ''}${c24.toFixed(2)}%</td>
            <td class="num">${Number(r.vwap_24h).toFixed(prec)}</td>
            <td class="num">${Number(intel.pos_24h_pct).toFixed(0)}%</td>
            <td class="num">${fmtUsd(r.quote_volume_24h)}</td>
            <td><span class="mono" style="font-size:10.5px">${intel.flow_tag || '—'}</span></td>
            <td class="muted" style="font-size:10.5px">${intel.reason || ''}</td>
          </tr>`;
        })
        .join('');

      tbody.querySelectorAll('tr[data-spot-row]').forEach((tr) => {
        tr.addEventListener('click', () => this.switchSymbol(tr.dataset.spotRow, true));
      });
    }

    _toast(msg) {
      const wrap = document.getElementById('toast-container');
      if (!wrap) return;
      const div = document.createElement('div');
      div.className = 'toast-item';
      div.innerHTML = `<div style="font-weight:700;color:#00d2ff;font-size:10px">SPOT DESK</div><div style="margin-top:2px">${msg}</div>`;
      wrap.appendChild(div);
      setTimeout(() => div.remove(), 5000);
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    const app = new SpotTradingCockpit();
    app.boot();
  });
})();
