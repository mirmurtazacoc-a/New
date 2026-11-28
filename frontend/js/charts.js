/**
 * Dual Synced TradingView Lightweight Charts (15m Primary + 1H Secondary)
 * + Synchronized HTML5 Canvas Overlay for 4H/1D S/R Zones, FVGs, BOS/CHoCH, Sweeps, and Play Lines.
 */
(function () {
  class DualExecutionCharts {
    constructor() {
      this.toggles = {
        liq: true,
        zones: true,
        mas: true,
        smc: true,
        fvg: true,
        plays: true,
      };
      this.selectedPlay = 'A';
      this.snapshot = null;
      this.panels = {};
      this._syncing = false;
    }

    init() {
      this.panels['15m'] = this._createPanel('15m', 'chart-15m', 'overlay-15m', 'stage-15m');
      this.panels['1h'] = this._createPanel('1h', 'chart-1h', 'overlay-1h', 'stage-1h');
      this._wireCrosshairSync();
    }

    _createPanel(tf, containerId, canvasId, stageId) {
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
        crosshair: {
          mode: LightweightCharts.CrosshairMode.Normal,
        },
        rightPriceScale: {
          borderColor: '#262e3d',
          scaleMargins: { top: 0.08, bottom: 0.20 },
        },
        timeScale: {
          borderColor: '#262e3d',
          timeVisible: true,
          secondsVisible: false,
          rightOffset: 8,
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
        scaleMargins: { top: 0.83, bottom: 0 },
      });

      const ma7Series = chart.addLineSeries({
        color: '#f0b90b',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      const ma25Series = chart.addLineSeries({
        color: '#e040fb',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      const ma99Series = chart.addLineSeries({
        color: '#536dfe',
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
        container,
        canvas,
        chart,
        candleSeries,
        volumeSeries,
        ma7Series,
        ma25Series,
        ma99Series,
        vwapSeries,
        priceLines: [],
        tfData: null,
      };

      const redraw = () => requestAnimationFrame(() => this._drawOverlay(panel));
      chart.timeScale().subscribeVisibleLogicalRangeChange(redraw);
      chart.timeScale().subscribeVisibleTimeRangeChange(redraw);

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const { width, height } = entry.contentRect;
          if (width > 0 && height > 0) {
            chart.applyOptions({ width, height });
            const dpr = window.devicePixelRatio || 1;
            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
            canvas.style.width = width + 'px';
            canvas.style.height = height + 'px';
            this._drawOverlay(panel);
          }
        }
      });
      ro.observe(stage);

      return panel;
    }

    _wireCrosshairSync() {
      const p15 = this.panels['15m'];
      const p1h = this.panels['1h'];
      if (!p15 || !p1h) return;

      p15.chart.subscribeCrosshairMove((param) => {
        if (this._syncing) return;
        this._syncing = true;
        try {
          if (param && param.time && p1h.tfData && p1h.tfData.candles.length) {
            const snapped = Math.floor(param.time / 3600) * 3600;
            p1h.chart.setCrosshairPosition(0, snapped, p1h.candleSeries);
          } else {
            p1h.chart.clearCrosshairPosition();
          }
        } catch (_) {}
        this._syncing = false;
      });

      p1h.chart.subscribeCrosshairMove((param) => {
        if (this._syncing) return;
        this._syncing = true;
        try {
          if (param && param.time && p15.tfData && p15.tfData.candles.length) {
            p15.chart.setCrosshairPosition(0, param.time, p15.candleSeries);
          } else {
            p15.chart.clearCrosshairPosition();
          }
        } catch (_) {}
        this._syncing = false;
      });
    }

    setToggle(key, enabled) {
      this.toggles[key] = enabled;
      if (key === 'mas') {
        for (const p of Object.values(this.panels)) {
          p.ma7Series.applyOptions({ visible: enabled });
          p.ma25Series.applyOptions({ visible: enabled });
          p.ma99Series.applyOptions({ visible: enabled });
          p.vwapSeries.applyOptions({ visible: enabled });
        }
      }
      this._refreshMarkersAndPlayLines();
      this.redrawAll();
    }

    setSelectedPlay(playKey) {
      this.selectedPlay = playKey;
      this._refreshMarkersAndPlayLines();
      this.redrawAll();
    }

    loadSnapshot(snap, isSymbolSwitch = false) {
      this.snapshot = snap;
      const prec = snap.meta?.pricePrecision ?? 4;
      const minMove = snap.meta?.tickSize ?? 0.0001;

      this._populatePanel(this.panels['15m'], snap.tf_15m, prec, minMove, isSymbolSwitch);
      this._populatePanel(this.panels['1h'], snap.tf_1h, prec, minMove, isSymbolSwitch);
      this._refreshMarkersAndPlayLines();
      this.redrawAll();
    }

    updateLiveCandle(interval, candle) {
      const panel = this.panels[interval];
      if (!panel || !panel.tfData) return;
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
        color: candle.close >= candle.open ? 'rgba(14, 203, 129, 0.38)' : 'rgba(246, 70, 93, 0.38)',
      });
      const arr = panel.tfData.candles;
      if (arr.length && arr[arr.length - 1].time === candle.time) {
        arr[arr.length - 1] = candle;
      } else {
        arr.push(candle);
      }
      this._drawOverlay(panel);
    }

    _populatePanel(panel, tfPkg, precision, minMove, fitContent) {
      if (!panel || !tfPkg) return;
      panel.tfData = tfPkg;
      panel.candleSeries.applyOptions({
        priceFormat: { type: 'price', precision, minMove },
      });

      const candles = tfPkg.candles || [];
      panel.candleSeries.setData(
        candles.map((c) => ({
          time: c.time,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        }))
      );
      panel.volumeSeries.setData(
        candles.map((c) => ({
          time: c.time,
          value: c.volume,
          color: c.close >= c.open ? 'rgba(14, 203, 129, 0.38)' : 'rgba(246, 70, 93, 0.38)',
        }))
      );

      const ind = tfPkg.indicators || {};
      panel.ma7Series.setData(ind.ma7 || []);
      panel.ma25Series.setData(ind.ma25 || []);
      panel.ma99Series.setData(ind.ma99 || []);
      panel.vwapSeries.setData(ind.vwap || []);

      const showMas = this.toggles.mas;
      panel.ma7Series.applyOptions({ visible: showMas });
      panel.ma25Series.applyOptions({ visible: showMas });
      panel.ma99Series.applyOptions({ visible: showMas });
      panel.vwapSeries.applyOptions({ visible: showMas });

      if (fitContent) {
        panel.chart.timeScale().scrollToRealTime();
      }
    }

    _refreshMarkersAndPlayLines() {
      if (!this.snapshot) return;
      for (const panel of Object.values(this.panels)) {
        if (!panel.tfData) continue;
        // Liquidity Sweep markers on candlestick series
        if (this.toggles.smc) {
          const sweeps = (panel.tfData.structure?.sweeps || []).slice(-5);
          const markers = sweeps.map((s) => ({
            time: s.time,
            position: s.direction === 'LONG' ? 'belowBar' : 'aboveBar',
            color: s.direction === 'LONG' ? '#0ecb81' : '#f6465d',
            shape: s.direction === 'LONG' ? 'arrowUp' : 'arrowDown',
            text: s.direction === 'LONG' ? 'SWP↑' : 'SWP↓',
          }));
          markers.sort((a, b) => a.time - b.time);
          panel.candleSeries.setMarkers(markers);
        } else {
          panel.candleSeries.setMarkers([]);
        }

        // Clear old Play priceLines
        for (const pl of panel.priceLines) {
          panel.candleSeries.removePriceLine(pl);
        }
        panel.priceLines = [];

        if (this.toggles.plays && this.snapshot.verdict) {
          const play = this.selectedPlay === 'A' ? this.snapshot.verdict.play_a : this.snapshot.verdict.play_b;
          if (play) {
            const lines = [
              { price: play.entry_price, color: '#f0b90b', title: `${this.selectedPlay} ENTRY`, style: LightweightCharts.LineStyle.Solid },
              { price: play.stop_loss, color: '#f6465d', title: `${this.selectedPlay} MARK SL`, style: LightweightCharts.LineStyle.Dashed },
              { price: play.tp1, color: '#0ecb81', title: `${this.selectedPlay} TP1 (50%)`, style: LightweightCharts.LineStyle.Dotted },
              { price: play.tp2, color: '#00e676', title: `${this.selectedPlay} TP2`, style: LightweightCharts.LineStyle.Dashed },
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
      }
    }

    onTabReveal() {
      requestAnimationFrame(() => {
        for (const panel of Object.values(this.panels)) {
          const rect = panel.stage?.getBoundingClientRect();
          if (rect && rect.width > 0 && rect.height > 0) {
            const dpr = window.devicePixelRatio || 1;
            panel.canvas.width = Math.floor(rect.width * dpr);
            panel.canvas.height = Math.floor(rect.height * dpr);
            panel.canvas.style.width = rect.width + 'px';
            panel.canvas.style.height = rect.height + 'px';
            panel.chart.timeScale().fitContent();
            this._drawOverlay(panel);
          }
        }
      });
    }

    redrawAll() {
      for (const panel of Object.values(this.panels)) {
        this._drawOverlay(panel);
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

      // Avoid drawing over right price axis (~64px) and bottom time axis (~26px)
      const plotW = Math.max(0, width - 64);
      const plotH = Math.max(0, height - 26);
      ctx.beginPath();
      ctx.rect(0, 0, plotW, plotH);
      ctx.clip();

      const series = panel.candleSeries;
      const timeScale = panel.chart.timeScale();

      // 1. Projected Nearest 4H / 1D Macro S/R Price Bands (with vertical anti-overlap label placement)
      const usedLabelYs = [];
      if (this.toggles.zones && this.snapshot.macro?.projected_zones) {
        for (const z of this.snapshot.macro.projected_zones) {
          const yTop = series.priceToCoordinate(z.top);
          const yBot = series.priceToCoordinate(z.bottom);
          if (yTop === null || yBot === null) continue;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(Math.abs(yBot - yTop), 3);
          if (y1 > plotH || y1 + h < 0) continue;

          const isSup = z.role === 'SUPPORT';
          const isAct = z.role === 'ACTIVE_ZONE';
          ctx.fillStyle = isAct
            ? 'rgba(240, 185, 11, 0.14)'
            : isSup
            ? 'rgba(14, 203, 129, 0.11)'
            : 'rgba(246, 70, 93, 0.11)';
          ctx.strokeStyle = isAct
            ? 'rgba(240, 185, 11, 0.50)'
            : isSup
            ? 'rgba(14, 203, 129, 0.40)'
            : 'rgba(246, 70, 93, 0.40)';
          ctx.fillRect(0, y1, plotW, h);
          ctx.lineWidth = 1;
          ctx.strokeRect(0, y1, plotW, h);

          let lblY = Math.max(12, y1 + 11);
          while (usedLabelYs.some((uy) => Math.abs(uy - lblY) < 12)) {
            lblY += 12;
          }
          if (lblY < plotH - 4) {
            usedLabelYs.push(lblY);
            ctx.font = '600 10px JetBrains Mono, monospace';
            ctx.fillStyle = isAct ? '#f0b90b' : isSup ? '#0ecb81' : '#f6465d';
            ctx.fillText(z.label, 8, lblY);
          }
        }
      }

      // 2. Unfilled Fair Value Gaps (FVGs)
      if (this.toggles.fvg && panel.tfData.structure?.fvgs) {
        for (const fvg of panel.tfData.structure.fvgs) {
          const yTop = series.priceToCoordinate(fvg.top);
          const yBot = series.priceToCoordinate(fvg.bottom);
          if (yTop === null || yBot === null) continue;
          const xStart = timeScale.timeToCoordinate(fvg.start_time);
          const x1 = xStart !== null ? Math.max(0, xStart) : plotW * 0.45;
          const y1 = Math.min(yTop, yBot);
          const h = Math.max(Math.abs(yBot - yTop), 2);

          const isBull = fvg.direction === 'BULL';
          ctx.fillStyle = isBull ? 'rgba(0, 210, 255, 0.14)' : 'rgba(255, 152, 0, 0.14)';
          ctx.strokeStyle = isBull ? 'rgba(0, 210, 255, 0.45)' : 'rgba(255, 152, 0, 0.45)';
          ctx.fillRect(x1, y1, Math.max(0, plotW - x1), h);
          ctx.strokeRect(x1, y1, Math.max(0, plotW - x1), h);

          ctx.font = '500 9.5px JetBrains Mono, monospace';
          ctx.fillStyle = isBull ? '#00d2ff' : '#ffb74d';
          ctx.fillText(fvg.label, Math.min(plotW - 58, x1 + 4), Math.max(10, y1 + 10));
        }
      }

      // 3. BOS / CHoCH Structural Break Segments
      if (this.toggles.smc && panel.tfData.structure?.bos_choch) {
        for (const ev of panel.tfData.structure.bos_choch) {
          const y = series.priceToCoordinate(ev.price);
          const x1 = timeScale.timeToCoordinate(ev.from_time);
          const x2 = timeScale.timeToCoordinate(ev.to_time);
          if (y === null || x2 === null) continue;
          const sx = x1 !== null ? Math.max(0, x1) : Math.max(0, x2 - 50);
          const ex = Math.min(plotW, x2);
          if (ex <= sx) continue;

          ctx.save();
          ctx.strokeStyle = ev.direction === 'BULL' ? '#0ecb81' : '#f6465d';
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, y);
          ctx.lineTo(ex, y);
          ctx.stroke();
          ctx.font = '700 9.5px JetBrains Mono, monospace';
          ctx.fillStyle = ev.direction === 'BULL' ? '#0ecb81' : '#f6465d';
          ctx.fillText(ev.label, (sx + ex) / 2 - 16, y - 4);
          ctx.restore();
        }
      }

      // 4. Whale Short & Long Liquidity Pools (BSL Equal Highs / Short Liq vs SSL Equal Lows / Long Liq)
      const liqMap = panel.tfData.structure?.liquidity_map;
      if (this.toggles.liq && liqMap) {
        const rightUsedYs = [];
        const drawPoolSet = (pools, isShortLiq) => {
          for (const p of (pools || []).slice(0, 3)) {
            const yMid = series.priceToCoordinate(p.price);
            const yTop = series.priceToCoordinate(p.band_high || p.price);
            const yBot = series.priceToCoordinate(p.band_low || p.price);
            if (yMid === null) continue;
            if (yMid < 4 || yMid > plotH - 4) continue;

            const xStart = p.start_time ? timeScale.timeToCoordinate(p.start_time) : null;
            const sx = xStart !== null ? Math.max(plotW * 0.18, xStart) : plotW * 0.32;
            const bandY = yTop !== null && yBot !== null ? Math.min(yTop, yBot) : yMid - 2;
            const bandH = yTop !== null && yBot !== null ? Math.max(3, Math.abs(yBot - yTop)) : 4;

            ctx.save();
            ctx.fillStyle = isShortLiq ? 'rgba(255, 77, 166, 0.12)' : 'rgba(0, 245, 212, 0.11)';
            ctx.fillRect(sx, bandY, Math.max(0, plotW - sx), bandH);

            ctx.strokeStyle = isShortLiq ? 'rgba(255, 105, 180, 0.85)' : 'rgba(0, 245, 212, 0.85)';
            ctx.lineWidth = p.heat >= 80 ? 1.5 : 1.0;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(sx, yMid);
            ctx.lineTo(plotW, yMid);
            ctx.stroke();

            let ry = Math.max(11, Math.min(plotH - 6, yMid - 3));
            while (rightUsedYs.some((uy) => Math.abs(uy - ry) < 12)) {
              ry += isShortLiq ? -12 : 12;
            }
            if (ry >= 10 && ry <= plotH - 4) {
              rightUsedYs.push(ry);
              const txt = `${isShortLiq ? 'SHORT LIQ ↑' : 'LONG LIQ ↓'} ${p.leverage_tag} (${p.heat}🔥)`;
              ctx.font = '700 9px JetBrains Mono, monospace';
              const tw = ctx.measureText(txt).width;
              const bx = Math.max(6, plotW - tw - 10);
              ctx.fillStyle = 'rgba(13, 17, 24, 0.84)';
              ctx.fillRect(bx - 3, ry - 9, tw + 6, 11);
              ctx.fillStyle = isShortLiq ? '#ff79c6' : '#00f5d4';
              ctx.fillText(txt, bx, ry);
            }
            ctx.restore();
          }
        };
        drawPoolSet(liqMap.short_liq_pools, true);
        drawPoolSet(liqMap.long_liq_pools, false);
      }

      ctx.restore();
    }
  }

  window.PerpPulseCharts = new DualExecutionCharts();
})();
