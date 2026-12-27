/**
 * Dual Synced TradingView Lightweight Charts (15m Primary + 1H Secondary)
 * + Synchronized HTML5 Canvas Overlay for 4H/1D S/R Zones, FVGs, BOS/CHoCH, Sweeps, and Play Lines.
 */
(function () {
  const _twCache = new Map();
  function cachedTextWidth(ctx, font, text) {
    const key = font + '|' + text;
    let w = _twCache.get(key);
    if (w !== undefined) return w;
    ctx.font = font;
    w = ctx.measureText(text).width;
    if (_twCache.size > 600) _twCache.clear();
    _twCache.set(key, w);
    return w;
  }

  const SmcVpRenderer = {
    measureText: cachedTextWidth,
    drawVolumeProfile(ctx, series, timeScale, vp, plotW, plotH, precision = 4) {
      if (!vp || !Array.isArray(vp.bins) || !vp.bins.length || plotW < 120) return;
      const maxBarW = Math.min(86, Math.max(42, plotW * 0.16));
      const xRight = plotW - 2;
      const xStartRaw = vp.start_time ? timeScale.timeToCoordinate(vp.start_time) : null;
      const rayStartX = xStartRaw !== null ? Math.max(plotW * 0.34, xStartRaw) : plotW * 0.42;

      ctx.save();
      // 1) Draw horizontal Buy/Sell split histogram bins anchored on right margin
      for (const b of vp.bins) {
        const yTop = series.priceToCoordinate(b.top);
        const yBot = series.priceToCoordinate(b.bottom);
        if (yTop === null || yBot === null) continue;
        const y1 = Math.min(yTop, yBot);
        const rawH = Math.abs(yBot - yTop);
        if (y1 > plotH || y1 + rawH < 0) continue;
        const bh = Math.max(1.5, rawH - 0.8);

        const sellW = ((b.sell_pct_of_max || 0) / 100.0) * maxBarW;
        const buyW = ((b.buy_pct_of_max || 0) / 100.0) * maxBarW;
        const totW = sellW + buyW;
        if (totW < 0.8) continue;

        const alpha = b.is_poc ? 0.58 : b.in_value_area ? 0.36 : 0.16;
        // Sell portion at right, Buy portion immediately to its left
        if (sellW > 0.3) {
          ctx.fillStyle = `rgba(246, 70, 93, ${alpha})`;
          ctx.fillRect(xRight - sellW, y1, sellW, bh);
        }
        if (buyW > 0.3) {
          ctx.fillStyle = `rgba(14, 203, 129, ${alpha})`;
          ctx.fillRect(xRight - sellW - buyW, y1, buyW, bh);
        }
        if (b.is_poc) {
          ctx.strokeStyle = 'rgba(240, 185, 11, 0.92)';
          ctx.lineWidth = 1.1;
          ctx.strokeRect(xRight - totW, y1, totW, bh);
        } else if (b.node_type === 'LVN' && y1 > 14 && y1 < plotH - 14) {
          ctx.fillStyle = 'rgba(179, 136, 255, 0.65)';
          ctx.fillRect(xRight - Math.max(totW + 4, 8), y1 + bh * 0.4, 4, 1.5);
        }
      }

      // 2) VAH & VAL 70% Value Area Rays
      const drawVaLine = (px, lbl) => {
        if (!px) return;
        const y = series.priceToCoordinate(px);
        if (y === null || y < 8 || y > plotH - 6) return;
        ctx.save();
        ctx.strokeStyle = 'rgba(130, 177, 255, 0.68)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(rayStartX, y);
        ctx.lineTo(xRight, y);
        ctx.stroke();
        const fVa = '700 8.5px JetBrains Mono, monospace';
        const tw = cachedTextWidth(ctx, fVa, lbl);
        ctx.font = fVa;
        ctx.fillStyle = 'rgba(13, 17, 24, 0.84)';
        ctx.fillRect(rayStartX + 2, y - 9, tw + 6, 10);
        ctx.fillStyle = '#82b1ff';
        ctx.fillText(lbl, rayStartX + 5, y - 1);
        ctx.restore();
      };
      drawVaLine(vp.vah, 'VAH 70%');
      drawVaLine(vp.val, 'VAL 70%');

      // 3) Point of Control (POC) Ray + Price Pill
      if (vp.poc) {
        const yPoc = series.priceToCoordinate(vp.poc);
        if (yPoc !== null && yPoc >= 8 && yPoc <= plotH - 6) {
          ctx.save();
          ctx.strokeStyle = 'rgba(240, 185, 11, 0.90)';
          ctx.lineWidth = 1.4;
          ctx.setLineDash([6, 3]);
          ctx.beginPath();
          ctx.moveTo(rayStartX, yPoc);
          ctx.lineTo(xRight, yPoc);
          ctx.stroke();

          const pocTxt = `POC ${Number(vp.poc).toFixed(precision)}`;
          const fPoc = '700 9px JetBrains Mono, monospace';
          const tw = cachedTextWidth(ctx, fPoc, pocTxt);
          ctx.font = fPoc;
          const bx = Math.max(6, rayStartX + 2);
          ctx.fillStyle = 'rgba(24, 20, 8, 0.90)';
          ctx.strokeStyle = 'rgba(240, 185, 11, 0.75)';
          ctx.setLineDash([]);
          ctx.lineWidth = 1;
          ctx.fillRect(bx, yPoc - 10, tw + 8, 11);
          ctx.strokeRect(bx, yPoc - 10, tw + 8, 11);
          ctx.fillStyle = '#f0b90b';
          ctx.fillText(pocTxt, bx + 4, yPoc - 1.5);
          ctx.restore();
        }
      }
      ctx.restore();
    },

    drawOrderBlocks(ctx, series, timeScale, orderBlocks, plotW, plotH) {
      if (!Array.isArray(orderBlocks) || !orderBlocks.length) return;
      const obLabelYs = [];
      for (const ob of orderBlocks) {
        const yTop = series.priceToCoordinate(ob.top);
        const yBot = series.priceToCoordinate(ob.bottom);
        const yMid = series.priceToCoordinate(ob.mid);
        if (yTop === null || yBot === null) continue;
        const y1 = Math.min(yTop, yBot);
        const h = Math.max(3, Math.abs(yBot - yTop));
        if (y1 > plotH || y1 + h < 0) continue;

        const xStart = ob.start_time ? timeScale.timeToCoordinate(ob.start_time) : null;
        const x1 = xStart !== null ? Math.max(0, xStart) : plotW * 0.24;
        const w = Math.max(0, plotW - x1);
        if (w < 8) continue;

        const isBull = ob.direction === 'BULL';
        const isBreaker = !!ob.is_breaker;
        const activeAlpha = ob.status === 'IN_ZONE' || ob.status === 'FRESH' ? 0.16 : 0.10;

        let fillCol, borderCol, textCol;
        if (isBreaker) {
          fillCol = isBull ? 'rgba(179, 136, 255, 0.13)' : 'rgba(255, 171, 64, 0.13)';
          borderCol = isBull ? 'rgba(179, 136, 255, 0.78)' : 'rgba(255, 171, 64, 0.78)';
          textCol = isBull ? '#b388ff' : '#ffab40';
        } else if (isBull) {
          fillCol = `rgba(0, 230, 118, ${activeAlpha})`;
          borderCol = 'rgba(0, 230, 118, 0.75)';
          textCol = '#00e676';
        } else {
          fillCol = `rgba(255, 64, 129, ${activeAlpha})`;
          borderCol = 'rgba(255, 64, 129, 0.75)';
          textCol = '#ff6090';
        }

        ctx.save();
        ctx.fillStyle = fillCol;
        ctx.fillRect(x1, y1, w, h);

        // Institutional 3px origin candle spine + top/bottom borders
        ctx.fillStyle = borderCol;
        ctx.fillRect(x1, y1, 3, h);

        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 1;
        if (isBreaker) ctx.setLineDash([4, 3]);
        ctx.strokeRect(x1, y1, w, h);

        // 50% Equilibrium / Mean Threshold dotted line inside OB
        if (yMid !== null && h >= 8) {
          ctx.strokeStyle = borderCol;
          ctx.lineWidth = 0.85;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x1 + 3, yMid);
          ctx.lineTo(x1 + w, yMid);
          ctx.stroke();
        }

        let ly = Math.max(11, Math.min(plotH - 5, y1 + 10));
        while (obLabelYs.some((uy) => Math.abs(uy - ly) < 11)) ly += 11;
        if (ly < plotH - 4) {
          obLabelYs.push(ly);
          const lbl = `📦 ${ob.label}`;
          const fOb = '700 9px JetBrains Mono, monospace';
          const obTw = cachedTextWidth(ctx, fOb, lbl);
          ctx.font = fOb;
          const lx = Math.min(plotW - obTw - 8, x1 + 6);
          if (lx > 2) {
            ctx.fillStyle = 'rgba(13, 17, 24, 0.80)';
            ctx.fillRect(lx - 2, ly - 8.5, obTw + 4, 10.5);
            ctx.fillStyle = textCol;
            ctx.fillText(lbl, lx, ly);
          }
        }
        ctx.restore();
      }
    },

    drawLiquiditySweeps(ctx, series, timeScale, sweeps, plotW, plotH) {
      if (!Array.isArray(sweeps) || !sweeps.length) return;
      for (const sw of sweeps.slice(-4)) {
        const yLvl = series.priceToCoordinate(sw.swept_level);
        const yWick = series.priceToCoordinate(sw.wick_extreme);
        const xSweep = timeScale.timeToCoordinate(sw.time);
        if (yLvl === null || xSweep === null || xSweep < 4 || xSweep > plotW) continue;

        const xPivot = sw.pivot_time ? timeScale.timeToCoordinate(sw.pivot_time) : null;
        const sx = xPivot !== null ? Math.max(4, xPivot) : Math.max(4, xSweep - 55);
        const isBull = sw.direction === 'LONG';

        ctx.save();
        // 1) Horizontal Swept Stop-Pool Ray from prior swing high/low to the sweep wick
        if (xSweep > sx + 4 && yLvl >= 4 && yLvl <= plotH - 4) {
          ctx.strokeStyle = isBull ? 'rgba(0, 245, 212, 0.88)' : 'rgba(255, 213, 79, 0.88)';
          ctx.lineWidth = 1.25;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, yLvl);
          ctx.lineTo(xSweep, yLvl);
          ctx.stroke();
        }

        // 2) Wick Stop-Hunt Trap Capsule + Rejection Dot
        if (yWick !== null) {
          const trapTop = Math.min(yLvl, yWick);
          const trapH = Math.max(3, Math.abs(yWick - yLvl));
          ctx.fillStyle = isBull ? 'rgba(14, 203, 129, 0.30)' : 'rgba(246, 70, 93, 0.30)';
          ctx.strokeStyle = isBull ? '#00e676' : '#ff5252';
          ctx.setLineDash([]);
          ctx.lineWidth = 1;
          ctx.fillRect(xSweep - 4.5, trapTop, 9, trapH);
          ctx.strokeRect(xSweep - 4.5, trapTop, 9, trapH);

          ctx.beginPath();
          ctx.arc(xSweep, yWick, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = isBull ? '#00ffaa' : '#ff5252';
          ctx.fill();

          // Callout badge on freshest sweeps
          if ((sw.bars_ago ?? 99) <= 18) {
            const tag = isBull
              ? `⚡ ${sw.pool_kind === 'EQL_SWEEP' ? 'EQL' : 'SSL'} SWEPT ↑ (${sw.rvol}x)`
              : `⚡ ${sw.pool_kind === 'EQH_SWEEP' ? 'EQH' : 'BSL'} SWEPT ↓ (${sw.rvol}x)`;
            const fSw = '700 8.5px JetBrains Mono, monospace';
            const tw = cachedTextWidth(ctx, fSw, tag);
            ctx.font = fSw;
            const bx = Math.max(4, Math.min(plotW - tw - 8, xSweep - tw / 2));
            const by = isBull ? Math.min(plotH - 6, yWick + 13) : Math.max(11, yWick - 7);
            ctx.fillStyle = 'rgba(11, 14, 20, 0.88)';
            ctx.fillRect(bx - 3, by - 8.5, tw + 6, 10.5);
            ctx.fillStyle = isBull ? '#2aff9e' : '#ff8093';
            ctx.fillText(tag, bx, by);
          }
        }
        ctx.restore();
      }
    },

    drawWhaleReversals(ctx, series, timeScale, whaleRev, plotW, plotH) {
      const events = (whaleRev?.events || []).slice(-4);
      if (!events.length) return;
      for (const ev of events) {
        if ((ev.bars_ago ?? 99) > 20) continue;
        const xEv = timeScale.timeToCoordinate(ev.time);
        const yWick = series.priceToCoordinate(ev.wick_extreme);
        const yLvl = series.priceToCoordinate(ev.swept_level);
        if (xEv === null || yWick === null) continue;
        const isBot = ev.signal === 'BOTTOM_REVERSAL';
        ctx.save();
        // Dashed swept-extreme ray extending 60px to the right
        if (yLvl !== null) {
          const xEnd = Math.min(plotW, xEv + 75);
          ctx.strokeStyle = isBot ? 'rgba(0, 245, 212, 0.78)' : 'rgba(255, 64, 129, 0.78)';
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.max(0, xEv - 18), yLvl);
          ctx.lineTo(xEnd, yLvl);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        // Whale Reversal Pill Badge
        const tag = `🐋 ${ev.marker_text || (isBot ? 'SPRING' : 'UTAD')} (${ev.score || 0})`;
        const fTag = '700 9px JetBrains Mono, monospace';
        const tw = cachedTextWidth(ctx, fTag, tag);
        ctx.font = fTag;
        const bx = Math.max(4, Math.min(plotW - tw - 10, xEv - tw / 2));
        const by = isBot ? Math.min(plotH - 6, yWick + 16) : Math.max(13, yWick - 10);
        ctx.fillStyle = isBot ? 'rgba(0, 38, 34, 0.92)' : 'rgba(46, 10, 24, 0.92)';
        ctx.strokeStyle = isBot ? 'rgba(0, 245, 212, 0.85)' : 'rgba(255, 64, 129, 0.85)';
        ctx.lineWidth = 1;
        ctx.fillRect(bx - 4, by - 9.5, tw + 8, 12.5);
        ctx.strokeRect(bx - 4, by - 9.5, tw + 8, 12.5);
        ctx.fillStyle = isBot ? '#00f5d4' : '#ff6b9e';
        ctx.fillText(tag, bx, by);
        ctx.restore();
      }
    },

    drawWhaleWalls(ctx, series, wallsObj, plotW, plotH, prec = 4) {
      if (!wallsObj) return;
      const bids = (wallsObj.bid_walls || wallsObj.significant_bid_walls || []).slice(0, 3);
      const asks = (wallsObj.ask_walls || wallsObj.significant_ask_walls || []).slice(0, 3);
      const all = [
        ...bids.map((w) => ({ ...w, side: 'BID' })),
        ...asks.map((w) => ({ ...w, side: 'ASK' })),
      ];
      if (!all.length) return;
      const maxU = Math.max(...all.map((w) => Number(w.usd || 0)), 1);
      const fmtU = (u) => (u >= 1e6 ? `$${(u / 1e6).toFixed(2)}M` : `$${Math.round(u / 1e3)}K`);
      ctx.save();
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      for (const w of all) {
        const px = Number(w.price || 0);
        const usd = Number(w.usd || 0);
        if (px <= 0 || usd <= 0) continue;
        const y = series.priceToCoordinate(px);
        if (y === null || y < 10 || y > plotH - 8) continue;
        const isBid = w.side === 'BID';
        const barW = Math.max(24, Math.min(88, (usd / maxU) * 84));
        ctx.fillStyle = isBid ? 'rgba(14, 203, 129, 0.24)' : 'rgba(246, 70, 93, 0.24)';
        ctx.fillRect(plotW - barW, y - 3, barW, 6);
        const tag = `🧱 ${isBid ? 'BID' : 'ASK'} ${fmtU(usd)}`;
        const tw = cachedTextWidth(ctx, '700 8.5px JetBrains Mono, monospace', tag);
        const bx = Math.max(4, plotW - tw - 8);
        ctx.fillStyle = 'rgba(11, 14, 20, 0.85)';
        ctx.fillRect(bx - 3, y - 9.5, tw + 6, 10.5);
        ctx.fillStyle = isBid ? '#2aff9e' : '#ff8093';
        ctx.fillText(tag, bx, y - 1);
      }
      ctx.restore();
    },
  };

  window.PerpPulseSmcVpRenderer = SmcVpRenderer;

  class DualExecutionCharts {
    constructor() {
      this.toggles = {
        vp: true,
        ob: true,
        liq: true,
        zones: true,
        mas: true,
        smc: true,
        fvg: true,
        plays: true,
      };
      this.selectedPlay = 'A';
      this.activeTf = '15m';
      this.splitMode = false;
      this.snapshot = null;
      this.panels = {};
      this._syncing = false;
    }

    setTimeframeMode(tf, splitMode = null) {
      if (tf === '15m' || tf === '1h') {
        this.activeTf = tf;
      }
      if (splitMode !== null) {
        this.splitMode = !!splitMode;
      }
      const card15 = document.getElementById('card-15m');
      const card1h = document.getElementById('card-1h');
      const show15 = this.splitMode || this.activeTf === '15m';
      const show1h = this.splitMode || this.activeTf === '1h';
      card15?.classList.toggle('hidden', !show15);
      card1h?.classList.toggle('hidden', !show1h);
      card15?.classList.toggle('single-full-chart', !this.splitMode);
      card1h?.classList.toggle('single-full-chart', !this.splitMode);
      const splitChk = document.getElementById('tog-swing-split');
      if (splitChk) splitChk.checked = this.splitMode;
      this.onTabReveal();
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
        autoSize: false,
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
        card: stage?.closest('.chart-card'),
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
        _rafId: 0,
        _lastLiveOverlayMs: 0,
      };

      const redraw = () => this._scheduleRedraw(panel);
      chart.timeScale().subscribeVisibleLogicalRangeChange(redraw);
      stage?.addEventListener('wheel', redraw, { passive: true });
      stage?.addEventListener('pointerDown', () => { panel._dragging = true; }, { passive: true });
      stage?.addEventListener('pointerdown', () => { panel._dragging = true; }, { passive: true });
      stage?.addEventListener('pointermove', () => { if (panel._dragging) redraw(); }, { passive: true });
      window.addEventListener('pointerup', () => {
        if (panel._dragging) {
          panel._dragging = false;
          redraw();
        }
      }, { passive: true });

      // v4.0 Dynamic OHLCV Crosshair Legend
      const statsElId = tf === '15m' ? 'hdr-15m-stats' : 'hdr-1h-stats';
      chart.subscribeCrosshairMove((param) => {
        const el = document.getElementById(statsElId);
        if (!el || !panel.tfData) return;
        const bar = param?.seriesData?.get(candleSeries);
        if (!bar || bar.open === undefined) {
          if (panel._defaultStatsHtml) el.innerHTML = panel._defaultStatsHtml;
          return;
        }
        if (!panel._defaultStatsHtml) panel._defaultStatsHtml = el.innerHTML;
        const prec = this.snapshot?.meta?.pricePrecision ?? 4;
        const chg = bar.open > 0 ? ((bar.close - bar.open) / bar.open) * 100.0 : 0;
        const cls = chg >= 0 ? 'bull-txt' : 'bear-txt';
        const volObj = param?.seriesData?.get(volumeSeries);
        const vTxt = volObj?.value ? ` • V ${Number(volObj.value).toLocaleString(undefined, { maximumFractionDigits: 0 })}` : '';
        el.innerHTML = `O ${bar.open.toFixed(prec)} H ${bar.high.toFixed(prec)} L ${bar.low.toFixed(prec)} C <strong class="${cls}">${bar.close.toFixed(prec)} (${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%)</strong>${vTxt}`;
      });

      // Double-click chart stage to Reset / Jump to Real-Time & Auto-Scale
      stage?.addEventListener('dblclick', () => this.resetView(tf));
      document.getElementById(tf === '15m' ? 'btn-reset-15m' : 'btn-reset-1h')?.addEventListener('click', () => this.resetView(tf));

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const { width, height } = entry.contentRect;
          if (width > 0 && height > 0) {
            chart.resize(Math.floor(width), Math.floor(height));
            const dpr = window.devicePixelRatio || 1;
            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
            canvas.style.width = width + 'px';
            canvas.style.height = height + 'px';
            this._scheduleRedraw(panel);
          }
        }
      });
      ro.observe(stage);

      return panel;
    }

    _isPanelVisible(panel) {
      if (!panel) return false;
      const swingWrap = document.getElementById('tab-swing-view');
      if (swingWrap && swingWrap.classList.contains('hidden')) return false;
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

    _wireCrosshairSync() {
      const p15 = this.panels['15m'];
      const p1h = this.panels['1h'];
      if (!p15 || !p1h) return;

      p15.chart.subscribeCrosshairMove((param) => {
        if (this._syncing || !this.splitMode) return;
        this._syncing = true;
        try {
          if (param && param.time && p1h.tfData && p1h.tfData.candles.length) {
            const snapped = Math.floor(param.time / 3600) * 3600;
            const matchBar = p1h.tfData.candles.find((c) => c.time === snapped) || p1h.tfData.candles[p1h.tfData.candles.length - 1];
            p1h.chart.setCrosshairPosition(matchBar.close, snapped, p1h.candleSeries);
          } else {
            p1h.chart.clearCrosshairPosition();
          }
        } catch (_) {}
        this._syncing = false;
      });

      p1h.chart.subscribeCrosshairMove((param) => {
        if (this._syncing || !this.splitMode) return;
        this._syncing = true;
        try {
          if (param && param.time && p15.tfData && p15.tfData.candles.length) {
            const matchBar = p15.tfData.candles.find((c) => c.time === param.time) || p15.tfData.candles[p15.tfData.candles.length - 1];
            p15.chart.setCrosshairPosition(matchBar.close, param.time, p15.candleSeries);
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

    setSelectedPlay(playKey, clearPin = false) {
      if (clearPin) {
        this.pinnedSignal = null;
      }
      this.selectedPlay = playKey;
      this._refreshMarkersAndPlayLines();
      this.redrawAll();
    }

    loadSnapshot(snap, isSymbolSwitch = false) {
      if (isSymbolSwitch && this.pinnedSignal && this.pinnedSignal.symbol !== snap?.symbol) {
        this.pinnedSignal = null;
      }
      this.snapshot = snap;
      for (const [tfKey, pObj] of Object.entries(this.panels)) {
        if (!pObj) continue;
        const stEl = document.getElementById(tfKey === '15m' ? 'hdr-15m-stats' : 'hdr-1h-stats');
        pObj._defaultStatsHtml = stEl ? stEl.innerHTML : null;
      }
      const prec = snap.meta?.pricePrecision ?? 4;
      const minMove = snap.meta?.tickSize ?? 0.0001;

      this._populatePanel(this.panels['15m'], snap.tf_15m, prec, minMove, isSymbolSwitch);
      this._populatePanel(this.panels['1h'], snap.tf_1h, prec, minMove, isSymbolSwitch);
      this._refreshMarkersAndPlayLines();
      this.redrawAll();
    }

    updateLiveCandle(interval, candle) {
      const panel = this.panels[interval];
      if (!panel || !panel.tfData || !candle) return;
      const arr = panel.tfData.candles;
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
          color: candle.close >= candle.open ? 'rgba(14, 203, 129, 0.38)' : 'rgba(246, 70, 93, 0.38)',
        });
      } catch (_err) {
        return;
      }
      if (arr.length && arr[arr.length - 1].time === candle.time) {
        arr[arr.length - 1] = candle;
      } else {
        arr.push(candle);
      }
      // Step live forming-bar MA(7/25/99) and intraday Session VWAP so lines never freeze between bar closes
      const ind = panel.tfData.indicators || {};
      const stepSma = (series, sArr, period) => {
        if (!series || !sArr || arr.length < period) return;
        let sum = 0;
        for (let i = arr.length - period; i < arr.length; i++) sum += Number(arr[i].close || 0);
        const val = sum / period;
        try {
          series.update({ time: candle.time, value: val });
          if (sArr.length && sArr[sArr.length - 1].time === candle.time) sArr[sArr.length - 1].value = val;
          else sArr.push({ time: candle.time, value: val });
        } catch (_) {}
      };
      stepSma(panel.ma7Series, ind.ma7, 7);
      stepSma(panel.ma25Series, ind.ma25, 25);
      stepSma(panel.ma99Series, ind.ma99, 99);
      if (panel.vwapSeries && Array.isArray(ind.vwap) && arr.length) {
        const dayBucket = Math.floor(Number(candle.time) / 86400);
        let pv = 0;
        let vv = 0;
        for (let i = arr.length - 1; i >= 0; i--) {
          const b = arr[i];
          if (Math.floor(Number(b.time) / 86400) !== dayBucket) break;
          const vol = Number(b.volume || 0);
          const tp = (Number(b.high || b.close) + Number(b.low || b.close) + Number(b.close)) / 3.0;
          pv += tp * vol;
          vv += vol;
        }
        if (vv > 0) {
          const vwapNow = pv / vv;
          try {
            panel.vwapSeries.update({ time: candle.time, value: vwapNow });
            if (ind.vwap.length && ind.vwap[ind.vwap.length - 1].time === candle.time) ind.vwap[ind.vwap.length - 1].value = vwapNow;
            else ind.vwap.push({ time: candle.time, value: vwapNow });
          } catch (_) {}
        }
      }
      // Trim or retire live FVGs as forming wicks fill >=75% of the gap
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
      if (!this._isPanelVisible(panel)) return;
      const now = performance.now();
      if (now - (panel._lastLiveOverlayMs || 0) >= 320) {
        panel._lastLiveOverlayMs = now;
        this._scheduleRedraw(panel);
      }
    }

    _populatePanel(panel, tfPkg, precision, minMove, fitContent) {
      if (!panel || !tfPkg) return;
      panel.tfData = tfPkg;
      const pFmt = { priceFormat: { type: 'price', precision, minMove } };
      panel.candleSeries.applyOptions(pFmt);
      panel.ma7Series.applyOptions(pFmt);
      panel.ma25Series.applyOptions(pFmt);
      panel.ma99Series.applyOptions(pFmt);
      panel.vwapSeries.applyOptions(pFmt);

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

    setPinnedSignal(sig) {
      this.pinnedSignal = sig || null;
      this._refreshMarkersAndPlayLines();
    }

    resetView(tf) {
      const targets = tf ? [this.panels[tf]] : Object.values(this.panels);
      for (const p of targets) {
        if (!p?.chart) continue;
        p.chart.priceScale('right').applyOptions({ autoScale: true });
        p.chart.timeScale().scrollToRealTime();
        this._scheduleRedraw(p);
      }
    }

    _refreshMarkersAndPlayLines() {
      if (!this.snapshot) return;
      for (const panel of Object.values(this.panels)) {
        if (!panel.tfData) continue;
        // Liquidity Sweep + Whale Reversal (UTAD / Spring / Blow-Off / Capitulation) markers
        if (this.toggles.smc) {
          const byKey = new Map();
          const sweeps = (panel.tfData.structure?.sweeps || []).slice(-5);
          for (const s of sweeps) {
            byKey.set(`${s.time}_SWP_${s.direction}`, {
              time: s.time,
              position: s.direction === 'LONG' ? 'belowBar' : 'aboveBar',
              color: s.direction === 'LONG' ? '#0ecb81' : '#f6465d',
              shape: s.direction === 'LONG' ? 'arrowUp' : 'arrowDown',
              text: s.direction === 'LONG' ? 'SWP↑' : 'SWP↓',
            });
          }
          const whEvents = (panel.tfData.structure?.whale_reversals?.events || []).slice(-5);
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
          const markers = Array.from(byKey.values()).sort((a, b) => a.time - b.time);
          panel.candleSeries.setMarkers(markers);
        } else {
          panel.candleSeries.setMarkers([]);
        }

        // Clear old Play priceLines
        for (const pl of panel.priceLines) {
          panel.candleSeries.removePriceLine(pl);
        }
        panel.priceLines = [];

        const panelVerdict =
          panel.tf === '1h' && this.snapshot.verdict_1h ? this.snapshot.verdict_1h : this.snapshot.verdict;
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
                : `${pinned ? 'PIN' : this.selectedPlay} MARK SL`;
            const lines = [];
            if (hasDeepE2) {
              // Inverted Ladder: E1 (60% Core) at entryPx, E2 (40% Deep Zone) deeper toward SL
              lines.push({ price: entryPx, color: '#f0b90b', title: `${pinned ? 'PIN' : this.selectedPlay} E1 (60%)`, style: LightweightCharts.LineStyle.Solid });
              lines.push({ price: e2Px, color: '#38bdf8', title: 'E2 (40% Deep)', style: LightweightCharts.LineStyle.Dotted });
            } else if (hasLegacyE1) {
              // Legacy Ladder fallback
              lines.push({ price: e1Px, color: '#38bdf8', title: 'E1 (40%)', style: LightweightCharts.LineStyle.Dotted });
              lines.push({ price: entryPx, color: '#f0b90b', title: 'E2 (60%)', style: LightweightCharts.LineStyle.Solid });
            } else {
              lines.push({ price: entryPx, color: '#f0b90b', title: `${pinned ? 'PIN' : this.selectedPlay} ENTRY`, style: LightweightCharts.LineStyle.Solid });
            }
            lines.push(
              { price: slPx, color: '#f6465d', title: slLbl, style: LightweightCharts.LineStyle.Dashed },
              { price: Number(play.tp1 || 0), color: '#0ecb81', title: `${pinned ? 'PIN' : this.selectedPlay} TP1 (50%)`, style: LightweightCharts.LineStyle.Dotted },
              { price: Number(play.tp2 || 0), color: '#00e676', title: `${pinned ? 'PIN' : this.selectedPlay} TP2`, style: LightweightCharts.LineStyle.Dashed }
            );
            if (pinned && play.runner_enabled && Number(play.tp3 || 0) > 0) {
              lines.push({ price: Number(play.tp3), color: '#a855f7', title: '🚀 TP3 RUNNER (25%)', style: LightweightCharts.LineStyle.Dotted });
            }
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
            this._drawOverlay(panel);
          }
        }
      });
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

      // Dynamically query right price axis & bottom time axis widths so 6-8 decimal meme coins never clip
      const axisRightW = Math.max(64, Number(panel.chart.priceScale('right')?.width?.() || 64));
      const axisBotH = Math.max(26, Number(panel.chart.timeScale()?.height?.() || 26));
      const plotW = Math.max(0, width - axisRightW);
      const plotH = Math.max(0, height - axisBotH);
      ctx.beginPath();
      ctx.rect(0, 0, plotW, plotH);
      ctx.clip();

      const series = panel.candleSeries;
      const timeScale = panel.chart.timeScale();
      const prec = this.snapshot.meta?.pricePrecision ?? 4;

      // 0. Institutional Buy/Sell Volume Profile (POC, 70% VAH/VAL, HVN/LVN)
      if (this.toggles.vp && panel.tfData.structure?.volume_profile) {
        SmcVpRenderer.drawVolumeProfile(
          ctx,
          series,
          timeScale,
          panel.tfData.structure.volume_profile,
          plotW,
          plotH,
          prec
        );
      }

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

      // 2b. Institutional Order Blocks (Bullish OB / Bearish OB / Breaker Blocks + 50% Equilibrium)
      if (this.toggles.ob && panel.tfData.structure?.order_blocks) {
        SmcVpRenderer.drawOrderBlocks(ctx, series, timeScale, panel.tfData.structure.order_blocks, plotW, plotH);
      }

      // 3. BOS / CHoCH Structural Break Segments + Swept Liquidity Rays & Whale Reversal Highlights
      if (this.toggles.smc && panel.tfData.structure?.sweeps) {
        SmcVpRenderer.drawLiquiditySweeps(ctx, series, timeScale, panel.tfData.structure.sweeps, plotW, plotH);
      }
      if (this.toggles.smc && panel.tfData.structure?.whale_reversals) {
        SmcVpRenderer.drawWhaleReversals(ctx, series, timeScale, panel.tfData.structure.whale_reversals, plotW, plotH);
      }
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
            let stepDir = isShortLiq ? -12 : 12;
            let guard = 0;
            while (rightUsedYs.some((uy) => Math.abs(uy - ry) < 12) && guard < 12) {
              ry += stepDir;
              if (ry < 11) {
                ry = Math.max(11, yMid + 10);
                stepDir = 12;
              } else if (ry > plotH - 6) {
                ry = Math.min(plotH - 6, yMid - 12);
                stepDir = -12;
              }
              guard += 1;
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

      // 5. Institutional Reference Levels (PDH / PDL / PWH / PWL / Session VWAP ±2σ / Trapped OI)
      const inst = this.snapshot.verdict?.institutional_intel || {};
      const macRef = this.snapshot.macro || {};
      const sum = panel.tfData.summary || {};
      const refLines = [
        { px: Number(inst.pdh_pdl?.pdh || inst.pdh || macRef.pdh || 0), lbl: 'PDH', col: 'rgba(250, 204, 21, 0.72)' },
        { px: Number(inst.pdh_pdl?.pdl || inst.pdl || macRef.pdl || 0), lbl: 'PDL', col: 'rgba(250, 204, 21, 0.72)' },
        { px: Number(inst.weekly_levels?.pwh || inst.pwh || macRef.pwh || 0), lbl: 'PWH', col: 'rgba(168, 85, 247, 0.75)' },
        { px: Number(inst.weekly_levels?.pwl || inst.pwl || macRef.pwl || 0), lbl: 'PWL', col: 'rgba(168, 85, 247, 0.75)' },
        { px: Number(sum.vwap_upper_2sd || 0), lbl: 'VWAP +2σ', col: 'rgba(56, 189, 248, 0.50)' },
        { px: Number(sum.vwap_lower_2sd || 0), lbl: 'VWAP -2σ', col: 'rgba(56, 189, 248, 0.50)' },
        { px: Number(inst.avwap || sum.avwap || 0), lbl: '⚓ AVWAP', col: 'rgba(45, 212, 191, 0.80)' },
        { px: Number(inst.trapped_oi_price || 0), lbl: '🪤 TRAPPED OI', col: 'rgba(251, 146, 60, 0.88)' },
      ];
      ctx.save();
      ctx.font = '600 9px JetBrains Mono, monospace';
      const usedRefYs = [];
      for (const rl of refLines) {
        if (!rl.px || rl.px <= 0) continue;
        const ry = series.priceToCoordinate(rl.px);
        if (ry === null || ry < 8 || ry > plotH - 6) continue;
        ctx.strokeStyle = rl.col;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(0, ry);
        ctx.lineTo(plotW, ry);
        ctx.stroke();
        const tag = `${rl.lbl} ${rl.px.toFixed(prec)}`;
        const tw = ctx.measureText(tag).width;
        let lblY = ry;
        let xOff = 6;
        if (usedRefYs.some((uy) => Math.abs(uy - lblY) < 12)) {
          xOff = 98;
          if (usedRefYs.some((uy) => Math.abs(uy - (lblY + 0.1)) < 12 && xOff === 98)) {
            lblY = Math.min(plotH - 6, ry + 11);
          }
        }
        usedRefYs.push(lblY);
        ctx.fillStyle = 'rgba(13, 17, 24, 0.82)';
        ctx.fillRect(xOff, lblY - 10, tw + 6, 11);
        ctx.fillStyle = rl.col;
        ctx.fillText(tag, xOff + 3, lblY - 1);
      }
      ctx.restore();

      // 6. Top-50 Resting Whale Orderbook Bid/Ask Walls
      if (this.toggles.liq && this.snapshot.orderbook_walls) {
        SmcVpRenderer.drawWhaleWalls(ctx, series, this.snapshot.orderbook_walls, plotW, plotH, prec);
      }

      ctx.restore();
    }
  }

  window.PerpPulseCharts = new DualExecutionCharts();
})();
