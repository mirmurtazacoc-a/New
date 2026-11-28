/**
 * Tab 4 Controller: Multi-Slot ($10/Trade) RTX 4060 GPU Auto-Scalp Bot UI
 */
(function () {
  class AutoBotTabUI {
    constructor() {
      this.state = null;
      this.chart = null;
      this.series = null;
      this.initialized = false;
      this.onNotify = null;
    }

    init({ onNotify }) {
      this.onNotify = onNotify;
      if (this.initialized) return;
      this.initialized = true;

      const box = document.getElementById('chart-bot-eq');
      if (box) {
        this.chart = LightweightCharts.createChart(box, {
          autoSize: true,
          layout: {
            background: { type: 'solid', color: '#131720' },
            textColor: '#848e9c',
            fontSize: 10,
            fontFamily: 'JetBrains Mono, monospace',
          },
          grid: {
            vertLines: { color: 'rgba(38, 46, 61, 0.35)' },
            horzLines: { color: 'rgba(38, 46, 61, 0.35)' },
          },
          rightPriceScale: { borderColor: '#262e3d' },
          timeScale: { borderColor: '#262e3d', timeVisible: true },
        });
        this.series = this.chart.addAreaSeries({
          lineColor: '#f0b90b',
          topColor: 'rgba(240, 185, 11, 0.28)',
          bottomColor: 'rgba(240, 185, 11, 0.02)',
          lineWidth: 2,
        });
      }

      document.getElementById('btn-mode-paper')?.addEventListener('click', () => this.switchMode('PAPER'));
      document.getElementById('btn-mode-live')?.addEventListener('click', () => this.switchMode('LIVE'));
      document.getElementById('btn-bot-toggle')?.addEventListener('click', () => this.toggleBot());
      document.getElementById('btn-bot-kill')?.addEventListener('click', () => this.triggerKillSwitch());
      document.getElementById('btn-bot-reset')?.addEventListener('click', () => this.resetPaperWallet());
      document.getElementById('btn-bot-save-cfg')?.addEventListener('click', () => this.saveSettings());
      document.getElementById('btn-bot-ml-train')?.addEventListener('click', () => this.triggerMlRetrain());
    }

    async triggerMlRetrain() {
      const btn = document.getElementById('btn-bot-ml-train');
      if (btn) {
        btn.disabled = true;
        btn.textContent = 'Training...';
      }
      try {
        const res = await fetch('/api/ml/train', { method: 'POST' });
        const out = await res.json();
        if (out.autobot) this.update(out.autobot);
        if (out.predictions && window.PerpPulsePredictionsTab) window.PerpPulsePredictionsTab.update(out.predictions);
        if (this.onNotify) {
          this.onNotify(`Self-Learning AI v${out.ml_model?.model_version || 1} retrained on ${out.ml_model?.total_samples || 0} resolved trades.`);
        }
      } catch (err) {
        console.error('Bot ML retrain error:', err);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = '↻ Retrain Now';
        }
      }
    }

    onTabReveal() {
      this.init({ onNotify: this.onNotify });
      requestAnimationFrame(() => {
        this.chart?.timeScale().fitContent();
      });
    }

    async switchMode(mode) {
      if (mode === 'LIVE' && !this.state?.api_keys_configured) {
        if (this.onNotify) {
          this.onNotify('Add BINANCE_API_KEY and BINANCE_API_SECRET to .env first before arming LIVE mode.');
        }
        return;
      }
      try {
        const res = await fetch('/api/autobot/toggle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: false, mode }),
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          if (this.onNotify) this.onNotify(data.error || 'Mode switch failed');
          return;
        }
        this.update(data);
      } catch (err) {
        console.error('AutoBot mode switch error:', err);
      }
    }

    async toggleBot() {
      const nextEnabled = !(this.state?.is_running);
      try {
        await this.saveSettings(true);
        const res = await fetch('/api/autobot/toggle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: nextEnabled, mode: this.state?.mode || 'PAPER' }),
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          if (this.onNotify) this.onNotify(data.error || 'Could not start Multi-$10 Bot');
          return;
        }
        this.update(data);
      } catch (err) {
        console.error('AutoBot toggle error:', err);
      }
    }

    async closeSingleSlot(symbol) {
      try {
        const res = await fetch('/api/autobot/close-slot', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ symbol }),
        });
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Close slot error:', err);
      }
    }

    async triggerKillSwitch() {
      try {
        const res = await fetch('/api/autobot/kill', { method: 'POST' });
        const data = await res.json();
        this.update(data);
        if (this.onNotify) this.onNotify('EMERGENCY KILL SWITCH: All $10 slots flattened & bot stopped.');
      } catch (err) {
        console.error('Kill switch failed:', err);
      }
    }

    async resetPaperWallet() {
      try {
        await this.saveSettings(true);
        const res = await fetch('/api/autobot/reset-paper', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({}),
        });
        const data = await res.json();
        this.update(data);
      } catch (err) {
        console.error('Reset wallet failed:', err);
      }
    }

    async saveSettings(silent = false) {
      const payload = {
        max_concurrent_slots: parseInt(document.getElementById('bot-cfg-slots')?.value || '5', 10),
        slot_size_usd: parseFloat(document.getElementById('bot-cfg-slotusd')?.value || '10'),
        risk_pct: parseFloat(document.getElementById('bot-cfg-risk')?.value || '2.0'),
        max_leverage: parseInt(document.getElementById('bot-cfg-lev')?.value || '3', 10),
        min_grade: document.getElementById('bot-cfg-grade')?.value || 'A',
        daily_loss_limit_usd: parseFloat(document.getElementById('bot-cfg-dailyloss')?.value || '3.50'),
        bnb_discount: !!document.getElementById('bot-cfg-bnb')?.checked,
      };
      try {
        const res = await fetch('/api/autobot/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        this.update(data);
        if (!silent && this.onNotify) this.onNotify('Applied Multi-$10 Slot & GPU Hunter rules.');
      } catch (err) {
        console.error('Save settings error:', err);
      }
    }

    update(data) {
      if (!data) return;
      this.init({ onNotify: this.onNotify });
      const firstLoad = !this.state;
      this.state = data;

      const openList = data.open_trades || [];
      const maxSlots = data.max_slots || 5;
      const slotUsd = data.slot_size_usd || 10;

      // Top Nav Pill
      const navSt = document.getElementById('nav-bot-state');
      if (navSt) {
        navSt.textContent = data.is_running ? `${openList.length}/${maxSlots}` : 'IDLE';
      }

      document.getElementById('btn-mode-paper')?.classList.toggle('active', data.mode === 'PAPER');
      document.getElementById('btn-mode-live')?.classList.toggle('active', data.mode === 'LIVE');

      // GPU Badge
      const gpu = data.gpu || {};
      const gpuBadge = document.getElementById('bot-gpu-badge');
      if (gpuBadge) {
        const shortGpu = (gpu.device_name || 'GPU').replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '');
        gpuBadge.textContent = gpu.gpu_enabled
          ? `⚡ ${shortGpu} CUDA (${gpu.last_batch_ms || 0}ms)`
          : `CPU Vec (${gpu.last_batch_ms || 0}ms)`;
        gpuBadge.className = 'chip-v mono ' + (gpu.gpu_enabled ? 'badge-bull' : 'badge-neutral');
      }

      const keysEl = document.getElementById('bot-keys-badge');
      if (keysEl) {
        keysEl.textContent = data.api_keys_configured ? 'LIVE KEYS READY' : 'PAPER MODE';
        keysEl.className = 'chip-v mono ' + (data.api_keys_configured ? 'badge-bull' : 'badge-neutral');
      }

      const engEl = document.getElementById('bot-engine-badge');
      if (engEl) {
        engEl.textContent = data.halt_reason
          ? data.halt_reason
          : data.is_running
          ? `HUNTING (${openList.length}/${maxSlots} OPEN)`
          : 'PAUSED';
        engEl.className =
          'chip-v mono ' + (data.halt_reason ? 'badge-bear' : data.is_running ? 'badge-bull' : 'badge-neutral');
      }

      const armBtn = document.getElementById('btn-bot-toggle');
      if (armBtn) {
        armBtn.textContent = data.is_running ? '⏸ Pause Multi-$10 Bot' : `▶ Start ${data.mode} Multi-$10 Bot`;
        armBtn.classList.toggle('running', !!data.is_running);
      }

      // KPIs
      const liveEq = Number(data.live_total_equity ?? data.current_equity ?? 0);
      document.getElementById('bot-kpi-equity').textContent = `$${liveEq.toFixed(2)}`;
      document.getElementById('bot-kpi-slots').textContent = `${openList.length} / ${maxSlots} ($${slotUsd} ea)`;

      const totalNet = Number(data.net_pnl_usd || 0) + Number(data.open_unrealized_pnl_usd || 0);
      const pnlPct = Number(data.net_pnl_pct || 0);
      const pnlEl = document.getElementById('bot-kpi-pnl');
      pnlEl.textContent = `${totalNet >= 0 ? '+' : ''}$${totalNet.toFixed(3)} (${pnlPct >= 0 ? '+' : ''}${pnlPct.toFixed(1)}%)`;
      pnlEl.className = 'kpi-big mono ' + (totalNet > 0 ? 'bull-txt' : totalNet < 0 ? 'bear-txt' : '');

      const wrStr = data.win_rate_pct !== null ? ` (${data.win_rate_pct}%)` : '';
      document.getElementById('bot-kpi-wr').textContent = `${data.wins}W - ${data.losses}L${wrStr}`;

      document.getElementById('bot-kpi-gpu-ms').textContent = `${gpu.last_batch_ms || 0} ms (${gpu.last_coins_scanned || 0}c)`;
      document.getElementById('bot-kpi-pairs').textContent = `${data.eligible_micro_pairs || 0} pairs`;

      // Self-Learning AI Telemetry on Auto-Bot Tab
      const ml = data.ml_model;
      if (ml) {
        const m = ml.metrics || {};
        const mlBadge = document.getElementById('bot-ml-badge');
        if (mlBadge) {
          mlBadge.textContent = `AI v${ml.model_version || 1} • ${ml.promoted_linear ? 'CALIBRATED' : 'BAYES'}`;
          mlBadge.className = 'trap-pill mono ' + (ml.promoted_linear ? 'clear' : 'info');
        }
        const setTxt = (id, v) => {
          const el = document.getElementById(id);
          if (el) el.textContent = v;
        };
        setTxt('bot-ml-samples', `${ml.total_samples || 0} trades`);
        setTxt('bot-ml-brier', m.val_brier_score !== undefined ? Number(m.val_brier_score).toFixed(3) : '—');
        setTxt('bot-ml-mae', m.val_expected_r_mae !== undefined ? `${Number(m.val_expected_r_mae).toFixed(2)}R` : '—');
        const qMap = ml.quarantined_symbols || {};
        const qArchMap = ml.quarantined_archetypes || {};
        const qKeys = Object.keys(qMap);
        const qArchKeys = Object.keys(qArchMap);
        setTxt('bot-ml-quar', `${qKeys.length}c / ${qArchKeys.length}a`);
        const qListEl = document.getElementById('bot-ml-quar-list');
        if (qListEl) {
          const best = (ml.top_symbols || [])
            .slice(0, 3)
            .map((s) => `${s.symbol.replace('USDT', '')} (${s.wins}W-${s.losses}L)`)
            .join(', ');
          const blockedItems = [
            ...qKeys.slice(0, 3).map((k) => `${k.replace('USDT', '')} [${qMap[k].split(' ')[0]}]`),
            ...qArchKeys.slice(0, 2),
          ];
          const blocked = blockedItems.length ? blockedItems.join(', ') : 'None';
          qListEl.innerHTML = `<span class="bull-txt">Favored: ${best || 'Scanning'}</span> • <span class="bear-txt">Quarantined: ${blocked}</span>`;
        }
      }

      if (firstLoad && data.settings) {
        document.getElementById('bot-cfg-slots').value = data.settings.max_concurrent_slots;
        document.getElementById('bot-cfg-slotusd').value = data.settings.slot_size_usd;
        document.getElementById('bot-cfg-risk').value = data.settings.risk_pct;
        document.getElementById('bot-cfg-lev').value = String(data.settings.max_leverage);
        document.getElementById('bot-cfg-grade').value = data.settings.min_grade;
        document.getElementById('bot-cfg-dailyloss').value = data.settings.daily_loss_limit_usd;
        document.getElementById('bot-cfg-bnb').checked = !!data.settings.bnb_discount;
      }

      // Render Multi-Slot Concurrent Active Trades Grid
      const posBadge = document.getElementById('bot-pos-badge');
      const posBody = document.getElementById('bot-pos-body');
      posBadge.textContent = `${openList.length} / ${maxSlots} SLOTS ACTIVE`;
      posBadge.className = 'trap-pill ' + (openList.length > 0 ? 'info' : 'clear');

      if (!openList.length) {
        posBody.innerHTML = `<div class="muted" style="grid-column:1/-1;padding:6px 0">
          ${data.is_running ? 'RTX 4060 GPU Scanner is evaluating all 516+ $5-min-notional pairs every 5s to deploy $10 slots...' : 'Click "▶ Start PAPER Multi-$10 Bot" to deploy multiple $10 scalping slots simultaneously across Binance Futures.'}
        </div>`;
      } else {
        posBody.innerHTML = openList
          .map((ot) => {
            const p = ot.price_precision ?? 4;
            const uPnl = Number(ot.unrealized_pnl_usd || 0);
            const uR = Number(ot.unrealized_r || 0);
            const cls = uPnl > 0.005 ? 'in-profit' : uPnl < -0.005 ? 'in-loss' : '';
            const stTag = ot.trailing_active
              ? 'TRAIL LOCKED'
              : ot.be_locked
              ? 'BE LOCKED'
              : ot.status.replace('_', ' ');

            return `<div class="slot-pos-card ${cls}">
              <div class="slot-top-row mono">
                <div>
                  <strong>${ot.symbol}</strong>
                  <span class="side-tag ${ot.side === 'LONG' ? 'bull' : 'bear'}">${ot.side} ${ot.leverage}x</span>
                  <span class="muted">$${ot.slot_usd || 10} Slot</span>
                </div>
                <strong class="${uPnl >= 0 ? 'bull-txt' : 'bear-txt'}">${uPnl >= 0 ? '+' : ''}$${uPnl.toFixed(3)} (${uR >= 0 ? '+' : ''}${uR}R)</strong>
              </div>
              <div class="slot-mid-grid mono">
                <div><span class="muted">In→Live:</span> ${Number(ot.fill_price || ot.entry_price).toFixed(p)} → ${Number(ot.live_price || 0).toFixed(p)}</div>
                <div><span class="muted">SL:</span> <span class="bear-txt">${Number(ot.stop_loss).toFixed(p)}</span></div>
                <div><span class="muted">TP:</span> <span class="bull-txt">${Number(ot.take_profit).toFixed(p)}</span></div>
              </div>
              <div class="slot-top-row">
                <span class="muted mono" style="font-size:9.5px">${stTag} • Notional $${ot.notional_usd}</span>
                <button class="mini-action-btn" data-close-slot="${ot.symbol}">Take Profit / Close</button>
              </div>
            </div>`;
          })
          .join('');

        posBody.querySelectorAll('[data-close-slot]').forEach((btn) => {
          btn.addEventListener('click', () => this.closeSingleSlot(btn.dataset.closeSlot));
        });
      }

      // Equity Curve
      if (this.series && Array.isArray(data.equity_curve)) {
        const dedup = new Map();
        for (const pt of data.equity_curve) {
          dedup.set(Number(pt.time), Number(pt.value));
        }
        const pts = Array.from(dedup.entries())
          .sort((a, b) => a[0] - b[0])
          .map(([time, value]) => ({ time, value }));
        if (pts.length) this.series.setData(pts);
      }

      // Closed History Table
      const histBody = document.getElementById('bot-history-tbody');
      const hist = data.trade_history || [];
      if (histBody) {
        if (!hist.length) {
          histBody.innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:14px">Open $10 slots will appear here automatically as Take-Profit or Trailing Profit Locks close them.</td></tr>`;
        } else {
          histBody.innerHTML = hist
            .map((t) => {
              const net = Number(t.net_pnl_usd || 0);
              return `<tr>
                <td class="mono"><strong>${t.symbol}</strong></td>
                <td><span class="side-tag ${t.side === 'LONG' ? 'bull' : 'bear'}">${t.side} ${t.leverage}x</span></td>
                <td class="num">${t.entry_price} → ${t.exit_price}</td>
                <td class="num muted">$${Number(t.fees_usd || 0).toFixed(3)}</td>
                <td class="num ${net >= 0 ? 'bull-txt' : 'bear-txt'}"><strong>${net >= 0 ? '+' : ''}$${net.toFixed(3)}</strong></td>
                <td class="muted">${t.reason}</td>
              </tr>`;
            })
            .join('');
        }
      }

      // Decision Log
      const logBox = document.getElementById('bot-decision-log');
      const logs = data.decision_log || [];
      if (logBox) {
        logBox.innerHTML = logs.length
          ? logs
              .map((l) => {
                const tm = new Date(l.ts_ms).toLocaleTimeString();
                return `<div class="bot-log-item ${l.level}"><span class="muted">[${tm}]</span> ${l.message}</div>`;
              })
              .join('')
          : '<div class="muted">GPU Multi-$10 Bot ready.</div>';
      }
    }
  }

  window.PerpPulseAutoBotTab = new AutoBotTabUI();
})();
