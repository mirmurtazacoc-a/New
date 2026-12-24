/**
 * Tab 3 Controller: Market-Wide A+ Predicted Trades Feed & Live Entry -> TP1 (BE) -> TP2 / SL Tracker
 */
(function () {
  class PredictionsTabUI {
    constructor() {
      this.payload = null;
      this.filter = 'ALL';
      this.onOpenSetup = null;
    }

    init({ onOpenSetup }) {
      this.onOpenSetup = onOpenSetup;

      document.querySelectorAll('#pred-filter-bar .pf-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('#pred-filter-bar .pf-btn').forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.filter = btn.dataset.pf || 'ALL';
          this.render();
        });
      });

      const scanBtn = document.getElementById('btn-pred-rescan');
      scanBtn?.addEventListener('click', async () => {
        scanBtn.disabled = true;
        scanBtn.textContent = 'Scanning...';
        try {
          const res = await fetch('/api/predictions/scan', { method: 'POST' });
          const data = await res.json();
          this.update(data);
        } catch (err) {
          console.error('Manual prediction scan failed:', err);
        } finally {
          scanBtn.disabled = false;
          scanBtn.textContent = '↻ Scan Market Now';
        }
      });

      const trainBtn = document.getElementById('btn-pred-ml-train');
      trainBtn?.addEventListener('click', async () => {
        trainBtn.disabled = true;
        trainBtn.textContent = 'Training...';
        try {
          const res = await fetch('/api/ml/train', { method: 'POST' });
          const out = await res.json();
          if (out.predictions) this.update(out.predictions);
          if (out.autobot && window.PerpPulseAutoBotTab) window.PerpPulseAutoBotTab.update(out.autobot);
        } catch (err) {
          console.error('Manual ML retrain failed:', err);
        } finally {
          trainBtn.disabled = false;
          trainBtn.textContent = '↻ Train AI';
        }
      });

      const saveSizeBtn = document.getElementById('btn-man-save');
      saveSizeBtn?.addEventListener('click', async () => {
        const eq = Number(document.getElementById('man-equity-inp')?.value || 1000);
        const rk = Number(document.getElementById('man-risk-inp')?.value || 1.0);
        saveSizeBtn.disabled = true;
        try {
          const res = await fetch('/api/manual/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ equity_usd: eq, risk_pct: rk }),
          });
          const data = await res.json();
          this.update(data);
        } catch (err) {
          console.error('Save manual sizing failed:', err);
        } finally {
          saveSizeBtn.disabled = false;
        }
      });

      const whToggle = document.getElementById('btn-man-webhook-toggle');
      const whDrawer = document.getElementById('man-webhook-drawer');
      whToggle?.addEventListener('click', () => {
        whDrawer?.classList.toggle('hidden');
      });

      const saveWhBtn = document.getElementById('btn-man-save-wh');
      saveWhBtn?.addEventListener('click', async () => {
        const dUrl = document.getElementById('man-discord-url')?.value || '';
        const tgTok = document.getElementById('man-tg-token')?.value || '';
        const tgChat = document.getElementById('man-tg-chat')?.value || '';
        const body = { discord_webhook_url: dUrl, telegram_chat_id: tgChat };
        if (tgTok.trim()) body.telegram_bot_token = tgTok.trim();
        const res = await fetch('/api/manual/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        this.update(data);
        whDrawer?.classList.add('hidden');
      });

      const testWhBtn = document.getElementById('btn-man-test-wh');
      testWhBtn?.addEventListener('click', async () => {
        await fetch('/api/manual/test-alert', { method: 'POST' });
      });
    }

    update(data) {
      if (!data) return;
      this.payload = data;
      const st = data.stats || {};

      // Top nav badge
      const navCnt = document.getElementById('nav-pred-count');
      if (navCnt) navCnt.textContent = st.active_signals ?? 0;

      const view = document.getElementById('tab-predictions-view');
      if (view && view.classList.contains('hidden')) return;

      // Scoreboard strip
      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setTxt('pred-stat-active', st.active_signals ?? 0);
      setTxt('pred-stat-aplus', st.a_plus_count ?? 0);
      setTxt('pred-stat-intrade', st.in_trade_count ?? 0);

      const openR = Number(st.open_unrealized_r || 0);
      const openEl = document.getElementById('pred-stat-openr');
      if (openEl) {
        openEl.textContent = `${openR >= 0 ? '+' : ''}${openR.toFixed(2)}R`;
        openEl.className = 'chip-v mono ' + (openR >= 0 ? 'bull-txt' : 'bear-txt');
      }

      setTxt(
        'pred-stat-wr',
        st.verified_win_rate_pct !== null && st.verified_win_rate_pct !== undefined
          ? `${st.verified_win_rate_pct}% (${st.resolved_count})`
          : `Calibrating (${st.in_trade_count || 0} live)`
      );

      const cumR = Number(st.cumulative_realized_r || 0);
      const cumEl = document.getElementById('pred-stat-cumr');
      if (cumEl) {
        cumEl.textContent = `${cumR >= 0 ? '+' : ''}${cumR.toFixed(2)}R`;
        cumEl.className = 'chip-v mono ' + (cumR >= 0 ? 'bull-txt' : 'bear-txt');
      }

      if (data.last_scan_ms) {
        const d = new Date(data.last_scan_ms);
        setTxt('pred-last-scan', `Updated ${d.toLocaleTimeString()}`);
      }

      this._renderBreadthAndPortfolio(data.market_breadth, data.manual_portfolio);
      this._renderAttribution(data.attribution);
      this._renderMlTelemetry(data.ml_model);
      this.render();
    }

    _renderBreadthAndPortfolio(breadth, port) {
      if (breadth) {
        const bEl = document.getElementById('pred-breadth-badge');
        const gEl = document.getElementById('pred-breadth-guide');
        if (bEl) {
          bEl.textContent = breadth.badge || '🌐 BREADTH';
          bEl.className =
            'smc-mini-tag mono ' +
            (breadth.regime === 'BULL_TREND_DAY'
              ? 'badge-bull'
              : breadth.regime === 'BEAR_TREND_DAY' || breadth.regime === 'LIQUIDATION_CASCADE_DAY'
              ? 'badge-bear'
              : 'badge-neutral');
        }
        if (gEl) gEl.textContent = breadth.guidance || '';
      }
      if (port) {
        const eqInp = document.getElementById('man-equity-inp');
        const rkInp = document.getElementById('man-risk-inp');
        if (eqInp && document.activeElement !== eqInp) eqInp.value = port.equity_usd ?? 1000;
        if (rkInp && document.activeElement !== rkInp) rkInp.value = port.risk_pct ?? 1.0;

        const myCnt = document.getElementById('pred-my-cnt');
        if (myCnt) myCnt.textContent = port.tracked_open_count ?? 0;

        const heatVal = document.getElementById('man-heat-val');
        const heatSub = document.getElementById('man-heat-sub');
        const heatPill = document.getElementById('man-heat-pill');
        if (heatVal) heatVal.textContent = `${Number(port.open_heat_pct || 0).toFixed(1)}% ($${Number(port.open_heat_usd || 0).toFixed(0)})`;
        if (heatSub) {
          const bePart = port.risk_free_locked_count > 0 ? ` + ${port.risk_free_locked_count} BE-free` : '';
          heatSub.textContent = `${port.at_risk_count || 0} at risk${bePart}`;
        }
        if (heatPill) heatPill.classList.toggle('hot', Boolean(port.warning));

        const warnEl = document.getElementById('man-heat-warning');
        if (warnEl) {
          if (port.warning) {
            warnEl.textContent = port.warning;
            warnEl.classList.remove('hidden');
          } else {
            warnEl.classList.add('hidden');
          }
        }
        const dInp = document.getElementById('man-discord-url');
        const cInp = document.getElementById('man-tg-chat');
        if (dInp && document.activeElement !== dInp && port.discord_webhook_url) dInp.value = port.discord_webhook_url;
        if (cInp && document.activeElement !== cInp && port.telegram_chat_id) cInp.value = port.telegram_chat_id;
      }
    }

    _renderAttribution(attr) {
      const box = document.getElementById('pred-attr-body');
      if (!box || !attr) return;
      const archs = (attr.by_archetype || []).slice(0, 3);
      const sess = (attr.by_session || []).slice(0, 2);
      const tfs = attr.by_timeframe || [];
      if (!archs.length && !sess.length) {
        box.innerHTML = `<div class="muted">Collecting resolved clean-epoch trades...</div>`;
        return;
      }
      const fmtRow = (tag, r) => {
        const cls = r.net_r > 0 ? 'bull-txt' : r.net_r < 0 ? 'bear-txt' : 'muted';
        return `<div class="attr-row">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${tag} <strong>${r.label}</strong></span>
          <span class="${cls}">${r.win_rate_pct}% (${r.wins}W-${r.losses}L) <strong>${r.net_r >= 0 ? '+' : ''}${r.net_r}R</strong></span>
        </div>`;
      };
      box.innerHTML = [
        ...archs.map((r) => fmtRow('🏆', r)),
        ...sess.map((r) => fmtRow('🕒', r)),
        ...tfs.map((r) => fmtRow('⏱️', r)),
      ].join('');
    }

    _renderMlTelemetry(ml) {
      if (!ml) return;
      const m = ml.metrics || {};
      const badge = document.getElementById('pred-ml-badge');
      if (badge) {
        badge.textContent = `v${ml.model_version || 1} • ${ml.promoted_linear ? 'L2 + BAYES ACTIVE' : 'BAYES GUARDED'}`;
        badge.className = 'trap-pill mono ' + (ml.promoted_linear ? 'clear' : 'info');
      }
      const setEl = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      setEl('pred-ml-samples', `${ml.total_samples || 0} (${m.train_samples || 0}T/${m.val_samples || 0}V)`);
      if (m.val_brier_score !== undefined) {
        const lift = Number(m.brier_lift_vs_baseline || 0);
        setEl('pred-ml-brier', `${Number(m.val_brier_score).toFixed(3)} (${lift >= 0 ? '↓' : '↑'}${Math.abs(lift).toFixed(3)})`);
      }
      setEl('pred-ml-topwr', m.val_top_half_win_rate_pct !== undefined ? `${m.val_top_half_win_rate_pct}%` : '—');
      const qSyms = Object.keys(ml.quarantined_symbols || {});
      const qArchs = Object.keys(ml.quarantined_archetypes || {});
      setEl('pred-ml-quar', `${qSyms.length}c / ${qArchs.length}a`);

      const featBox = document.getElementById('pred-ml-features');
      if (featBox) {
        const topF = (m.feature_importances || []).slice(0, 4);
        featBox.innerHTML = topF
          .map((f) => {
            const w = Number(f.log_odds_weight || 0);
            const cls = w >= 0 ? 'pos' : 'neg';
            return `<span class="ml-feat-pill ${cls}" title="Standardized Log-Odds Weight: ${w.toFixed(3)} | E[R] Weight: ${Number(f.expected_r_weight || 0).toFixed(3)}">${f.label} ${w >= 0 ? '+' : ''}${w.toFixed(2)}</span>`;
          })
          .join('');
      }

      const sliceBox = document.getElementById('pred-ml-slices');
      if (sliceBox) {
        const bestSym = (ml.top_symbols || [])
          .slice(0, 3)
          .map((s) => `${s.symbol.replace('USDT', '')} (${Math.round(s.posterior_win_prob * 100)}%)`)
          .join(', ');
        const blockedParts = [
          ...qSyms.slice(0, 3).map((x) => x.replace('USDT', '')),
          ...qArchs.slice(0, 2),
        ];
        const qTxt = blockedParts.length ? `Blocked: ${blockedParts.join(', ')}` : '0 slices quarantined';
        sliceBox.innerHTML = `<span class="bull-txt">Top Edge: ${bestSym || 'Calibrating'}</span> • <span class="bear-txt">${qTxt}</span>`;
      }
    }

    render() {
      const grid = document.getElementById('pred-cards-grid');
      const ledgerBody = document.getElementById('pred-ledger-tbody');
      if (!grid || !ledgerBody || !this.payload) return;

      const active = this.payload.active_signals || [];
      const resolved = this.payload.resolved_signals || [];

      const filtered = active.filter((s) => {
        if (this.filter === 'MY_TRADES') return Boolean(s.is_tracked);
        if (this.filter === 'TOP_GRADES') return s.grade === 'A+' || s.grade === 'A';
        if (this.filter === 'ACTIONABLE_NOW')
          return ['ENTER_NOW', 'IN_TRADE', 'TP1_LOCKED', 'TP2_RUNNER'].includes(s.lifecycle);
        if (this.filter === '15m') return s.timeframe === '15m';
        if (this.filter === '5m') return s.timeframe === '5m';
        return true;
      });

      if (!filtered.length) {
        grid.innerHTML = `<div class="sidebar-card" style="grid-column: 1 / -1; text-align:center; padding:26px;">
          <div style="font-size:13px;font-weight:700;color:#f0b90b">${this.filter === 'MY_TRADES' ? 'No Manually Tracked Trades Yet' : 'Scanning Active Binance Movers for High-Conviction Setups...'}</div>
          <div class="muted" style="margin-top:6px">${this.filter === 'MY_TRADES' ? 'Click "📌 I Took This" on any signal card you open on Binance to get live TP1 / BE / Ratchet / Cancel alerts.' : 'Click "↻ Scan Market Now" or switch filter to "All Ranked" to view incoming A+ / A walk-forward setups.'}</div>
        </div>`;
      } else {
        grid.innerHTML = filtered.map((s) => this._renderCardHtml(s)).join('');
        grid.querySelectorAll('[data-open-sig]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const id = btn.dataset.openSig;
            const sig = active.find((x) => x.id === id);
            if (sig && this.onOpenSetup) this.onOpenSetup(sig);
          });
        });
        grid.querySelectorAll('[data-track-sig]').forEach((btn) => {
          btn.addEventListener('click', async () => {
            const id = btn.dataset.trackSig;
            btn.disabled = true;
            try {
              const res = await fetch('/api/manual/track', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ signal_id: id }),
              });
              const out = await res.json();
              this.update(out);
            } catch (err) {
              console.error('Track toggle error:', err);
            } finally {
              btn.disabled = false;
            }
          });
        });
      }

      // Render Right Ledger: Live In-Trade + Armed + Resolved History
      const ledgerRows = [...active, ...resolved];
      if (!ledgerRows.length) {
        ledgerBody.innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:16px">Waiting for initial scan...</td></tr>`;
      } else {
        ledgerBody.innerHTML = ledgerRows
          .map((s) => {
            const p = s.price_precision ?? 4;
            const entryPx = Number(s.fill_price || s.entry_price || 0).toFixed(p);
            const livePx = Number(s.live_price || 0).toFixed(p);
            const slPx = Number(s.active_stop_loss || s.stop_loss || 0).toFixed(p);
            const rawR = s.realized_r_net !== null && s.realized_r_net !== undefined ? s.realized_r_net : s.realized_r;
            const isResolved = rawR !== null && rawR !== undefined;
            const rVal = isResolved ? Number(rawR) : Number(s.unrealized_r || 0);
            const rStr =
              s.lifecycle === 'ARMED' || s.lifecycle === 'ENTER_NOW'
                ? '—'
                : `${rVal >= 0 ? '+' : ''}${rVal.toFixed(2)}R`;
            const rCls = rVal > 0 ? 'bull-txt' : rVal < 0 ? 'bear-txt' : 'muted';

            return `<tr data-ledger-id="${s.id}" data-ledger-sym="${s.symbol}" data-ledger-tab="${s.tab_target}">
              <td class="mono"><strong>${s.symbol}</strong> <span class="muted">${s.timeframe}</span></td>
              <td><span class="side-tag ${s.side === 'LONG' ? 'bull' : 'bear'}">${s.side}</span></td>
              <td><span class="lc-pill ${s.lifecycle}">${s.lifecycle.replace('_', ' ')}</span></td>
              <td class="num">${entryPx}</td>
              <td class="num">${livePx}<div class="muted" style="font-size:9px">SL ${slPx}</div></td>
              <td class="num ${rCls}"><strong>${rStr}</strong></td>
            </tr>`;
          })
          .join('');

        ledgerBody.querySelectorAll('tr[data-ledger-id]').forEach((tr) => {
          tr.addEventListener('click', () => {
            const sid = tr.dataset.ledgerId;
            const sig = ledgerRows.find((x) => x.id === sid);
            if (sig && this.onOpenSetup) this.onOpenSetup(sig);
          });
        });
      }
    }

    _renderCardHtml(s) {
      const p = s.price_precision ?? 4;
      const gradeCls = s.grade === 'A+' ? 'aplus' : s.grade === 'A' ? 'a' : 'b';
      const cardBorder = s.grade === 'A+' ? 'grade-aplus' : s.grade === 'A' ? 'grade-a' : '';
      const wf = s.walk_forward || {};
      const wf90 = s.walk_forward_90d || {};
      const cap = s.capital_context || {};
      const wf90Part =
        wf90 && wf90.sample_trades > 0
          ? ` • 90D: ${wf90.wins}W-${wf90.losses}L (${wf90.win_rate_pct}%)`
          : '';
      const wfTxt =
        wf.sample_trades > 0
          ? `BT: ${wf.wins}W-${wf.losses}L (${wf.win_rate_pct}%)${wf90Part}`
          : wf90 && wf90.sample_trades > 0
          ? `90D BT: ${wf90.wins}W-${wf90.losses}L (${wf90.win_rate_pct}% WR)`
          : 'Bayesian Prior Calibrated';

      const isRatcheted = s.ratchet_stage === 'LOCKED_TP1';
      const isBraked = Boolean(s.velocity_brake_active);
      const lcLabels = {
        ENTER_NOW: isBraked
          ? '🛑 VELOCITY BRAKE • WAIT WICK'
          : s.e1_touched
          ? '⚡ E1 (40%) IN • FILL E2'
          : '⚡ ENTER NOW (IN ZONE)',
        ARMED: isBraked
          ? '🛑 VELOCITY BRAKE • WAIT WICK'
          : s.e1_touched
          ? '⚡ E1 (40%) FILLED • WAIT E2'
          : '🎯 ARMED LIMIT',
        IN_TRADE: `🔥 IN-TRADE (${s.unrealized_r >= 0 ? '+' : ''}${Number(s.unrealized_r).toFixed(2)}R)`,
        TP1_LOCKED: isRatcheted
          ? `🔒 RATCHET @ TP1 (${s.unrealized_r >= 0 ? '+' : ''}${Number(s.unrealized_r).toFixed(2)}R)`
          : `✅ TP1 HIT • SL AT BE (${s.unrealized_r >= 0 ? '+' : ''}${Number(s.unrealized_r).toFixed(2)}R)`,
        TP2_RUNNER: `🚀 TP2 BANKED • 25% RUNNER (${s.unrealized_r >= 0 ? '+' : ''}${Number(s.unrealized_r).toFixed(2)}R)`,
        THESIS_ABORT: '🛡️ THESIS ABORT (EARLY SCRATCH)',
      };
      const lcText = lcLabels[s.lifecycle] || s.lifecycle;

      const reasons = (s.rationale || []).map((r) => `<li>${r}</li>`).join('');
      const lc = s.liquidity_context || {};
      const mg = s.management || {};
      const sLiq = lc.short_liq_above;
      const lLiq = lc.long_liq_below;
      const drawMode = lc.liquidity_draw || 'BALANCED_LIQ_RANGE';
      const drawBadge =
        drawMode === 'SHORT_LIQ_MAGNET_UP'
          ? '<span class="liq-draw-pill UP">🧲 MAGNET ↑ SHORT LIQ</span>'
          : drawMode === 'LONG_LIQ_MAGNET_DOWN'
          ? '<span class="liq-draw-pill DOWN">🧲 MAGNET ↓ LONG LIQ</span>'
          : '<span class="liq-draw-pill RANGE">2-SIDED LIQ</span>';

      const sLiqTxt = sLiq
        ? `${Number(sLiq.price).toFixed(p)} (+${Number(sLiq.distance_pct).toFixed(2)}% • ${sLiq.heat}🔥)`
        : `${Number(s.side === 'LONG' ? s.tp2 : s.stop_loss).toFixed(p)} (Short Stops)`;
      const lLiqTxt = lLiq
        ? `${Number(lLiq.price).toFixed(p)} (${Number(lLiq.distance_pct).toFixed(2)}% • ${lLiq.heat}🔥)`
        : `${Number(s.side === 'SHORT' ? s.tp2 : s.stop_loss).toFixed(p)} (Long Stops)`;

      const obiPart =
        lc.obi !== undefined && lc.obi !== 0
          ? ` • OBI ${lc.obi >= 0 ? '+' : ''}${Number(lc.obi).toFixed(2)} (${lc.obi_state || 'BOOK'})`
          : '';
      const fundPart =
        lc.funding_rate_pct !== undefined
          ? `Fund ${lc.funding_rate_pct >= 0 ? '+' : ''}${Number(lc.funding_rate_pct).toFixed(3)}%`
          : '';
      const slGuardTxt = lc.sl_guard || 'Stop-Hunt Protected ATR Guard';
      const beLockTxt = mg.be_lock_price
        ? `BE Lock @ ${Number(mg.be_lock_price).toFixed(p)}`
        : `TP1 Locks SL → Breakeven`;
      const targetMagTxt = lc.target_magnet || 'Opposing Liquidity Magnet';
      const sq = lc.squeeze_intel;
      const sqRowHtml =
        sq && sq.phase && sq.phase !== 'NEUTRAL'
          ? `<div style="margin-bottom:2px"><span class="sqz-pill ${sq.action_side === 'LONG' ? 'go-long' : 'go-short'}">${sq.badge} (${sq.score})</span> <span class="muted">${sq.reason || ''}</span></div>`
          : '';
      const effOiVal =
        Number(cap.global_oi_usdt || 0) > Number(cap.open_interest_usdt || 0) && Number(cap.venue_count || 1) >= 2
          ? Number(cap.global_oi_usdt)
          : Number(cap.open_interest_usdt || 0);
      const oiVenueLbl =
        Number(cap.global_oi_usdt || 0) > Number(cap.open_interest_usdt || 0) && Number(cap.venue_count || 1) >= 2
          ? `${cap.venue_count}-EX OI`
          : 'OI';
      const capOiTxt =
        effOiVal > 0
          ? `${oiVenueLbl} $${effOiVal >= 1e9 ? (effOiVal / 1e9).toFixed(2) + 'B' : (effOiVal / 1e6).toFixed(1) + 'M'} (${cap.oi_delta_24h_pct >= 0 ? '+' : ''}${Number(cap.oi_delta_24h_pct || 0).toFixed(1)}% 24h)`
          : '';
      const capCycTxt =
        cap.cycle_pos_90d_pct !== undefined && cap.cycle_pos_90d_pct !== null
          ? `90D Cycle: ${Number(cap.cycle_pos_90d_pct).toFixed(0)}%${cap.going_up_from_price ? ` (↑ from ${Number(cap.going_up_from_price).toFixed(p)})` : ''}`
          : '';
      const capRowHtml =
        capOiTxt || capCycTxt
          ? `<div style="margin-bottom:3px;color:#cbd5e1">💰 <strong>${[capOiTxt, capCycTxt].filter(Boolean).join(' • ')}</strong></div>`
          : '';

      const instParts = [];
      if (cap.sector && cap.sector !== 'OTHER' && cap.sector !== 'BTC_ETH') instParts.push(`🏷️ ${cap.sector.replace('_', '/')}`);
      if (cap.alt_rotation_badge) instParts.push(cap.alt_rotation_badge);
      if (cap.cross_ex_badge) instParts.push(cap.cross_ex_badge);
      if (cap.trapped_oi_label) instParts.push(cap.trapped_oi_label);
      if (cap.oi_washout_regime === 'OI_FLUSH_WASHOUT') instParts.push('🐋 OI Washout Confirmed');
      if (cap.oi_quadrant_badge && cap.oi_quadrant !== 'BALANCED_FLOW') instParts.push(cap.oi_quadrant_badge);
      if (cap.spot_perp_label && cap.spot_perp_regime && cap.spot_perp_regime !== 'NEUTRAL') instParts.push(cap.spot_perp_label);
      if (cap.weekly_badge) instParts.push(cap.weekly_badge);
      else if (cap.pdh_sweep_badge) instParts.push(cap.pdh_sweep_badge);
      else if (cap.killzone_badge && (cap.killzone_badge.includes('London') || cap.killzone_badge.includes('NY Open'))) instParts.push(cap.killzone_badge);
      if (cap.vwap_zscore !== undefined && Math.abs(Number(cap.vwap_zscore)) >= 1.8) {
        instParts.push(`VWAP ${Number(cap.vwap_zscore) >= 0 ? '+' : ''}${Number(cap.vwap_zscore).toFixed(1)}σ`);
      }
      if (cap.funding_vel_1h_pct !== undefined && Math.abs(Number(cap.funding_vel_1h_pct)) >= 0.015) {
        instParts.push(`1h ΔFund ${Number(cap.funding_vel_1h_pct) >= 0 ? '+' : ''}${Number(cap.funding_vel_1h_pct).toFixed(3)}%`);
      }
      if (cap.rs_zscore !== undefined && Math.abs(Number(cap.rs_zscore)) >= 0.65) {
        instParts.push(`RS vs BTC ${Number(cap.rs_zscore) >= 0 ? '+' : ''}${Number(cap.rs_zscore).toFixed(1)}σ`);
      }
      if (cap.smart_money_bias === 'WHALES_LONG_VS_CROWD' && cap.whale_long_pct) {
        instParts.push(`🐋 Whales ${Number(cap.whale_long_pct).toFixed(0)}% L`);
      } else if (cap.smart_money_bias === 'WHALES_SHORT_VS_CROWD' && cap.whale_long_pct) {
        instParts.push(`🐋 Whales ${(100 - Number(cap.whale_long_pct)).toFixed(0)}% S`);
      }
      const instRowHtml = instParts.length
        ? `<div style="margin-bottom:3px;color:#93c5fd;font-size:10px">🧭 ${instParts.slice(0, 3).join(' • ')}</div>`
        : '';

      const chk = s.checklist || {};
      const chkBadgeHtml = chk.badge
        ? `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px"><span class="smc-mini-tag badge-bull mono">${chk.badge}</span><span class="muted mono" style="font-size:9.5px">${chk.abs_distance_pct !== undefined ? (chk.abs_distance_pct <= 0.25 ? '⚡ In Entry Zone Now' : `⏳ ${chk.abs_distance_pct}% to Limit`) : ''}</span></div>`
        : '';
      const effGuideTxt = s.velocity_brake_active && s.velocity_brake_reason ? s.velocity_brake_reason : chk.guidance;
      const chkGuideHtml = effGuideTxt
        ? `<div class="mc-guidance" style="font-size:10px;margin-bottom:5px;${s.velocity_brake_active ? 'border-color:#f0b90b;color:#fde68a' : ''}">${effGuideTxt}</div>`
        : '';
      const eStr = Number(s.entry_price).toFixed(p);
      const lad = s.entry_ladder || null;
      const e1Weight = lad && lad.e1_weight !== undefined ? Number(lad.e1_weight) : (lad && String(lad.e1_label || '').includes('60%') ? 0.6 : (lad && String(lad.e1_label || '').includes('40%') ? 0.4 : 1.0));
      const isSingleCore = e1Weight >= 0.99;
      const e1Str = lad && lad.e1_price ? Number(lad.e1_price).toFixed(p) : null;
      const e2DeepStr = lad && lad.e2_price ? Number(lad.e2_price).toFixed(p) : null;
      const hasDeepE2 = Boolean(!isSingleCore && e2DeepStr && e2DeepStr !== eStr);
      const hasLegacyE1 = Boolean(!isSingleCore && !hasDeepE2 && e1Str && e1Str !== eStr);
      const showLadder = hasDeepE2 || hasLegacyE1;
      const slStr = Number(s.active_stop_loss || s.stop_loss).toFixed(p);
      const tp1Str = Number(s.tp1).toFixed(p);
      const tp2Str = Number(s.tp2).toFixed(p);
      const tp3Str = s.tp3 ? Number(s.tp3).toFixed(p) : null;
      const hasRunner = Boolean(s.runner_enabled && tp3Str);
      const sz = s.sizing || {};
      const baseCoin = s.symbol.replace('USDT', '');
      const convTag = sz.conviction_badge ? `${sz.conviction_badge} • ` : '';
      const liqTag =
        sz.est_liq_price && sz.liq_buffer_pct !== undefined
          ? ` • <span class="${sz.liq_safe ? 'bull-txt' : 'bear-txt'}" title="Estimated Isolated Liquidation Price & SL Safety Buffer">Liq ${Number(sz.est_liq_price).toFixed(p)} (+${sz.liq_buffer_pct}% buf)</span>`
          : '';
      const tpTicketPart = hasRunner
        ? `TP1 (50%): ${tp1Str} | TP2 (25%): ${tp2Str} | TP3 Runner (25%): ${tp3Str}`
        : `TP1 (50%): ${tp1Str} | TP2: ${tp2Str}`;
      const singleOrderLabel =
        s.order_kind === 'STOP_TRIGGER'
          ? '100% Stop-Market Trigger'
          : s.lifecycle === 'ENTER_NOW' || s.lifecycle === 'IN_TRADE'
            ? '100% Immediate Limit/Market'
            : '100% Core Limit';
      const ladderTicketPart = isSingleCore
        ? `${singleOrderLabel} @ ${eStr}`
        : hasDeepE2
          ? `60% E1: ${sz.e1_qty || 0} @ ${eStr}, 40% E2 Deep: ${sz.e2_qty || 0} @ ${e2DeepStr}`
          : `40% E1: ${sz.e1_qty || 0} @ ${e1Str || eStr}, 60% E2: ${sz.e2_qty || 0} @ ${eStr}`;
      const rawCopyTicket = `${s.symbol} ${s.side} (${s.timeframe}) | Qty: ${sz.total_qty || 0} ${baseCoin} (${ladderTicketPart}) | Mark SL: ${slStr} | ${tpTicketPart} | Risk $${sz.risk_usd || 10} (${sz.leverage || s.max_leverage}x Iso)`;
      const fullCopyTicket = rawCopyTicket.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
      const sizingHtml =
        sz.total_qty > 0
          ? `<div class="pred-sizing-strip mono">
              <span>${convTag}📐 <strong>${sz.total_qty} ${baseCoin}</strong> (${showLadder ? `E1: ${sz.e1_qty} / E2: ${sz.e2_qty}` : `$${sz.notional_usd}`}) • Risk <strong>$${sz.risk_usd}</strong> (${sz.leverage}x)${liqTag}</span>
              <button type="button" class="copy-mini-btn" data-copy-val="${fullCopyTicket}" data-copy-label="${s.symbol} Sized Ticket" title="Copy Complete Pre-Sized Binance Order Ticket">📋 Ticket</button>
            </div>`
          : '';

      return `<article class="pred-sig-card ${cardBorder} ${s.is_tracked ? 'is-tracked-card' : ''}">
        <div class="pred-card-top">
          <div class="pred-sym-cluster">
            <span class="grade-badge ${gradeCls}">${s.grade}</span>
            <span class="pred-sym mono">${s.symbol}</span>
            <span class="side-tag ${s.side === 'LONG' ? 'bull' : 'bear'}">${s.side}</span>
            <span class="tf-badge">${s.timeframe}</span>
          </div>
          <div style="display:flex;align-items:center;gap:4px">
            <button type="button" class="track-sig-btn ${s.is_tracked ? 'tracked' : ''}" data-track-sig="${s.id}" title="Get instant alerts for Fill, TP1->BE, +2R Ratchet & Cancel Limit">${s.is_tracked ? '📌 Tracked' : '+ I Took This'}</button>
            <span class="lc-pill ${s.lifecycle}">${lcText}</span>
          </div>
        </div>

        <div class="pred-archetype-row">
          <strong class="accent-txt">${s.archetype}</strong>
          <span class="mono">Win Prob: <strong class="bull-txt">${s.win_prob_pct}%</strong>${s.ml_calibration ? ` <span class="muted" title="Online AI v${s.ml_calibration.model_version} Calibration Shift">(${s.ml_calibration.prob_delta_pct >= 0 ? '+' : ''}${s.ml_calibration.prob_delta_pct}% AI)</span>` : ''} • E[R]: <strong>${Number(s.expected_r) >= 0 ? '+' : ''}${s.expected_r}R</strong></span>
        </div>

        ${chkBadgeHtml}
        ${chkGuideHtml}
        ${sizingHtml}

        <div class="pred-price-grid mono">
          <div class="pp-cell">
            <div class="lvl-top-row"><span class="k">Entry (Live ${Number(s.live_price).toFixed(p)})</span><button type="button" class="copy-mini-btn" data-copy-val="${eStr}" data-copy-label="${s.symbol} Core Entry" title="Copy Core Entry">📋</button></div>
            <span class="v accent-txt">${eStr}</span>
            ${showLadder ? `<div class="muted" style="font-size:9px;margin-top:1px">${hasDeepE2 ? `60% E1: <strong>${eStr}</strong> • 40% E2: <strong>${e2DeepStr}</strong>` : `40% E1: <strong>${e1Str}</strong> • 60% E2: <strong>${eStr}</strong>`}</div>` : ''}
          </div>
          <div class="pp-cell">
            <div class="lvl-top-row"><span class="k">Protected SL</span><button type="button" class="copy-mini-btn" data-copy-val="${slStr}" data-copy-label="${s.symbol} SL" title="Copy SL">📋</button></div>
            <span class="v bear-txt">${slStr}</span>
          </div>
          <div class="pp-cell">
            <div class="lvl-top-row"><span class="k">TP1 (50% + BE)</span><button type="button" class="copy-mini-btn" data-copy-val="${tp1Str}" data-copy-label="${s.symbol} TP1" title="Copy TP1">📋</button></div>
            <span class="v bull-txt">${tp1Str}</span>
          </div>
          <div class="pp-cell">
            <div class="lvl-top-row"><span class="k">${hasRunner ? 'TP2 (25%) / TP3 (25%)' : 'TP2 (Liq Magnet)'}</span><button type="button" class="copy-mini-btn" data-copy-val="${tp2Str}" data-copy-label="${s.symbol} TP2" title="Copy TP2">📋</button></div>
            <span class="v bull-txt">${tp2Str}</span>
            ${hasRunner ? `<div class="muted" style="font-size:9px;margin-top:1px">🚀 Runner TP3: <strong class="bull-txt">${tp3Str}</strong></div>` : ''}
          </div>
        </div>

        <div class="pred-liq-strip mono">
          <div class="wl-cell short-side">
            <span class="k">Short Liq ↑ (BSL)</span>
            <span class="v" title="${sLiq?.label || 'Short Stop Pool'}">${sLiqTxt}</span>
          </div>
          <div class="wl-cell long-side">
            <span class="k">Long Liq ↓ (SSL)</span>
            <span class="v" title="${lLiq?.label || 'Long Stop Pool'}">${lLiqTxt}</span>
          </div>
        </div>

        <div class="pred-mgmt-bar mono">
          ${
            s.whale_reversal && (s.whale_reversal.signal === 'TOP_REVERSAL' || s.whale_reversal.signal === 'BOTTOM_REVERSAL')
              ? `<div style="margin-bottom:3px;display:flex;align-items:center;gap:5px;flex-wrap:wrap"><span class="wh-rev-pill ${s.whale_reversal.signal === 'BOTTOM_REVERSAL' ? 'bottom' : 'top'}">🐋 ${s.whale_reversal.badge || (s.whale_reversal.signal === 'BOTTOM_REVERSAL' ? 'WHALE BOTTOM' : 'WHALE TOP')} (${s.whale_reversal.score})</span><span class="muted">${s.whale_reversal.summary || ''}</span></div>`
              : ''
          }
          ${capRowHtml}
          ${instRowHtml}
          ${sqRowHtml}
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
            <span>🛡️ <strong>${slGuardTxt}</strong></span>
            ${drawBadge}
          </div>
          <div class="muted" style="margin-top:2px">📋 ${beLockTxt} • ${hasRunner ? '50% TP1 • 25% TP2 • 25% Squeeze Runner → ' : '50% TP1 Scale • 50% Runner → '}<strong>${targetMagTxt}</strong> ${fundPart ? '• ' + fundPart : ''}${obiPart}</div>
        </div>

        <ul class="rationale-list">${reasons}</ul>

        <div class="pred-card-foot">
          <span class="muted mono">${wfTxt} • R:R 1:${s.rr_ratio} • Max ${s.max_leverage}x</span>
          <button class="mini-action-btn" data-open-sig="${s.id}">Open Chart &amp; Sizer →</button>
        </div>
      </article>`;
    }
  }

  window.PerpPulsePredictionsTab = new PredictionsTabUI();
})();
