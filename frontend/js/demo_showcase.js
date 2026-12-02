/**
 * PerpPulse Curated Demo Showcase Snapshot (?demo=1)
 * Renders every single SMC, Order Block, Breaker, Liquidity Sweep, Whale Liq Pool,
 * Volume Profile (POC / VAH / VAL / LVN), Macro S/R, MA/VWAP, Play Entry/SL/TP, and Live Current Price
 * simultaneously with clean vertical spacing for presentations & documentation.
 */
(function () {
  function buildDemoShowcaseSnapshot() {
    const baseTime = 1764403200; // Clean 15m UTC grid
    const step = 900;

    // 60 carefully sculpted 15m candles telling a complete institutional story:
    // High near 97,360 -> EQH Bear Sweep to 97,445 -> Bear OB + Bear FVG drop ->
    // EQL Bull Sweep to 95,945 -> Bull OB + Bull FVG + CHoCH ↑ -> Bull Breaker flip -> BOS ↑ -> Live Price 96,845.0!
    const closes = [
      96620, 96710, 96840, 96950, 97080, 97190, 97280, 97330, 97355, 97240, // 0..9 (bar 8 SH = 97360)
      97110, 96920, 96680, 96380, 96120, 96260, 96440, 96590, 96780, 97020, // 10..19 (bar 14 SL = 96080)
      97220, 97260, 97380, 97190, 96960, 96780, 96690, 96720, 96640, 96385, // 20..29 (bar 21 EQH sweep 97445; bar 22 Bear OB; bar 24 Bear FVG)
      96290, 96210, 96160, 96220, 96150, 96185, 96410, 96520, 96460, 96420, // 30..39 (bar 35 EQL sweep 95945 + Bull OB; bar 37 Bull FVG + CHoCH)
      96490, 96620, 96755, 96680, 96560, 96490, 96545, 96630, 96710, 96675, // 40..49 (bar 42 SH = 96760; pullback to POC/Entry)
      96730, 96745, 96715, 96740, 96820, 96790, 96830, 96810, 96825, 96845, // 50..59 (bar 54 BOS ↑ > 96760; bar 59 LIVE = 96845.0!)
    ];

    const candles = closes.map((cl, i) => {
      const op = i === 0 ? 96560 : closes[i - 1];
      let hi = Math.max(op, cl) + (i % 3 === 0 ? 48 : 32);
      let lo = Math.min(op, cl) - (i % 3 === 1 ? 46 : 30);
      let vol = 180 + (i % 5) * 45;

      // Exact structural landmarks
      if (i === 8) { hi = 97360; lo = 97190; }
      if (i === 14) { lo = 96080; hi = 96390; }
      if (i === 21) { hi = 97445; lo = 97180; vol = 520; } // Bearish EQH Liquidity Sweep
      if (i === 22) { hi = 97410; lo = 97275; }             // Bearish Order Block origin
      if (i === 23) { hi = 97290; lo = 97140; vol = 460; }  // Bearish displacement
      if (i === 24) { hi = 97050; lo = 96910; }             // Leaves Bear FVG [97050..97140]
      if (i === 35) { lo = 95945; hi = 96210; vol = 610; }  // Bullish EQL Liquidity Sweep + Bull OB
      if (i === 36) { lo = 96180; hi = 96430; vol = 540; }  // Bullish displacement
      if (i === 37) { lo = 96360; hi = 96550; vol = 430; }  // Leaves Bull FVG [96210..96360]
      if (i === 42) { hi = 96760; lo = 96580; }             // Swing High for BOS ↑
      if (i === 54) { hi = 96855; lo = 96730; vol = 490; }  // BOS ↑ candle close > 96760
      if (i === 59) { hi = 96875; lo = 96805; vol = 410; }  // Current Live Candle @ 96,845.0

      return {
        time: baseTime + i * step,
        open: op,
        high: hi,
        low: lo,
        close: cl,
        volume: vol,
      };
    });

    const sma = (p) =>
      candles
        .map((c, idx) => {
          if (idx < p - 1) return null;
          let s = 0;
          for (let j = idx - p + 1; j <= idx; j++) s += candles[j].close;
          return { time: c.time, value: Number((s / p).toFixed(1)) };
        })
        .filter(Boolean);

    let cumPv = 0;
    let cumV = 0;
    const vwap = candles.map((c) => {
      const typ = (c.high + c.low + c.close) / 3;
      cumPv += typ * c.volume;
      cumV += c.volume;
      return { time: c.time, value: Number((cumPv / cumV).toFixed(1)) };
    });

    // 24-bin Buy/Sell Volume Profile spanning 95,900 .. 97,500
    const vpLow = 95900;
    const vpHigh = 97500;
    const nBins = 22;
    const bStep = (vpHigh - vpLow) / nBins;
    const profileWeights = [
      18, 28, 52, 68, 58, 44, 62, 100, 86, 74, 66,
      59, 72, 64, 48, 22, 54, 61, 46, 34, 24, 15,
    ]; // Bin 7 (~96,445) = POC (100%); Bin 15 (~97,025) = LVN (22%)
    const bins = profileWeights.map((w, idx) => {
      const bot = vpLow + idx * bStep;
      const top = bot + bStep;
      const mid = (bot + top) / 2;
      const isPoc = idx === 7;
      const isLvn = idx === 15;
      const inVa = idx >= 4 && idx <= 14; // VAL ~96,190 .. VAH ~96,990
      const buyRatio = idx <= 12 ? 0.58 : 0.43;
      return {
        bottom: bot,
        top: top,
        mid: mid,
        volume_usd: w * 1250000,
        pct_of_max: w,
        buy_pct_of_max: Number((w * buyRatio).toFixed(2)),
        sell_pct_of_max: Number((w * (1 - buyRatio)).toFixed(2)),
        in_value_area: inVa,
        is_poc: isPoc,
        node_type: isPoc ? 'POC' : isLvn ? 'LVN' : w >= 70 ? 'HVN' : 'NORMAL',
      };
    });

    const structure15m = {
      sr_zones: [],
      fvgs: [
        {
          type: 'BEAR_FVG',
          direction: 'BEAR',
          bottom: 97055,
          top: 97140,
          mid: 97097.5,
          start_time: candles[24].time,
          end_time: candles[59].time,
          label: 'Bear FVG',
        },
        {
          type: 'BULL_FVG',
          direction: 'BULL',
          bottom: 96255,
          top: 96345,
          mid: 96300,
          start_time: candles[37].time,
          end_time: candles[59].time,
          label: 'Bull FVG',
        },
      ],
      order_blocks: [
        {
          type: 'BEAR_OB',
          direction: 'BEAR',
          is_breaker: false,
          bottom: 97290,
          top: 97405,
          mid: 97347.5,
          start_time: candles[22].time,
          end_time: candles[59].time,
          status: 'FRESH',
          mitigated_pct: 0,
          has_fvg: true,
          has_bos: true,
          rvol: 2.1,
          strength: 92,
          distance_pct: 0.52,
          label: 'Bear OB +FVG (Fresh)',
        },
        {
          type: 'BULL_BREAKER',
          direction: 'BULL',
          is_breaker: true,
          bottom: 96640,
          top: 96715,
          mid: 96677.5,
          start_time: candles[27].time,
          end_time: candles[59].time,
          status: 'BREAKER',
          mitigated_pct: 100,
          has_fvg: false,
          has_bos: true,
          rvol: 1.8,
          strength: 86,
          distance_pct: -0.17,
          label: 'Bull Breaker ↑',
        },
        {
          type: 'BULL_OB',
          direction: 'BULL',
          is_breaker: false,
          bottom: 96045,
          top: 96165,
          mid: 96105,
          start_time: candles[35].time,
          end_time: candles[59].time,
          status: 'FRESH',
          mitigated_pct: 0,
          has_fvg: true,
          has_bos: true,
          rvol: 2.4,
          strength: 95,
          distance_pct: -0.76,
          label: 'Bull OB +FVG (Fresh)',
        },
      ],
      bos_choch: [
        {
          type: 'CHOCH_BULL',
          direction: 'BULL',
          label: 'CHoCH ↑',
          price: 96395,
          from_time: candles[29].time,
          to_time: candles[36].time,
          index: 36,
        },
        {
          type: 'BOS_BULL',
          direction: 'BULL',
          label: 'BOS ↑',
          price: 96760,
          from_time: candles[42].time,
          to_time: candles[54].time,
          index: 54,
        },
      ],
      sweeps: [
        {
          type: 'BEAR_SWEEP',
          direction: 'SHORT',
          pool_kind: 'EQH_SWEEP',
          index: 21,
          time: candles[21].time,
          pivot_index: 8,
          pivot_time: candles[8].time,
          swept_level: 97360,
          wick_extreme: 97445,
          close: 97260,
          rvol: 2.1,
          bars_ago: 12,
          label: 'EQH Sweep High (2.1x Vol)',
        },
        {
          type: 'BULL_SWEEP',
          direction: 'LONG',
          pool_kind: 'EQL_SWEEP',
          index: 35,
          time: candles[35].time,
          pivot_index: 14,
          pivot_time: candles[14].time,
          swept_level: 96080,
          wick_extreme: 95945,
          close: 96185,
          rvol: 2.4,
          bars_ago: 8,
          label: 'EQL Sweep Low (2.4x Vol)',
        },
      ],
      volume_profile: {
        poc: bins[7].mid,
        vah: 96990.0,
        val: 96190.0,
        price_position: 'UPPER_VA',
        position_label: 'Upper Value Area (POC → VAH)',
        poc_distance_pct: 0.42,
        hvns: [bins[8].mid],
        lvns: [bins[15].mid],
        nearest_lvn: bins[15].mid,
        start_time: candles[12].time,
        bins,
      },
      rsi_divergence: { type: 'BULLISH_DIV', label: 'Bullish RSI Div (29->38)' },
      liquidity_map: {
        timeframe: '15m',
        liquidity_draw: 'SHORT_LIQ_MAGNET_UP',
        draw_bias_pts: 9,
        draw_summary: 'SSL Long Stops Swept → Magnet ↑ Whale Short Liq (EQH×2+50x, +0.66%, Heat 94)',
        short_liq_pools: [
          {
            price: 97485,
            band_low: 97460,
            band_high: 97510,
            kind: 'EQH_SHORT_STOPS',
            side_pain: 'SHORT_LIQ',
            leverage_tag: 'EQH×2+50x',
            touches: 2,
            heat: 94,
            distance_pct: 0.66,
            start_time: candles[18].time,
            label: 'Whale Short Liq Magnet (EQH×2+50x)',
          },
        ],
        long_liq_pools: [
          {
            price: 95890,
            band_low: 95865,
            band_high: 95915,
            kind: 'EQL_LONG_STOPS',
            side_pain: 'LONG_LIQ',
            leverage_tag: 'EQL×2+50x',
            touches: 2,
            heat: 91,
            distance_pct: -0.99,
            start_time: candles[16].time,
            label: 'Whale Long Liq Magnet (EQL×2+50x)',
          },
        ],
      },
    };

    return {
      symbol: 'BTCUSDT',
      timestamp_ms: Date.now(),
      pinned: true,
      meta: { symbol: 'BTCUSDT', pricePrecision: 1, quantityPrecision: 3, tickSize: 0.1, stepSize: 0.001 },
      squeeze_intel: {
        phase: 'FIRING_SHORT_SQUEEZE',
        action_side: 'LONG',
        stage: 'FIRING',
        score: 89,
        badge: '🚀 SHORT SQUEEZE LONG',
        reason: 'EQL Swept + Holding Above POC & Bull Breaker into 97,485 Short Liq',
      },
      ticker: {
        last_price: 96845.0,
        mark_price: 96842.4,
        index_price: 96858.0,
        basis_pct: -0.016,
        change_24h_pct: 3.42,
        quote_volume_24h: 14850000000,
        funding_rate_pct: -0.0245,
        funding_interval_hours: 8,
        next_funding_ms: Date.now() + 2 * 3600 * 1000 + 14 * 60 * 1000,
      },
      derivatives: {
        open_interest_usdt: 8420000000,
        open_interest_coins: 86942.5,
        oi_delta_1h_pct: 2.8,
        oi_delta_24h_pct: 6.4,
        oi_delta_24h_usd: 506000000,
        oi_delta_7d_pct: 11.2,
        oi_30d_percentile: 78.5,
        taker_buy_sell_ratio: 1.16,
        whale_long_pct: 61.4,
        crowd_long_pct: 48.2,
        smart_money_bias: 'WHALES_LONG_VS_CROWD',
        bid_depth_20_usd: 18400000,
        ask_depth_20_usd: 11200000,
      },
      coin_intel: {
        symbol: 'BTCUSDT',
        base_asset: 'BTC',
        open_interest_usdt: 8420000000,
        open_interest_coins: 86942.5,
        oi_delta_1h_pct: 2.8,
        oi_delta_24h_pct: 6.4,
        oi_delta_24h_usd: 506000000,
        oi_delta_7d_pct: 11.2,
        oi_30d_percentile: 78.5,
        perp_vol_24h_usd: 14850000000,
        spot_vol_24h_usd: 3920000000,
        has_spot: true,
        combined_vol_24h_usd: 18770000000,
        trades_24h: 4120000,
        avg_trade_usd: 3604,
        net_taker_1h_usd: 42500000,
        net_taker_24h_usd: 318000000,
        taker_buy_24h_pct: 53.8,
        whale_long_pct: 61.4,
        crowd_long_pct: 48.2,
        smart_money_bias: 'WHALES_LONG_VS_CROWD',
        bid_depth_20_usd: 18400000,
        ask_depth_20_usd: 11200000,
        largest_bid_wall: { price: 96450.0, notional_usd: 4850000 },
        largest_ask_wall: { price: 97490.0, notional_usd: 3120000 },
        funding_apr_pct: -26.8,
        cycle_90d: {
          available: true,
          history_days: 90,
          bars_4h: 540,
          low_90d: 89420.0,
          high_90d: 104850.0,
          low_30d: 91200.0,
          high_30d: 99800.0,
          cycle_pos_90d_pct: 48.1,
          gain_from_90d_low_pct: 8.3,
          poc_90d: 95820.0,
          going_up_from_price: 91250.0,
          going_up_gain_pct: 6.13,
          accumulation_floor: { bottom: 90850.0, top: 91680.0, mid: 91265.0, bounces: 3, avg_rally_pct: 11.4 },
          cycle_phase: 'MULTI_MONTH_BASE_BREAKOUT',
          cycle_badge: '🚀 BREAKING UP FROM 90D BASE',
          reversal_summary: 'Expanding +8.3% off 90D low & holding above 4H MA25.',
          wf_90d_long: { sample_trades: 34, wins: 23, losses: 11, win_rate_pct: 67.6 },
          wf_90d_short: { sample_trades: 29, wins: 15, losses: 14, win_rate_pct: 51.7 },
        },
      },
      traps: {
        basis_pct: -0.016,
        flags: [{ code: 'SHORT_SQUEEZE_RISK', label: 'SHORT SQUEEZE FUEL (-0.025%)', severity: 'clear', detail: 'Negative funding with rising OI' }],
        flag_codes: ['SHORT_SQUEEZE_RISK'],
      },
      macro: {
        bias_1d: 'BULLISH',
        trend_4h: 'UPTREND',
        stretch_4h_ma25_pct: 1.8,
        stretch_4h_ma99_pct: 4.1,
        is_4h_overextended: false,
        btc_sync: 'BTC ANCHOR',
        nearest_ceiling: { timeframe: '1D', role: 'RESISTANCE', bottom: 97640, top: 97735, mid: 97687.5, distance_pct: 0.82, label: '1D Resistance (3x)' },
        nearest_floor: { timeframe: '4H', role: 'SUPPORT', bottom: 95690, top: 95780, mid: 95735, distance_pct: -1.15, label: '4H Support (4x)' },
        projected_zones: [
          { timeframe: '1D', role: 'RESISTANCE', bottom: 97640, top: 97735, mid: 97687.5, distance_pct: 0.82, label: '1D Resistance (3x)' },
          { timeframe: '4H', role: 'SUPPORT', bottom: 95690, top: 95780, mid: 95735, distance_pct: -1.15, label: '4H Support (4x)' },
        ],
      },
      tf_15m: {
        timeframe: '15m',
        candles,
        indicators: { ma7: sma(7), ma25: sma(25), ma99: sma(25), vwap },
        structure: structure15m,
        summary: { last_close: 96845.0, trend: 'UPTREND', rsi14: 61.4, atr14: 145.0, atr_pct: 0.15, rvol: 2.3 },
      },
      tf_1h: {
        timeframe: '1h',
        candles,
        indicators: { ma7: sma(7), ma25: sma(25), ma99: sma(25), vwap },
        structure: structure15m,
        summary: { last_close: 96845.0, trend: 'UPTREND', rsi14: 63.2, atr14: 310.0, atr_pct: 0.32, rvol: 1.9 },
      },
      verdict: {
        symbol: 'BTCUSDT',
        confluence_score: 91,
        long_score: 91,
        short_score: 24,
        verdict: 'EXECUTE LONG',
        recommended_max_leverage: 5,
        rationale: [
          'Fresh 15m EQL Sweep Low (2.4x Vol) + CHoCH ↑ & BOS ↑ confirmed',
          '15m Bull OB +FVG (96,045–96,165) + Bull Breaker ↑ (96,640–96,715) holding',
          'Price holding above Volume Profile POC (96,443.2) inside Upper Value Area',
          'Magnet ↑ Whale Short Liq (EQH×2+50x @ 97,485, Heat 94🔥)',
        ],
        liquidity_overview: {
          liquidity_draw: 'SHORT_LIQ_MAGNET_UP',
          draw_summary: 'Magnet ↑ 97,485 Short Liq (Heat 94🔥)',
        },
        play_a: {
          id: 'PLAY_A',
          title: 'Play A — Long Setup',
          side: 'LONG',
          valid: true,
          status: 'ENTER ON BREAKER / POC',
          trigger: '15m Bull Breaker & POC hold above 96,540 → Target 97,485 Short Liq & 97,620 1D Ceiling',
          entry_zone: [96480.0, 96600.0],
          entry_price: 96540.0,
          stop_loss: 95810.0,
          tp1: 97180.0,
          tp2: 97620.0,
          rr_ratio: 2.48,
          max_leverage: 5,
          prediction: { grade: 'A+', win_prob_pct: 74.2, expected_r: 1.18, walk_forward: { sample_trades: 19, wins: 14, losses: 5 } },
          liquidity: {
            short_liq_above: { price: 97485.0, label: 'Whale Short Liq (EQH×2+50x)', distance_pct: 0.66, heat: 94 },
            long_liq_below: { price: 95890.0, label: 'Whale Long Liq (EQL×2+50x)', distance_pct: -0.99, heat: 91 },
            sl_guard: 'Protected below EQL×2+50x Long Liq (95,890.0)',
            liquidity_draw: 'SHORT_LIQ_MAGNET_UP',
          },
          management: {
            be_lock_price: 96980.0,
            tp1_plan: 'Take 50% @ 97,180 & lock SL → BE',
            time_stop_label: 'Max 20×15m (5h)',
          },
        },
        play_b: {
          id: 'PLAY_B',
          title: 'Play B — Short Setup',
          side: 'SHORT',
          valid: true,
          status: 'WAIT BEAR OB SWEEP',
          trigger: 'Only on Bear OB + 97,485 Short Liq sweep & 15m CHoCH ↓',
          entry_zone: [97290.0, 97405.0],
          entry_price: 97350.0,
          stop_loss: 97760.0,
          tp1: 96720.0,
          tp2: 96440.0,
          rr_ratio: 2.22,
          max_leverage: 5,
          prediction: { grade: 'B', win_prob_pct: 48.0, expected_r: 0.21, walk_forward: { sample_trades: 12, wins: 6, losses: 6 } },
          liquidity: {
            short_liq_above: { price: 97485.0, label: 'Whale Short Liq', distance_pct: 0.66, heat: 94 },
            long_liq_below: { price: 95890.0, label: 'Whale Long Liq', distance_pct: -0.99, heat: 91 },
            sl_guard: 'Protected above 1D Resistance (97,735)',
            liquidity_draw: 'SHORT_LIQ_MAGNET_UP',
          },
          management: { be_lock_price: 97010.0, tp1_plan: 'Take 50% @ 96,720', time_stop_label: 'Max 5h' },
        },
      },
    };
  }

  window.PerpPulseBuildDemoSnapshot = buildDemoShowcaseSnapshot;
  window.PerpPulseAttachDemoCurrentPriceTag = function () {
    if (window.location.search.includes('chartonly=1')) {
      document.getElementById('right-sidebar')?.classList.add('hidden');
      document.getElementById('workspace-nav-bar')?.classList.add('hidden');
      document.getElementById('radar-drawer')?.classList.add('hidden');
      const wg = document.getElementById('workspace-grid');
      if (wg) wg.style.gridTemplateColumns = '1fr';
      setTimeout(() => window.PerpPulseCharts?.onTabReveal(), 80);
    }
    const p15 = window.PerpPulseCharts?.panels?.['15m'];
    if (!p15 || !p15.candleSeries) return;
    p15.candleSeries.createPriceLine({
      price: 96845.0,
      color: '#ffffff',
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dotted,
      axisLabelVisible: true,
      title: '● CURRENT PRICE',
    });
  };
})();
