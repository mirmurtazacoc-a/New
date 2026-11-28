"""Compiled Asymmetric Finalist Setups (Dated Primary Snapshot: 2026-11-26T19:39Z)."""
from __future__ import annotations

from typing import Any
from trading_agent.schemas import FinalistSetupSchema

AS_OF_UTC = "2026-11-26T19:39:34Z"

MARKET_REGIME_SUMMARY = {
    "as_of_utc": AS_OF_UTC,
    "macro_regime": "high_vol_risk_off_deleveraging",
    "btc_price_usd": 60646.20,
    "btc_vs_ma50_pct": -18.86,
    "btc_vs_ma200_pct": -15.71,
    "eth_price_usd": 1705.54,
    "eth_vs_ma50_pct": -21.37,
    "btc_dominance_pct": 57.88,
    "eth_dominance_pct": 9.89,
    "fear_and_greed_index": 11,
    "stablecoin_mcap_usd": 283_269_580_256,
    "usdt_30d_chg_pct": -4.57,
    "usdc_30d_chg_pct": -2.85,
    "usde_30d_chg_pct": 6.69,
    "macro_drivers": [
        "US Spot BTC ETFs posted record ~$5.0B-$5.4B net outflows in Nov 2026; ETH ETFs -$1.3B.",
        "Sticky US PCE inflation repriced Dec 2026 FOMC expectations toward a 25bp hike with US 10Y yields ~5%.",
        "DeFi value-accrual dispersion: cash-flowing protocols with active buybacks/fee capture (Aave, Uniswap, Jupiter, Chainlink, Hyperliquid) maintain growing/resilient fees while high-FDV unlock tokens bleed.",
    ],
}


def get_compiled_finalists() -> list[FinalistSetupSchema]:
    """
    Return 7 compiled asymmetric Binance USDⓈ-M Perpetual finalists ($5 minNotional)
    combining 5 fundamental cash-flow Long theses and 2 unlock/valuation-disconnect Short hedges.
    """
    return [
        FinalistSetupSchema(
            symbol="AAVE/USDT:USDT",
            binance_symbol="AAVEUSDT",
            bias="long",
            allowed_regimes=["trending", "mean_reverting", "high_vol"],
            thesis_summary=(
                "As of 2026-11-26, AAVE ($94.76, $1.46B mcap / $1.52B FDV) commands $16.64B TVL across V3 ($15.40B, +6.0% 7d), "
                "V4 ($888.9M, +11.3% 7d), and Horizon RWA ($263.3M, +17.2% 7d), generating $44.70M 30d fees and $6.62M 30d "
                "net protocol revenue (~$79.5M/yr) at 0.088x Mcap/TVL with 96.5% supply already circulating."
            ),
            confirmed_catalysts=[
                "Aave V4 ($888.9M TVL, +11.3% 7d) and Horizon RWA ($263.3M TVL, +17.2% 7d) live TVL expansion (DefiLlama 2026-11-26).",
                "ACI tokenomics buyback & Umbrella stkAAVE fee distribution active with near-zero cliff dilution (15.44M/16.0M circ).",
            ],
            speculative_catalysts=[
                "Institutional RWA permissioned pool expansion if TradFi Treasury rates stay near 5%.",
            ],
            value_accrual_mechanism="Structured open-market AAVE buybacks from excess treasury/protocol revenue + stkAAVE rewards.",
            supply_unlock_note="15.44M / 16.00M max supply circulating (96.5%); no VC cliff unlocks; DAO/institutional whale governance concentration.",
            bear_case="DeFi deleveraging cascade shrinks borrow demand and compresses V3 net interest margin; whale DAO delegates sell.",
            invalidation_price=76.50,
            invalidation_condition="Daily close below $76.50 multi-month structural floor or Aave V3+V4 TVL drops below $11.5B.",
            min_24h_volume_usd=25_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.5,
            target_rr=2.3,
        ),
        FinalistSetupSchema(
            symbol="UNI/USDT:USDT",
            binance_symbol="UNIUSDT",
            bias="long",
            allowed_regimes=["trending", "mean_reverting"],
            thesis_summary=(
                "UNI ($4.68, $2.84B mcap / $4.14B FDV, -34.3% 30d) generates $68.91M in 30d DEX fees ($36.61M V3 + $30.35M V4) "
                "and $8.26M in 30d captured revenue (~$99.1M/yr annualized on DefiLlama, ~28.6x P/Rev) across $2.91B TVL."
            ),
            confirmed_catalysts=[
                "Uniswap V4 ($996M TVL, $30.35M 30d fees) and active V3 protocol revenue capture ($8.26M/30d, DefiLlama 2026-11-26).",
                "Initial 4-year investor/team vesting cliffs fully matured; zero VC cliff overhang.",
            ],
            speculative_catalysts=[
                "Expansion of V4 hook fee-capture tiers across additional L2 pools.",
            ],
            value_accrual_mechanism="Protocol swap fee capture & burn/distribution mechanics (~$8.26M 30d revenue recorded on DefiLlama).",
            supply_unlock_note="607.1M circ / 1.0B max; early vesting complete; remaining non-circulating sits in DAO Treasury governed by large delegates.",
            bear_case="Spot DEX volume contracts further in prolonged hawkish Fed risk-off; aggregator routing shifts order flow to competing AMMs.",
            invalidation_price=3.65,
            invalidation_condition="Sustained breakdown below $3.65 or 30d captured protocol revenue falls below $4.0M.",
            min_24h_volume_usd=25_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.5,
            target_rr=2.2,
        ),
        FinalistSetupSchema(
            symbol="JUP/USDT:USDT",
            binance_symbol="JUPUSDT",
            bias="long",
            allowed_regimes=["trending", "mean_reverting", "high_vol"],
            thesis_summary=(
                "JUP ($0.2398, $796.6M mcap / $1.65B FDV) anchors $1.97B Solana DeFi TVL (Jupiter Lend $961.8M, Perps $569.5M, "
                "JupSOL $372.3M) with $21.68M 30d fees and $6.33M 30d net revenue (~$76M/yr -> ~10.5x P/Rev, 0.40x Mcap/TVL)."
            ),
            confirmed_catalysts=[
                "Jupiter Perps ($3.46M 30d rev) + Aggregator ($1.49M 30d rev) + Jupiter Lend ($961.8M TVL) cash-flow engine (DefiLlama 2026-11-26).",
                "Active protocol fee buyback/litterbox accumulation framework funded by perps and swap fees.",
            ],
            speculative_catalysts=[
                "Further DAO supply reduction votes on Foundation strategic reserves.",
            ],
            value_accrual_mechanism="50% protocol fee allocation toward programmatic JUP buybacks and long-term alignment locks.",
            supply_unlock_note="3.32B circ / 6.86B total (48.4% circ); broad community airdrop base but Foundation/team tranches require governance monitoring.",
            bear_case="Solana retail perp activity drops >50% or future Jupuary/team emissions outweigh programmatic buybacks.",
            invalidation_price=0.182,
            invalidation_condition="Price closes below $0.182 or Jupiter Perps 7d fees fall below $1.5M.",
            min_24h_volume_usd=20_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.6,
            target_rr=2.3,
        ),
        FinalistSetupSchema(
            symbol="LINK/USDT:USDT",
            binance_symbol="LINKUSDT",
            bias="long",
            allowed_regimes=["trending", "mean_reverting"],
            thesis_summary=(
                "LINK ($9.28, $7.12B mcap / $9.28B FDV) shows +2.90% 7d relative strength vs BTC (-3.59% 7d) during peak ETF outflows, "
                "backed by $4.34M 30d Chainlink Staking revenue ($1.13M 24h spike on 2026-11-26) and dominant DeFi/RWA oracle share."
            ),
            confirmed_catalysts=[
                "$4.41M 30d Chainlink Staking fees / $4.34M 30d revenue with +2.9% 7d positive divergence vs BTC/ETH (CoinGecko/DefiLlama 2026-11-26).",
                "CCIP cross-chain settlement adoption across Aave Horizon RWA and institutional tokenized funds.",
            ],
            speculative_catalysts=[
                "Expanded Staking v0.3+ pool capacity locking additional liquid LINK.",
            ],
            value_accrual_mechanism="Oracle/CCIP fee routing and staking rewards securing cross-chain & DeFi price feeds.",
            supply_unlock_note="766.8M / 1.0B max supply circulating (76.7%); predictable non-circulating ecosystem wallet releases (~5-7%/yr pace), high multisig concentration.",
            bear_case="Periodic foundation reserve transfers into weak market liquidity cap upside rallies; oracle fee compression.",
            invalidation_price=7.60,
            invalidation_condition="Breakdown below $7.60 support shelf or loss of 7d relative strength vs BTC.",
            min_24h_volume_usd=25_000_000.0,
            min_notional_usd=20.0,
            stop_atr_mult=1.4,
            target_rr=2.2,
        ),
        FinalistSetupSchema(
            symbol="PENDLE/USDT:USDT",
            binance_symbol="PENDLEUSDT",
            bias="long",
            allowed_regimes=["mean_reverting", "trending"],
            thesis_summary=(
                "PENDLE ($1.22, $213.3M mcap / $344.8M FDV, -37.9% 30d) trades at 0.26x Mcap/TVL ($816.8M TVL) while its primary "
                "underlying yield collateral USDe expanded +6.69% 30d to $4.91B; sPENDLE routes protocol revenue to active buybacks."
            ),
            confirmed_catalysts=[
                "sPENDLE tokenomics upgrade routing protocol revenue ($474k 30d rev) directly into PENDLE buybacks.",
                "Ethena USDe supply up +6.69% 30d ($4.91B, DefiLlama 2026-11-26), sustaining fixed-yield PT/YT rollover demand.",
            ],
            speculative_catalysts=[
                "Funding-rate volatility rebound in Q1 2027 driving surge in YT hedging volume.",
            ],
            value_accrual_mechanism="Yield-strip & swap fee sharing + sPENDLE/vePENDLE revenue buybacks locking liquid float.",
            supply_unlock_note="174.2M circ / 281.5M total; zero VC cliff unlocks (fully vested), ongoing programmatic LP emissions offset by ve/sPENDLE locks.",
            bear_case="Pendle V2 TVL dropped -16.9% over 7d on pool maturities; prolonged negative perp funding crushes DeFi fixed yields.",
            invalidation_price=0.96,
            invalidation_condition="Close below $0.96 or total Pendle TVL drops below $550M.",
            min_24h_volume_usd=15_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.6,
            target_rr=2.4,
        ),
        FinalistSetupSchema(
            symbol="SUI/USDT:USDT",
            binance_symbol="SUIUSDT",
            bias="short",
            allowed_regimes=["trending", "high_vol", "mean_reverting"],
            thesis_summary=(
                "ASYMMETRIC SHORT HEDGE: SUI ($0.6746, $2.79B mcap / $6.75B FDV) trades at >2,200x annualized Foundation revenue "
                "($250.6k 30d rev on DefiLlama) with 58.6% of max supply still locked and a recurring ~20.6M SUI (~$13.9M) unlock on 2026-12-03."
            ),
            confirmed_catalysts=[
                "Scheduled ~20.6M SUI contributor/treasury/subsidy token unlock on 2026-12-03 into risk-off liquidity.",
                "Severe valuation-to-revenue disconnect ($6.75B FDV vs $250.6k 30d captured protocol revenue, DefiLlama 2026-11-26).",
            ],
            speculative_catalysts=[
                "Continued alt-L1 multiple compression if Dec FOMC delivers 25bp hike.",
            ],
            value_accrual_mechanism="Weak net capture: staking subsidies & 58.6% locked supply overhang dilute fee burn.",
            supply_unlock_note="4.14B / 10.0B circulating (41.4%); heavy insider/treasury/early backer concentration with monthly unlocks.",
            bear_case="Violent short squeeze if perp funding turns deeply negative (<-0.05%) or surprise gaming/ecosystem incentive announcement.",
            invalidation_price=0.845,
            invalidation_condition="Reclaim above $0.845 swing resistance or 8h perp funding drops below -0.06% (squeeze hazard).",
            min_24h_volume_usd=25_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.5,
            target_rr=2.2,
        ),
        FinalistSetupSchema(
            symbol="ENA/USDT:USDT",
            binance_symbol="ENAUSDT",
            bias="short",
            allowed_regimes=["trending", "high_vol"],
            thesis_summary=(
                "TACTICAL EVENT SHORT HEDGE: Despite strong USDe product adoption ($4.91B), ENA ($0.1018, $1.37B mcap / $1.53B FDV, "
                "-51.3% 30d) faces a ~2% circulating supply contributor/ecosystem unlock on 2026-12-01 while ENA fee-switch revenue "
                "remains gated behind milestones."
            ),
            confirmed_catalysts=[
                "Scheduled 2026-12-01 ENA token unlock (~2% of circulating market cap) adding direct supply overhang.",
                "Risk-off perp deleveraging compresses delta-neutral funding yields vs 5% US Treasury bills.",
            ],
            speculative_catalysts=[
                "Pre-unlock hedging pressure from private round / contributor recipients.",
            ],
            value_accrual_mechanism="Governance token; fee-switch buybacks remain milestone-gated rather than unconditionally active.",
            supply_unlock_note="13.5B / 15.0B reported circ/total with concentrated private-round & contributor vesting tranches unlocking Dec 1.",
            bear_case="Sudden activation of unconditional ENA buyback tranche or sharp crypto relief rally squeezes late shorts.",
            invalidation_price=0.134,
            invalidation_condition="Close above $0.134 breakdown shelf or post-Dec-1 unlock absorption with positive OI/CVD divergence.",
            min_24h_volume_usd=25_000_000.0,
            min_notional_usd=5.0,
            stop_atr_mult=1.5,
            target_rr=2.2,
        ),
    ]


async def discover_scalp_scraper_setups(exchange: object, top_n: int = 32) -> list[FinalistSetupSchema]:
    """
    Dynamically discover the top `top_n` liquid $5-min-notional Binance USDⓈ-M movers via CCXT
    for high-turnover 5m mini-scalp profit scraping (10-15 concurrent mini-trades).
    Falls back cleanly to `get_compiled_finalists()` if tickers cannot be fetched.
    """
    ex: Any = exchange  # type: ignore[name-defined]
    try:
        markets = ex.markets or await ex.load_markets()
        tickers = await ex.fetch_tickers()
    except Exception:
        return get_compiled_finalists()

    scored: list[tuple[float, str, str, float, float]] = []
    for sym, mkt in markets.items():
        if not mkt.get("swap") or mkt.get("quote") != "USDT" or not mkt.get("active", True):
            continue
        if mkt.get("linear") is False:
            continue
        min_cost = float((mkt.get("limits") or {}).get("cost", {}).get("min") or 5.0)
        if min_cost > 6.0:
            continue
        tk = tickers.get(sym) or {}
        last_px = float(tk.get("last") or 0.0)
        qvol = float(tk.get("quoteVolume") or 0.0)
        pct_chg = abs(float(tk.get("percentage") or 0.0))
        if last_px <= 0 or qvol < 8_000_000.0:
            continue
        # Score active liquid intraday movers (sweet spot: high volume + 1.5%..25% 24h movement)
        activity_score = (min(pct_chg, 28.0) * 1.6) + (min(qvol / 25_000_000.0, 12.0) * 1.2)
        raw_id = str(mkt.get("id") or sym.split("/")[0] + "USDT")
        scored.append((activity_score, sym, raw_id, last_px, min_cost))

    if not scored:
        return get_compiled_finalists()

    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[FinalistSetupSchema] = []
    for _, sym, raw_id, last_px, min_cost in scored[:top_n]:
        out.append(
            FinalistSetupSchema(
                symbol=sym,
                binance_symbol=raw_id,
                bias="neutral",
                allowed_regimes=["trending", "mean_reverting", "high_vol"],
                thesis_summary=f"Dynamic 5m liquid mover ({raw_id}) selected for fast mini-scalp profit scraping.",
                confirmed_catalysts=["High 24h USDT perp turnover & tight spread"],
                speculative_catalysts=["Intraday order-flow continuation"],
                value_accrual_mechanism="Short-horizonperp order-flow & micro-volatility capture",
                supply_unlock_note="Intraday hold (<5m target); no multi-day unlock exposure",
                bear_case="Sudden spread widening or micro-reversal stops out 0.35%-0.55% bracket.",
                invalidation_price=max(last_px * 0.50, 1e-8),
                invalidation_condition="50% circuit-breaker dislocation guard",
                min_24h_volume_usd=8_000_000.0,
                min_notional_usd=max(5.0, min_cost),
                stop_atr_mult=1.10,
                target_rr=2.15,
            )
        )
    return out
