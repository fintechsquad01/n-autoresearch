#!/usr/bin/env python3
"""
Polymarket Trading Scanner — Asymmetric Opportunity Finder

Targets cheap tails ($0.03-0.20) and catalyst markets (<30 days) on Polymarket.
Uses a 3-model ensemble via OpenRouter + Perplexity Sonar for real-time intelligence.
Outputs ranked opportunities with calibrated probability estimates and Kelly sizing.

Usage:
    OPENROUTER_API_KEY=xxx PERPLEXITY_API_KEY=yyy uv run python polymarket_scanner.py

Optional env vars:
    BANKROLL=2000           # Your trading capital (default: 2000)
    MIN_EDGE=0.05           # Minimum calibrated edge to surface (default: 5%)
    MIN_LIQUIDITY=10000     # Minimum market liquidity (default: $10k)
    MAX_POSITION_PCT=0.05   # Max % of bankroll per position (default: 5%)
    SCAN_LIMIT=10           # How many top targets to deep-research (default: 10)
"""

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
PERPLEXITY_API_KEY = os.environ.get("PERPLEXITY_API_KEY", "")
BANKROLL = float(os.environ.get("BANKROLL", "2000"))

# Trading thresholds
MIN_EDGE = float(os.environ.get("MIN_EDGE", "0.05"))
MIN_LIQUIDITY = float(os.environ.get("MIN_LIQUIDITY", "10000"))
MAX_POSITION_PCT = float(os.environ.get("MAX_POSITION_PCT", "0.05"))
FEE_BUFFER = float(os.environ.get("FEE_BUFFER", "0.025"))
CALIBRATION_SHRINKAGE = float(os.environ.get("CALIBRATION_SHRINKAGE", "0.30"))
SCAN_LIMIT = int(os.environ.get("SCAN_LIMIT", "10"))

# 3-model ensemble
MODELS = {
    "screener": os.environ.get("MODEL_SCREENER", "qwen/qwen3-235b-a22b:free"),
    "reasoner": os.environ.get("MODEL_REASONER", "deepseek/deepseek-r1"),
    "analyst": os.environ.get("MODEL_ANALYST", "anthropic/claude-sonnet-4"),
}

GAMMA_API_BASE = "https://gamma-api.polymarket.com"
RESULTS_CSV = Path(__file__).parent / "results.csv"

# ---------------------------------------------------------------------------
# API Clients
# ---------------------------------------------------------------------------


def get_openrouter_client() -> OpenAI:
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set.")
        sys.exit(1)
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )


def get_sonar_client() -> OpenAI | None:
    if not PERPLEXITY_API_KEY:
        print("WARNING: PERPLEXITY_API_KEY not set. Skipping Sonar real-time research.")
        return None
    return OpenAI(
        base_url="https://api.perplexity.ai",
        api_key=PERPLEXITY_API_KEY,
    )


# ---------------------------------------------------------------------------
# 1. Fetch markets from Polymarket Gamma API
# ---------------------------------------------------------------------------


def fetch_gamma_markets() -> list[dict]:
    """Fetch active, non-closed markets from Polymarket Gamma API."""
    markets = []
    url = f"{GAMMA_API_BASE}/markets"
    offset = 0
    limit = 100

    print("Fetching markets from Polymarket...")
    while True:
        try:
            resp = requests.get(
                url,
                params={"active": "true", "closed": "false", "limit": limit, "offset": offset},
                timeout=30,
            )
            resp.raise_for_status()
            batch = resp.json()
        except Exception as e:
            print(f"  Error fetching markets (offset={offset}): {e}")
            break

        if not batch:
            break

        markets.extend(batch)
        print(f"  Fetched {len(markets)} markets...")

        if len(batch) < limit:
            break
        offset += limit
        time.sleep(0.3)  # Rate limit courtesy

    print(f"Total markets fetched: {len(markets)}")
    return markets


# ---------------------------------------------------------------------------
# 2. Target asymmetric opportunities
# ---------------------------------------------------------------------------


def parse_prices(market: dict) -> tuple[float, float]:
    """Extract YES/NO prices from market data."""
    prices_raw = market.get("outcomePrices", "[]")
    if isinstance(prices_raw, str):
        try:
            prices = json.loads(prices_raw)
        except json.JSONDecodeError:
            return 0.5, 0.5
    else:
        prices = prices_raw

    if prices and len(prices) >= 2:
        return float(prices[0]), float(prices[1])
    elif prices and len(prices) == 1:
        return float(prices[0]), 1.0 - float(prices[0])
    return 0.5, 0.5


def parse_end_date(market: dict) -> datetime | None:
    """Parse market end date."""
    end_str = market.get("endDate") or market.get("end_date_iso")
    if not end_str:
        return None
    try:
        if end_str.endswith("Z"):
            end_str = end_str[:-1] + "+00:00"
        return datetime.fromisoformat(end_str)
    except (ValueError, TypeError):
        return None


def find_asymmetric_targets(markets: list[dict]) -> list[dict]:
    """Filter and rank markets by asymmetric opportunity potential."""
    now = datetime.now(timezone.utc)
    targets = []

    for m in markets:
        yes_price, no_price = parse_prices(m)
        liquidity = float(m.get("liquidity", 0) or 0)
        volume = float(m.get("volume", 0) or 0)

        if liquidity < MIN_LIQUIDITY:
            continue

        end_date = parse_end_date(m)
        if end_date:
            days_to_resolve = (end_date - now).days
        else:
            days_to_resolve = 999

        # Already resolved or too far out
        if days_to_resolve <= 0:
            continue

        # --- Asymmetric targets only ---
        cheap_side = min(yes_price, no_price)

        # Cheap tail: one side priced $0.03-$0.20 (5x-33x payout)
        is_cheap_tail = 0.03 <= cheap_side <= 0.20

        # Catalyst: resolving within 30 days
        is_catalyst = 0 < days_to_resolve <= 30

        if not (is_cheap_tail or is_catalyst):
            continue

        # Skip near-resolved (both sides > 0.92 or < 0.08)
        if (yes_price > 0.95 or yes_price < 0.05) and (no_price > 0.95 or no_price < 0.05):
            continue

        # Score by structural asymmetry
        payout = 1.0 / cheap_side if cheap_side > 0 else 1
        asymmetry_score = payout * (liquidity / 100000)
        if is_catalyst:
            asymmetry_score *= 1.5
        if is_cheap_tail and is_catalyst:
            asymmetry_score *= 2.0  # Both signals = extra priority

        targets.append({
            "question": m.get("question", "Unknown"),
            "description": m.get("description", ""),
            "condition_id": m.get("conditionId", m.get("condition_id", "")),
            "market_slug": m.get("slug", ""),
            "yes_price": yes_price,
            "no_price": no_price,
            "liquidity": liquidity,
            "volume": volume,
            "end_date": end_date.isoformat() if end_date else "unknown",
            "days_to_resolve": days_to_resolve,
            "cheap_side": cheap_side,
            "is_cheap_tail": is_cheap_tail,
            "is_catalyst": is_catalyst,
            "asymmetry_score": asymmetry_score,
        })

    # Rank by asymmetry score, return top N
    targets.sort(key=lambda x: x["asymmetry_score"], reverse=True)
    return targets[:SCAN_LIMIT]


# ---------------------------------------------------------------------------
# 3. Perplexity Sonar — real-time intelligence
# ---------------------------------------------------------------------------


def sonar_research(client: OpenAI, market: dict) -> str:
    """Gather real-time intelligence about a market via Perplexity Sonar."""
    question = market["question"]
    try:
        response = client.chat.completions.create(
            model="sonar",
            messages=[{
                "role": "user",
                "content": (
                    f"What is the latest news, expert analysis, and social media sentiment "
                    f"about this prediction market question: \"{question}\"?\n\n"
                    f"Focus on developments in the last 7 days. Include specific facts, "
                    f"dates, expert opinions, and any signals that would help estimate "
                    f"the probability of this outcome. Be concise but comprehensive."
                ),
            }],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"  Sonar error for '{question[:50]}...': {e}")
        return "(Sonar research unavailable)"


# ---------------------------------------------------------------------------
# 4. Three-model ensemble — probability estimation
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "screener": (
        "You are a quick probability screener for prediction markets. "
        "Estimate the probability based on base rates and obvious signals. "
        "Be calibrated: when you say 70%, similar events should happen 70% of the time. "
        "Respond with ONLY a JSON object."
    ),
    "reasoner": (
        "You are a contrarian analyst for prediction markets. Your job is to find what "
        "the market is getting WRONG. Play devil's advocate. Look for overlooked evidence, "
        "ignored base rates, and narrative biases. Challenge the consensus. "
        "Respond with ONLY a JSON object."
    ),
    "analyst": (
        "You are a superforecaster analyzing prediction markets. Your edge comes from:\n"
        "1. HISTORICAL ANALOGIES: Find 3-5 closest past events and their outcomes\n"
        "2. BASE RATES: What % of similar events actually happen? Anchor on data, not narrative\n"
        "3. CROSS-DOMAIN SIGNALS: What related events in other domains inform this?\n"
        "4. EXPERT SYNTHESIS: Weigh different expert perspectives, not just consensus\n"
        "5. CONTRARIAN CHECK: What is the market ignoring? What evidence goes against the crowd?\n\n"
        "Be calibrated. When you say 70%, it should happen 70% of the time. "
        "The market price is crowd consensus — it can be wrong, especially on complex questions.\n"
        "Respond with ONLY a JSON object."
    ),
}

RESPONSE_SCHEMA = """Respond with this exact JSON structure:
{
  "probability": <float 0-1, your estimate of YES outcome>,
  "confidence": <float 0-1, how confident you are in your estimate>,
  "reasoning": "<1-3 sentence summary of your reasoning>",
  "base_rate": "<historical base rate for this type of event>",
  "market_blind_spots": "<what the crowd appears to be missing, or 'none'>",
  "strongest_counter": "<best argument against your estimate>",
  "resolution_clarity": "<clear|ambiguous|unclear>"
}"""


def build_research_prompt(market: dict, sonar_intel: str) -> str:
    """Build the user prompt for probability estimation."""
    parts = [
        f"MARKET QUESTION: {market['question']}",
    ]
    if market.get("description"):
        desc = market["description"][:1000]
        parts.append(f"DESCRIPTION: {desc}")

    parts.append(f"CURRENT YES PRICE: ${market['yes_price']:.2f}")
    parts.append(f"CURRENT NO PRICE: ${market['no_price']:.2f}")
    parts.append(f"RESOLVES: {market['end_date']} ({market['days_to_resolve']} days)")
    parts.append(f"LIQUIDITY: ${market['liquidity']:,.0f}  |  VOLUME: ${market['volume']:,.0f}")

    if sonar_intel and sonar_intel != "(Sonar research unavailable)":
        parts.append(f"\nLATEST INTELLIGENCE (real-time search):\n{sonar_intel}")

    parts.append(f"\n{RESPONSE_SCHEMA}")
    return "\n".join(parts)


def parse_llm_response(text: str) -> dict | None:
    """Parse JSON from LLM response, handling markdown code blocks."""
    text = text.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
    return None


def single_model_estimate(
    client: OpenAI, role: str, model_id: str, market: dict, sonar_intel: str
) -> dict | None:
    """Get probability estimate from a single model."""
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPTS[role]},
                {"role": "user", "content": build_research_prompt(market, sonar_intel)},
            ],
            temperature=0.3,
        )
        content = response.choices[0].message.content or ""
        parsed = parse_llm_response(content)
        if parsed and "probability" in parsed:
            return parsed
        print(f"    {role} ({model_id}): failed to parse response")
        return None
    except Exception as e:
        print(f"    {role} ({model_id}): error — {e}")
        return None


def ensemble_estimate(
    client: OpenAI, market: dict, sonar_intel: str
) -> tuple[float, float, list[dict]]:
    """Run 3-model ensemble and return averaged probability + confidence."""
    estimates = []

    for role, model_id in MODELS.items():
        print(f"    Querying {role} ({model_id})...")
        est = single_model_estimate(client, role, model_id, market, sonar_intel)
        if est:
            estimates.append({"role": role, "model": model_id, **est})

    if not estimates:
        return 0.5, 0.0, []

    # Average probabilities
    probs = [e["probability"] for e in estimates]
    avg_prob = sum(probs) / len(probs)

    # Disagreement → confidence adjustment
    spread = max(probs) - min(probs)
    if spread < 0.05:
        confidence_adj = 1.0   # Strong consensus
    elif spread < 0.15:
        confidence_adj = 0.7   # Moderate agreement
    else:
        confidence_adj = 0.4   # High disagreement

    # Also factor in per-model confidence
    avg_confidence = sum(float(e.get("confidence", 0.5)) for e in estimates) / len(estimates)
    final_confidence = min(confidence_adj, avg_confidence)

    return avg_prob, final_confidence, estimates


# ---------------------------------------------------------------------------
# 5. Calibration layer
# ---------------------------------------------------------------------------


def calibrate(llm_estimate: float, market_price: float, confidence: float) -> float:
    """Pull LLM estimate toward market price to correct overconfidence.

    Higher confidence → less shrinkage toward market.
    Lower confidence → more shrinkage (trust the market more).
    """
    shrinkage = CALIBRATION_SHRINKAGE * (1 - confidence * 0.5)
    calibrated = llm_estimate * (1 - shrinkage) + market_price * shrinkage
    return calibrated


# ---------------------------------------------------------------------------
# 6. Edge calculation + Kelly sizing
# ---------------------------------------------------------------------------


def calculate_opportunity(
    market: dict, calibrated_prob: float, raw_prob: float, confidence: float
) -> dict | None:
    """Calculate trading edge and optimal position size."""
    yes_price = market["yes_price"]
    no_price = market["no_price"]

    # Edge on YES side
    yes_edge = calibrated_prob - yes_price
    # Edge on NO side
    no_edge = (1 - calibrated_prob) - no_price

    # Pick the better side
    if abs(no_edge) > abs(yes_edge) and no_edge > 0:
        side, edge, price = "NO", no_edge, no_price
        win_prob = 1 - calibrated_prob
    elif yes_edge > 0:
        side, edge, price = "YES", yes_edge, yes_price
        win_prob = calibrated_prob
    else:
        return None  # No edge on either side

    # Subtract fee buffer
    net_edge = edge - FEE_BUFFER
    if net_edge <= 0:
        return None

    # Kelly criterion: f* = (b*p - q) / b
    payout_multiple = 1.0 / price if price > 0 else 1
    b = payout_multiple - 1
    q = 1 - win_prob
    kelly = (b * win_prob - q) / b if b > 0 else 0

    # Fractional Kelly (25%) for safety, capped at MAX_POSITION_PCT
    position_frac = max(0, min(kelly * 0.25, MAX_POSITION_PCT))
    position_size = BANKROLL * position_frac

    if position_size < 1:
        return None  # Too small to bother

    return {
        "side": side,
        "price": price,
        "edge": net_edge,
        "raw_edge": edge,
        "payout_multiple": round(payout_multiple, 1),
        "kelly_fraction": round(kelly, 4),
        "position_size": round(position_size, 2),
        "position_pct": round(position_frac * 100, 1),
        "expected_value": round(net_edge * payout_multiple, 3),
    }


# ---------------------------------------------------------------------------
# 7. Output display
# ---------------------------------------------------------------------------


def display_results(opportunities: list[dict]) -> None:
    """Print ranked opportunities table."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    print("\n" + "=" * 70)
    print(f"  POLYMARKET SCANNER — {now_str}")
    print(f"  Bankroll: ${BANKROLL:,.0f}  |  Min Edge: {MIN_EDGE*100:.0f}%  |  "
          f"Fee Buffer: {FEE_BUFFER*100:.1f}%")
    print("=" * 70)

    if not opportunities:
        print("\n  No opportunities found above threshold.\n")
        return

    for i, opp in enumerate(opportunities, 1):
        m = opp["market"]
        o = opp["opportunity"]
        print(f"\n#{i}  BUY {o['side']} @ ${o['price']:.2f}  |  "
              f"Edge: +{o['edge']*100:.1f}%  |  Payout: {o['payout_multiple']}x  |  "
              f"EV: {o['expected_value']:.2f}x")
        print(f"    \"{m['question'][:80]}\"")
        print(f"    LLM Est: {opp['calibrated_prob']*100:.1f}% "
              f"(raw: {opp['raw_prob']*100:.1f}%)  |  "
              f"Confidence: {opp['confidence']:.2f}")
        print(f"    Resolves: {m['days_to_resolve']}d  |  "
              f"Liquidity: ${m['liquidity']:,.0f}  |  "
              f"Volume: ${m['volume']:,.0f}")
        print(f"    Kelly size: ${o['position_size']:.0f} "
              f"({o['position_pct']}% of bankroll)")

        # Show resolution clarity if available
        clarity = opp.get("resolution_clarity", "unknown")
        if clarity in ("ambiguous", "unclear"):
            print(f"    ** WARNING: Resolution clarity = {clarity} — consider skipping **")

        # Show ensemble details
        for est in opp.get("estimates", []):
            print(f"      {est['role']:>10}: {est['probability']*100:.1f}% — "
                  f"{est.get('reasoning', 'N/A')[:60]}")

        print("-" * 70)

    print()


# ---------------------------------------------------------------------------
# 8. CSV logging for accuracy tracking
# ---------------------------------------------------------------------------


def log_to_csv(opportunities: list[dict]) -> None:
    """Append scan results to CSV for calibration tracking."""
    file_exists = RESULTS_CSV.exists()

    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "date", "market_id", "question", "side", "market_price",
                "llm_raw", "llm_calibrated", "confidence", "edge",
                "resolution_clarity", "position_size", "actual_outcome",
            ])

        for opp in opportunities:
            m = opp["market"]
            o = opp["opportunity"]
            writer.writerow([
                datetime.now(timezone.utc).isoformat(),
                m.get("condition_id", ""),
                m["question"][:100],
                o["side"],
                o["price"],
                round(opp["raw_prob"], 4),
                round(opp["calibrated_prob"], 4),
                round(opp["confidence"], 4),
                round(o["edge"], 4),
                opp.get("resolution_clarity", "unknown"),
                o["position_size"],
                "",  # actual_outcome — fill in manually after resolution
            ])

    print(f"Results logged to {RESULTS_CSV}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("  Polymarket Asymmetric Opportunity Scanner")
    print("  Deep Research Edge — 3-Model Ensemble")
    print("=" * 70)
    print()

    # Init clients
    or_client = get_openrouter_client()
    sonar_client = get_sonar_client()

    # 1. Fetch markets
    markets = fetch_gamma_markets()
    if not markets:
        print("No markets found. Check your internet connection.")
        return

    # 2. Target asymmetric opportunities
    targets = find_asymmetric_targets(markets)
    print(f"\nTargeted {len(targets)} asymmetric opportunities from {len(markets)} markets")
    if not targets:
        print("No asymmetric targets found matching criteria.")
        return

    for t in targets:
        tag = []
        if t["is_cheap_tail"]:
            tag.append(f"TAIL@${t['cheap_side']:.2f}")
        if t["is_catalyst"]:
            tag.append(f"CATALYST@{t['days_to_resolve']}d")
        print(f"  [{', '.join(tag)}] {t['question'][:65]}")

    # 3. Deep research on each target
    print(f"\nRunning deep research on {len(targets)} targets...\n")
    opportunities = []

    for i, market in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] Researching: {market['question'][:60]}...")

        # Stage 1: Sonar real-time intel
        sonar_intel = ""
        if sonar_client:
            print("  Stage 1: Sonar real-time intelligence...")
            sonar_intel = sonar_research(sonar_client, market)

        # Stage 2: 3-model ensemble
        print("  Stage 2: 3-model ensemble estimation...")
        raw_prob, confidence, estimates = ensemble_estimate(or_client, market, sonar_intel)

        if not estimates:
            print("  Skipped — no model responses.")
            continue

        # 4. Calibrate
        ref_price = market["yes_price"]  # Calibrate against YES price
        calibrated_prob = calibrate(raw_prob, ref_price, confidence)

        # 5. Edge + Kelly
        opp = calculate_opportunity(market, calibrated_prob, raw_prob, confidence)

        # Get resolution clarity from analyst if available
        resolution_clarity = "unknown"
        for est in estimates:
            if est.get("resolution_clarity"):
                resolution_clarity = est["resolution_clarity"]
                break

        # Skip ambiguous resolution
        if resolution_clarity in ("ambiguous", "unclear"):
            print(f"  WARNING: Resolution clarity = {resolution_clarity}")

        # Skip low confidence
        if confidence < 0.4:
            print(f"  Skipped — confidence too low ({confidence:.2f})")
            continue

        if opp and opp["edge"] >= MIN_EDGE:
            opportunities.append({
                "market": market,
                "opportunity": opp,
                "raw_prob": raw_prob,
                "calibrated_prob": calibrated_prob,
                "confidence": confidence,
                "resolution_clarity": resolution_clarity,
                "estimates": estimates,
            })
            print(f"  OPPORTUNITY: BUY {opp['side']} @ ${opp['price']:.2f}, "
                  f"edge={opp['edge']*100:.1f}%, size=${opp['position_size']:.0f}")
        else:
            edge_val = opp["edge"] * 100 if opp else 0
            print(f"  No edge (net edge: {edge_val:.1f}% after fees)")

        print()

    # 6. Sort by expected value and display
    opportunities.sort(key=lambda x: x["opportunity"]["expected_value"], reverse=True)
    display_results(opportunities)

    # 7. Log to CSV
    if opportunities:
        log_to_csv(opportunities)

    # Summary
    total_suggested = sum(o["opportunity"]["position_size"] for o in opportunities)
    print(f"Summary: {len(opportunities)} opportunities, "
          f"${total_suggested:,.0f} total suggested deployment "
          f"({total_suggested/BANKROLL*100:.0f}% of bankroll)")


if __name__ == "__main__":
    main()
