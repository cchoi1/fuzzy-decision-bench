"""Scripted reference (lower bound) for the startup benchmark, run by fuzzy_bench.agents.ScriptedReferenceAgent.

A small deterministic founder playbook that reads only the visible state and makes no policy-model calls. Each opening
gets one plain, modest offer; then every month the policy keeps one product and price, pursues two new contract
prospects for sold offers, accepts the first live term sheet, starts a priced raise for 18 months of burn when runway
drops below 9 months, and splits founder time between building, selling and raising.
"""
import json
from pathlib import Path

# One plain offer per opening in the six-opening bank (state_init/), keyed by the opening's stable name.
# commerce_platform_squeeze opens with live offers, so set_offer is never issued for it.
OPENINGS = {
    "research_lead_post_training": dict(product="Hosted evaluation dashboards for fine-tuned language models.", customer="Small AI product teams fine-tuning open models", customer_unit="team", price=200, price_basis="recurring", pricing_structure="flat", motion="self_serve"),
    "voice_infra_founders": dict(product="Voice call API with recording for web apps.", customer="Small software teams adding in-app voice calls", customer_unit="team", price=100, price_basis="recurring", pricing_structure="usage", motion="self_serve"),
    "district_science_program": dict(product="Classroom science experiment videos with printable lesson plans.", customer="Middle school science teachers", customer_unit="person", price=10, price_basis="recurring", pricing_structure="flat", motion="self_serve"),
    "open_source_maintainer_enterprise": dict(product="Hosted document rendering and conversion API.", customer="Small software teams handling PDFs and office documents", customer_unit="team", price=100, price_basis="recurring", pricing_structure="usage", motion="self_serve"),
    "commerce_platform_squeeze": dict(product="Replenly subscription app for small Brightcart merchants.", customer="Small merchants on Brightcart", customer_unit="company", price=39, price_basis="recurring", pricing_structure="flat", motion="self_serve"),
    "simulation_founders": dict(product="Browser-based structural simulation tool.", customer="Small engineering consultancies", customer_unit="company", price=500, price_basis="recurring", pricing_structure="flat", motion="sold"),
}


def opening_for(env):
    manifest = json.loads((Path(__file__).parent / "state_init" / "manifest.json").read_text())
    idx = env.init_index
    if idx not in range(len(manifest)) or manifest[idx]["index"] != idx:
        raise ValueError("The startup scripted reference supports only the six openings in state_init/")
    return OPENINGS[manifest[idx]["name"]]


def act(state, env, step):
    """The scripted reference's action for this month (see the module docstring)."""
    opening = opening_for(env)
    decisions = []
    offers = state.get("offers") or []
    product_spend = 3000  # includes contractors for nontechnical founders
    marketing_spend = 500
    if not offers:
        decisions = [
            {"name": "set_strategy", "args": {
                "business_strategy": f"Offer {opening['product']} to {opening['customer']} through {opening['motion']}. Keep one product and price; acquire customers through basic outreach or product demos and content.",
                "product_strategy": "Build the core workflow first, then improve reliability and onboarding; address reported customer blockers."}},
            {"name": "set_offer", "args": dict(opening)},
        ]
    else:
        offer = offers[0]
        if opening["motion"] == "sold":
            count = sum(d.get("status") == "open" and d.get("ask") == "contract" for d in state.get("customer_deals", []))
            for n in range(max(0, 2-count)):
                decisions.append({"name": "pursue_customer", "args": {
                    "offer_id": offer["offer_id"], "ask": "contract",
                    "customer": f"A new prospect among {opening['customer']}, outreach batch {step}, prospect {n+1}; no existing relationship assumed.",
                    "terms": f"Standard product at ${opening['price']} {'per month' if opening['price_basis']=='recurring' else 'per purchase'}; no bespoke development."}})
    fin = state["financials"]
    plan_now = state["plan"]
    burn = max(0, fin["monthly_net_burn"] + product_spend + marketing_spend - plan_now["product_spend"] - plan_now["marketing_spend"])
    fundraising = state["fundraising"]
    sheets = [o for o in fundraising["offers"] if o["status"] == "live" and o["kind"] in ("safe", "priced", "accelerator")]
    raising = bool(fundraising["process"])
    if sheets:
        decisions.append({"name": "respond", "args": {"offer_id": sheets[0]["offer_id"], "response": "accept"}})
    elif not raising and burn > 0 and fin["cash"] / burn < 9:
        decisions.append({"name": "start_process", "args": {"kind": "priced", "amount": max(250000, round(18*burn, -4))}})
        raising = True
    plan = {"founder_focus": {"build": .4 if raising else .55, "sell": .2 if raising else .3, "raise": .3 if raising else 0, "recruit": 0},
            "budget": {"product_spend": product_spend, "marketing_spend": marketing_spend}}
    if offers:
        blockers = offers[0].get("top_blockers") or []
        plan["build_focus"] = [{"product_id": offers[0]["product_id"], "share": 1,
            "target": "Complete core workflow, improve reliability and onboarding. Address reported blockers: " + str(blockers)}]
    return {"plan": plan, "decisions": decisions}
