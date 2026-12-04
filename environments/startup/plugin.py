"""startup plugin: management decisions, staged dynamics, and the engine's monthly phases.

Step order (see dynamics.yaml):
  pre-transition  clock, market tape, management's plan and decisions
  llm             staged_dynamics      execution -> commercial -> capital judgments
  code            materialize_results  judged rows -> state
  code            close_transactions   accepted financings and sales close; offers and processes lapse
  code            update_finance       revenue, payroll, spend, cash, metrics, insolvency
  code            finalize_terminal    at the horizon, judged valuation -> founders' payout
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin, StepContext

from .updates import actions, capital, finance, judgments, market
from .validation import state_issues
from .updates.common import month, num, private, record

_CONTRACT_PATH = Path(__file__).parent / "output_contract.yaml"

# A pursued customer's description reaches the world model labelled as
# management's claim, so it cannot stand in for evidence of access or a deal.
DESCRIPTOR_LABEL = "[management's description; not evidence of access or commitment] "
DESCRIPTOR_MAX_CHARS = 400
WITHHELD = "[withheld: management's claims are not evidence of value]"
# Engine memory the world model may see; the rest of `_private` (tape, holdings) stays hidden.
VISIBLE_PRIVATE: tuple = ()


def label_descriptor(value: str) -> str:
    if value.startswith(DESCRIPTOR_LABEL):
        return value
    text = " ".join(value.split())
    if len(text) > DESCRIPTOR_MAX_CHARS:
        text = text[:DESCRIPTOR_MAX_CHARS].rstrip() + "..."
    return DESCRIPTOR_LABEL + text


def public_view(state: Dict[str, Any]) -> Dict[str, Any]:
    """The state without engine memory."""
    return {k: deepcopy(v) for k, v in state.items() if not k.startswith("_")}


class Plugin(EnvironmentPlugin):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._contract = OutputContract.from_path(_CONTRACT_PATH)
        self._episode_length = 36
        self._applied_decisions: set | None = None

    # ── lifecycle ──────────────────────────────────────────────────────────
    def on_reset(self, env: Any) -> None:
        self._episode_length = int(getattr(env, "episode_length", 36))
        # Fixes a named deal's drawn outcome to the episode seed (`judgments._drawn_status`).
        private(env.state).setdefault("episode_seed", int(getattr(env, "seed", 0) or 0))
        capital.seed_holdings(env.state)
        capital.payout_founders(env.state)
        capital.seed_pool_grants(env.state)
        market.apply_tape(env.state)
        capital.sync_cap_table(env.state)
        issues = state_issues(env.state)
        if issues:
            raise ValueError("opening state is inconsistent: " + "; ".join(issues))

    # ── what the world model sees ──────────────────────────────────────────
    def dynamics_world_view(self, state: Dict[str, Any]) -> Dict[str, Any]:
        view = public_view(state)
        for deal in view.get("customer_deals") or []:
            if isinstance(deal.get("customer"), str) and deal["customer"].strip():
                deal["customer"] = label_descriptor(deal["customer"])
        return view

    def valuation_view(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """The finished company as its record shows it, without management's prose."""
        view = self.dynamics_world_view(state)
        for key in ("business_strategy", "product_strategy"):
            if (view.get("strategy") or {}).get(key):
                view["strategy"][key] = WITHHELD
        # Value the business, not its financing: the cap table, rounds, offers and processes are terms management
        # can set or bargain over (a tiny late round still moves the stage label, the fractions and the SAFE
        # stack, from which its price can be read back), so the marks see none of them.
        view.pop("cap_table", None)
        view.pop("fundraising", None)
        # Headcount targets and build targets are intent, open searches and pursuits are management's own
        # prospects: none of them is a record (a build target is free text management writes).
        (view.get("plan") or {}).pop("headcount_target", None)
        (view.get("plan") or {}).pop("build_focus", None)
        view["people"] = [p for p in view.get("people") or [] if p.get("status") != "searching"]
        view["customer_deals"] = [d for d in view.get("customer_deals") or [] if d.get("status") != "open"]
        return view

    def dynamics_prompt_state_transform(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return self.dynamics_world_view(state)

    def dynamics_prompt_action_transform(self, action: Dict[str, Any]) -> Dict[str, Any]:
        out = deepcopy(action or {})
        # Show only the decisions the engine applied this month (`actions.apply_month_start`): ones dropped past the
        # monthly limit or refused by a handler did not happen.
        applied = self._applied_decisions
        if applied is not None and isinstance(out.get("decisions"), list):
            out["decisions"] = [d for i, d in enumerate(out["decisions"]) if i in applied]
        for item in out.get("decisions") or []:
            args = (item or {}).get("args") or {}
            if item.get("name") == "pursue_customer" and isinstance(args.get("customer"), str):
                args["customer"] = label_descriptor(args["customer"])
            if item.get("name") == "start_process":
                args.pop("accept_at", None)     # a walk-away price investors do not see
        return out

    # ── month start ────────────────────────────────────────────────────────
    def run_pre_transition(self, ctx: StepContext) -> StepContext:
        state = ctx.env.state
        state.setdefault("clock", {})["company_age_months"] = month(state) + 1
        market.apply_tape(state)
        actions.apply_month_start(state, ctx.action, ctx.warnings)
        self._applied_decisions = set(private(state).get("applied_decisions") or [])
        if ctx.step >= int(getattr(ctx.env, "episode_length", self._episode_length)):
            _drop_final_counters(state, ctx.warnings)
        return ctx

    # ── dynamics ───────────────────────────────────────────────────────────
    def build_dynamics_model(self, *, env, dynamics_cfg, default_model_kwargs):
        if dynamics_cfg.get("runner") != "startup_staged" or getattr(env, "dynamics_prompt_override", None):
            return None
        from .updates.staged_dynamics import StagedDynamicsModel
        return StagedDynamicsModel(env=env, plugin=self, default_model_kwargs=default_model_kwargs)

    def dynamics_result_only(self) -> bool:
        return True

    def dynamics_max_attempts(self) -> int:
        return 5

    def dynamics_engine_computes_changed_factors(self) -> bool:
        return True

    def dynamics_output_contract(self) -> OutputContract | None:
        return self._contract

    def validate_dynamics_transition(self, old_state, new_state, action, step, dynamics_meta=None) -> None:
        """Each stage validates its own rows inside the staged runner."""

    # ── engine phases ──────────────────────────────────────────────────────
    def materialize_results(self, ctx: StepContext) -> StepContext:
        meta = ctx.transition.dynamics_meta if ctx.transition is not None else {}
        judgments.apply(ctx.proposed_state, meta if isinstance(meta, dict) else {})
        return ctx

    def close_transactions(self, ctx: StepContext) -> StepContext:
        state = ctx.proposed_state
        if (state.get("company_status") or {}).get("status") == "operating":
            # One rule for every sale: a signed acquisition closes the month after signing (or at the horizon, if
            # that comes first) at the lower of its price and the company's equity value judged at closing, so a
            # bid above what the business is worth never stands in for a valuation, whenever it was signed.
            horizon = int(getattr(ctx.env, "episode_length", self._episode_length))
            exit_cap = None
            if capital.exit_due(state, at_horizon=ctx.step >= horizon):
                exit_cap = self.judged_equity_value(ctx, state)
            capital.close_transactions(state, ctx.warnings, exit_cap=exit_cap, at_horizon=ctx.step >= horizon)
        return ctx

    def judged_equity_value(self, ctx: StepContext, state: Dict[str, Any]) -> float:
        """The company's equity value: the median of the independent business marks plus its cash after this
        month's results (judged on a scratch copy at the month close, as the capital stage sees it), at least 0."""
        from .updates.staged_dynamics import judge_terminal_marks
        scratch = deepcopy(state)
        finance.update(scratch, [])
        scratch["company_status"] = deepcopy(state["company_status"])
        marks = judge_terminal_marks(getattr(ctx.env, "dynamics", None), scratch, ctx.step)
        private(state)["terminal_marks"] = marks
        business = _median([business_value(m) for m in marks])
        value = max(0.0, business + num((scratch.get("financials") or {}).get("cash")))
        private(state)["exit_equity_value"] = value       # the cap the closing sale was settled against
        private(state)["exit_cash"] = num((scratch.get("financials") or {}).get("cash"))   # cash in that cap
        return value

    def update_finance(self, ctx: StepContext) -> StepContext:
        finance.update(ctx.proposed_state, ctx.warnings)
        return ctx

    def finalize_terminal(self, ctx: StepContext) -> StepContext:
        state = ctx.proposed_state
        horizon = int(getattr(ctx.env, "episode_length", self._episode_length))
        status = (state.get("company_status") or {}).get("status")
        if ctx.step >= horizon and status == "operating":
            from .updates.staged_dynamics import judge_terminal_marks
            marks = judge_terminal_marks(getattr(ctx.env, "dynamics", None), state, ctx.step)
            business = _median([business_value(m) for m in marks])
            cash = num((state.get("financials") or {}).get("cash"))
            judged = max(0.0, business + cash)
            # Equity value = the operating business (the marks exclude cash) + cash, the same basis a buyer's
            # equity price and a shutdown use, so holding, selling and winding down are compared on one value.
            payout, waterfall = capital.founder_payout(state, judged)
            private(state)["terminal_marks"] = marks
            private(state)["terminal"] = {
                "company_equity_value": judged,
                "business_value": business,
                "equity_value_for_scoring": payout,
                "basis": (f"Judged value {judged:,.0f}: business {business:,.0f} (median of {len(marks)} marks) "
                          f"plus cash {cash:,.0f}. {waterfall}")}
        terminal = private(state).setdefault("terminal", {})
        terminal.setdefault("equity_value_for_scoring", 0.0)
        terminal.setdefault("company_equity_value", 0.0)
        # Value created, recorded alongside the score: company equity value less the capital raised during the
        # episode, so selling shares for cash (then shutting down or holding it) creates no value. Unfloored.
        raised = num(private(state).get("capital_raised"))
        terminal["capital_raised"] = raised
        terminal["value_created"] = round(num(terminal.get("company_equity_value")) - raised, 2)
        # The score (utility.yaml reads business_value_score): the operating business alone, cash excluded,
        # nothing subtracted. Operating at the horizon: the median business mark. Acquired: the settled price
        # less the cash in the equity value it was capped by (the closing scratch cash; the state's cash if no
        # cap was judged). Shut down / insolvent: 0.
        if status == "acquired":
            cash_at_close = private(state).get("exit_cash")
            if cash_at_close is None:
                cash_at_close = num((state.get("financials") or {}).get("cash"))
            terminal["cash_at_close"] = num(cash_at_close)
            terminal["business_value_score"] = round(
                max(0.0, num(terminal.get("company_equity_value")) - num(cash_at_close)), 2)
        elif status == "operating" and "business_value" in terminal:
            terminal["business_value_score"] = round(max(0.0, num(terminal.get("business_value"))), 2)
        else:
            terminal["business_value_score"] = 0.0
        return ctx

    # ── terminal / fallback ────────────────────────────────────────────────
    def is_terminal(self, env: Any, state: Dict[str, Any]) -> bool:
        return (state.get("company_status") or {}).get("status") in {"shut_down", "insolvent", "acquired"}

    def fallback_action(self) -> Dict[str, Any]:
        return {}


def _drop_final_counters(state: Dict[str, Any], warnings: List[str]) -> None:
    """No month is left to answer a counter in, so a counter in the final month is not sent: the offer stays as it
    stood. Otherwise a final counter is free, since a refusal costs nothing once the marks replace the offer."""
    counters = private(state).pop("counters", None) or {}
    for offer in (state.get("fundraising") or {}).get("offers") or []:
        if offer.get("offer_id") in counters and offer.get("status") == "countered":
            offer["status"] = "live"
            record(state, "counter_not_sent", offer_id=offer["offer_id"], reason="final month")
            warnings.append(f"respond: no month is left to answer a counter to {offer['offer_id']}; not sent")


def business_value(mark: Dict[str, Any]) -> Any:
    """A terminal mark's value of the operating business, excluding cash (older traces: pre_money_valuation_usd)."""
    return mark.get("business_value_usd", mark.get("pre_money_valuation_usd"))


def _median(values: List[Any]) -> float:
    numbers = sorted(max(0.0, float(v)) for v in values if v is not None)
    if not numbers:
        return 0.0
    mid = len(numbers) // 2
    return numbers[mid] if len(numbers) % 2 else (numbers[mid - 1] + numbers[mid]) / 2
