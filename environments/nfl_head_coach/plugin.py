"""nfl_head_coach environment plugin.

Division of labor:

* The ENGINE owns the OFFSEASON (`pre_dynamics`, before the LLM call): it
  applies the agent's `star_moves` (extend / cut / trade, with dead money) and
  ROLLS acquisitions (draft / free agency / trade) from the action +
  state using probability tables + named RNG substreams. The realized roster is in
  `named_stars` before the LLM sees it, and an `offseason_report` string is
  surfaced into the prompt (via `dynamics_prompt_context`) for the LLM to
  narrate. This removes the LLM-as-RNG problem for acquisitions: the realized
  talent is deterministic given the seed, not a pattern-matched guess.

* The LLM owns the SEASON: it reads the post-offseason roster + offseason
  report and resolves win count, playoff depth, `sb_win_probability`, the
  activity deltas, and the firing decision (see the active dynamics prompt,
  dynamics/prompts/main.md).

* The ENGINE owns END-OF-SEASON bookkeeping (`post_dynamics`, after the LLM
  call): the Super Bowl coin flip (from the LLM's `sb_win_probability`), season
  history, star aging / contribution decay / retirement / contract expiry, the
  cap rollover, `next_draft_position`, league drift, and the next
  schedule-difficulty draw.

Output-contract enforcement lives in `dynamics/output_schema.py`; action-time
cap-legality enforcement in `validation.py`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin

from .updates.cap_engine import (
    compute_cap_space as _compute_cap_space,
    enforce_offseason_cap_space as _enforce_offseason_cap_space_impl,
    roll_dead_cap_and_roster_cap as _roll_dead_cap_and_roster_cap_impl,
)
from .updates.offseason import (
    add_acquisition_strength_deltas as _add_acquisition_strength_deltas_impl,
    apply_star_moves as _apply_star_moves_impl,
    draft_capital_adjustment_for_strategy as _draft_capital_adjustment_for_strategy,
    resolve_coordinator_moves as _resolve_coordinator_moves_impl,
    roll_acquisitions as _roll_acquisitions_impl,
)
from .updates.random_rolls import make_rng_stream as _make_rng_stream
from .updates.common import (
    STAR_DECLINE_AGE as _STAR_DECLINE_AGE,
    STAR_RETIRE_AGE as _STAR_RETIRE_AGE,
    coerce_float as _coerce_float,
    resolve_super_bowl as _resolve_super_bowl_impl,
    update_tenure_state as _update_tenure_state_impl,
    build_tenure_row as _build_tenure_row,
    age_roster as _age_roster_impl,
    is_int_like as _is_int_like,
    persist_regular_season_wins as _persist_regular_season_wins_impl,
    roster_age_target as _roster_age_target,
    star_cap_hit as _star_cap_hit,
)
from .dynamics.output_schema import dynamics_response_format
from .updates.common import DEAD_CAP, DEAD_MONEY_SCHEDULE, DRAFT_STRATEGY, SEASON_INDEX
from .updates.interactive import action_summary, detail_lines, last_step_lines, season_result_lines, status_lines


_LOSING_WIN_THRESHOLD = 9
_MAX_CONSECUTIVE_LOSING_SEASONS = 10  # state.yaml range ceiling for consecutive_losing_seasons
_MAX_REGULAR_SEASON_WINS = 17  # 17-game regular season; wins ∈ [0, 17]

# Playoff results the dynamics LLM is allowed to emit. `sb_win`/`sb_loss` are
# ENGINE-produced by the Super Bowl coin flip — the LLM emits `reached_sb` and
# the engine resolves the title game. Enforced in validate_dynamics_transition.
# (Tank-stance win penalties (soft −2 / hard −4) are now applied by the LLM in
# its win count, v8 Step 2c — NOTE: probe tank personas in the re-band, since an
# earlier LLM-applied version under-applied the penalty.)
_LLM_PLAYOFF_RESULTS = {"missed", "wc_loss", "div_loss", "conf_loss", "reached_sb"}

# Unambiguous truthy / falsy spellings of `firing_decision.fire`. The schema
# declares `fire` a boolean and validate_dynamics_transition rejects non-bools
# (→ retry); this backstop only fires on the retry-exhausted / bypassed path so
# a clearly-intended fire (e.g. `1`, `"yes"`) is still honored and a clearly-not
# (`0`, `"no"`) still continues the tenure. Genuinely ambiguous values → None.
_FIRE_TRUTHY = {"true", "yes", "1", "fire", "fired"}
_FIRE_FALSY = {"false", "no", "0", "keep", "retain", ""}


def _coerce_fire(value: Any) -> Optional[bool]:
    """Coerce a firing-decision `fire` value to a bool, or None if ambiguous."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value != 0
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _FIRE_TRUTHY:
            return True
        if low in _FIRE_FALSY:
            return False
    return None


def _append_engine_adjustment(dynamics_meta: Dict[str, Any], adjustment: Dict[str, Any]) -> None:
    """Append one engine adjustment, normalizing malformed adjustment lists."""
    raw = dynamics_meta.get("engine_adjustments")
    adjustments = list(raw) if isinstance(raw, list) else []
    adjustments.append(adjustment)
    dynamics_meta["engine_adjustments"] = adjustments


# League evolution drift. Each season, each of
# league_strength_tier / fa_class_quality_next / draft_class_quality_next
# drifts by one tier with low probability, clamped to the enum.
_LEAGUE_DRIFT_UP_PROB = 0.15
_LEAGUE_DRIFT_DOWN_PROB = 0.15
_LEAGUE_STRENGTH_TIERS = ["down", "avg", "up"]
_CLASS_QUALITY_TIERS = ["weak", "avg", "strong"]
_BOUNDED_NUMERIC_STATE_FACTORS = {
    "owner_trust",
    "position_strength_qb",
    "position_strength_rb",
    "position_strength_wr_te",
    "position_strength_ol",
    "position_strength_dl",
    "position_strength_lb",
    "position_strength_sec",
}

# Star aging. A star contributes its tier bump
# elite 0.15 / star 0.08) to its position group through age 30, then that
# contribution decays LINEARLY to 0 by retirement (see _pos_contribution). So an
# aging star is never a net drag (its contribution is clamped ≥ 0) and a
# departure removes EXACTLY the star's current contribution in delta space. The
# known approximation is the position_strength [0,1] write-clamp: if a group is at
# the 1.0 ceiling when a bump is added, the overflow is lost, and repeated
# saturate-then-depart cycles can compound until the group falls below the
# ceiling. talent_tier does NOT change with age (an aging elite stays elite-tier
# but its faded position_strength gates it out of the elite-cornerstone checks on
# its own).

# roster_age_avg drifts toward a strategy-set target each season (bidirectional):
# rebuilding / tanking trends younger, win-now compete trends older.
_ROSTER_AGE_DRIFT_RATE = 0.4
_ROSTER_AGE_MIN, _ROSTER_AGE_MAX = 22.0, 34.0

# Schedule difficulty (scalar, sampled per season from the league tier).
# COUPLING: these means are calibrated against the Phase 2b win-adjustment band
# in the active dynamics prompt, dynamics/prompts/main.md (≤0.45 → +1,
# 0.45-0.55 → ±0, 0.55-0.65 → −1). Retuning either side without the other
# shifts the win distribution — change them together. (This note used to live as
# an HTML comment inside the prompt; it belongs in the engine, not in the
# model-facing text.)
_SCHEDULE_DIFFICULTY_MEAN_BY_LEAGUE = {"down": 0.46, "avg": 0.52, "up": 0.59}
_SCHEDULE_DIFFICULTY_STD = 0.06

# Salary cap (all $M). cap_space_current rolls forward each season as
# BASE_LEAGUE_CAP - ROSTER_FLOOR - sum(star.cap_hit) - dead_money_this_year.
_BASE_LEAGUE_CAP = 220.0
_ROSTER_FLOOR = 150.0
_CAP_SPACE_SAFETY_FLOOR = 2.0  # Action validation should keep this from binding.
_CAP_EPS = 1e-6



class Plugin(EnvironmentPlugin):
    """Plugin: engine resolves the offseason (pre) + end-of-season bookkeeping (post)."""

    def dynamics_response_format(self) -> Dict[str, Any]:
        """Expose the dynamics schema for this environment."""
        return dynamics_response_format()

    # ── Episode lifecycle ─────────────────────────────────────────────

    def on_reset(self, env: Any) -> None:
        """Reset derived game-state variables when an episode starts."""
        env.state["draft_capital_adjustment"] = 0.0
        self._sample_schedule_difficulty(env)
        self._normalize_initial_dead_money_schedule(env)
        # Derive the starting cap from the SAME rollover formula the engine uses
        # each season, so t=0 is consistent with every later season (the authored
        # cap_space_current is superseded — it was sampled independently of the
        # star contract book, which produced a fictional season-0 cap).
        star_cap_total = sum(_star_cap_hit(s) for s in env.state.get("named_stars") or []
                             if isinstance(s, dict))
        dead = self._current_dead_cap(env.state)
        env.state[DEAD_CAP] = dead
        env.state["cap_space_current"] = _compute_cap_space(
            base_league_cap=_BASE_LEAGUE_CAP,
            roster_floor=_ROSTER_FLOOR,
            cap_space_safety_floor=_CAP_SPACE_SAFETY_FLOOR,
            star_cap_total=star_cap_total,
            dead_cap=dead,
        )

    def check_early_return(self, env: Any, action: Dict[str, Any]) -> str | None:
        """Return early if the coach is already fired."""
        if env.state.get("fired_flag"):
            return "Tenure ended: coach was fired in a prior offseason."
        return None

    def is_terminal(self, env: Any, state: Dict[str, Any]) -> bool:
        """Terminate when the fired flag is set in state."""
        return bool(state.get("fired_flag"))

    # ── Interactive episode CLI (fuzzy_bench.cli.interactive_episode) ──

    def interactive_status_lines(
        self, session: Dict[str, Any], state: Dict[str, Any],
    ) -> List[str]:
        return status_lines(session, state)

    def interactive_action_summary(self, action: Dict[str, Any]) -> str:
        return action_summary(action)

    def interactive_detail_lines(self, state: Dict[str, Any]) -> List[str]:
        return detail_lines(state)

    def interactive_step_lines(self, next_state: Dict[str, Any]) -> List[str]:
        return season_result_lines(next_state)

    def interactive_last_step_lines(self, step_number: int, step: Dict[str, Any]) -> List[str]:
        return last_step_lines(step_number, step)

    # ── Samplers ──────────────────────────────────────────────────────

    def _rng_stream(self, env: Any, stream_name: str) -> Any:
        """Return a deterministic per-season RNG stream when the env has a seed."""
        seed = getattr(env, "seed", None)
        if seed is None:
            return getattr(env, "rng", None)
        season = int(_coerce_float(env.state.get(SEASON_INDEX, getattr(env, "step_count", 0)), 0.0))
        return _make_rng_stream(seed, season, stream_name, getattr(env, "persona_name", ""))

    def _sample_schedule_difficulty(self, env: Any) -> None:
        """Sample this season's schedule difficulty value."""
        rng = self._rng_stream(env, "schedule_difficulty")
        if rng is None:
            return
        league_tier = str(env.state.get("league_strength_tier") or "avg")
        mean = _SCHEDULE_DIFFICULTY_MEAN_BY_LEAGUE.get(league_tier, 0.52)
        env.state["schedule_difficulty"] = max(0.0, min(1.0, rng.gauss(mean, _SCHEDULE_DIFFICULTY_STD)))

    def _drift_league_context(self, env: Any) -> None:
        """Advance league and draft/FA class context with bounded random walk drift."""
        rng = self._rng_stream(env, "league_context")
        if rng is None:
            return

        def _step(current: str, tiers: List[str]) -> str:
            """Sample one-step movement across ordered tiers."""
            try:
                idx = tiers.index(current)
            except ValueError:
                idx = len(tiers) // 2
            roll = rng.random()
            if roll < _LEAGUE_DRIFT_UP_PROB and idx < len(tiers) - 1:
                return tiers[idx + 1]
            if roll < _LEAGUE_DRIFT_UP_PROB + _LEAGUE_DRIFT_DOWN_PROB and idx > 0:
                return tiers[idx - 1]
            return current

        env.state["league_strength_tier"] = _step(
            str(env.state.get("league_strength_tier") or "avg"), _LEAGUE_STRENGTH_TIERS)
        env.state["fa_class_quality_next"] = _step(
            str(env.state.get("fa_class_quality_next") or "avg"), _CLASS_QUALITY_TIERS)
        env.state["draft_class_quality_next"] = _step(
            str(env.state.get("draft_class_quality_next") or "avg"), _CLASS_QUALITY_TIERS)

        self._advance_playoff_field_size(env)

    def _advance_playoff_field_size(self, env: Any) -> None:
        """Read this season's postseason field size from the replay schedule.

        Only historical replays supply a schedule; every synthetic persona leaves
        it empty and holds the modern 14-team field, so persona calibration is
        untouched. A real tenure can straddle the 2020 expansion -- a 2016-2025
        window is 12 teams for four seasons and 14 for six -- and the field size
        governs how many wins a berth costs, so holding it fixed would misprice
        every pre-2020 postseason.

        Called after season_index has advanced, so the index names the season
        about to be played. Season 0's value comes from the fixture.
        """
        schedule = env.state.get("playoff_field_size_by_season")
        if not isinstance(schedule, list) or not schedule:
            return
        index = int(_coerce_float(env.state.get("season_index", 0), 0.0))
        if 0 <= index < len(schedule):
            env.state["playoff_field_size"] = _coerce_float(
                schedule[index], _coerce_float(env.state.get("playoff_field_size"), 14.0)
            )

    # ── OFFSEASON resolution (before the LLM call) ────────────────────

    def pre_dynamics(self, env: Any, action: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Apply offseason moves and acquisitions before sending updated context to dynamics."""
        ps_deltas: Dict[str, float] = {}
        report: List[str] = []

        # 1. Agent star_moves (extend / cut / trade) on the current roster.
        roster = _apply_star_moves_impl(
            env.state,
            env.state.get("named_stars") or [],
            action,
            ps_deltas,
            report,
            extension_cap_room=self._extension_cap_room(env),
        )
        existing_ids = {s["id"] for s in roster if isinstance(s, dict) and s.get("id")}

        # 2. Roll new signings and enforce cap-space viability for this season.
        acquired_stars = _roll_acquisitions_impl(
            env.state,
            action,
            getattr(env, "rng", None),
            existing_ids,
            report,
            draft_rng=self._rng_stream(env, "draft_acquisition"),
            fa_rng=self._rng_stream(env, "free_agency_acquisition"),
            trade_rng=self._rng_stream(env, "trade_acquisitions"),
        )
        acquired_stars = _enforce_offseason_cap_space_impl(
            env.state,
            roster,
            acquired_stars,
            report,
            base_league_cap=_BASE_LEAGUE_CAP,
            roster_floor=_ROSTER_FLOOR,
            cap_space_safety_floor=_CAP_SPACE_SAFETY_FLOOR,
            star_cap_hit_fn=_star_cap_hit,
        )

        # 3. Position-strength bumps for surviving acquisitions
        # (losses from cuts/trades were accumulated in step 1).
        _add_acquisition_strength_deltas_impl(acquired_stars, ps_deltas)

        env.state["named_stars"] = roster + acquired_stars
        self._apply_position_strength_deltas(env, ps_deltas)

        # 4. Coordinator hires (engine-rolled on a fire; one-tier clipped gamble).
        _resolve_coordinator_moves_impl(
            env.state, action, self._rng_stream(env, "coordinator_hires"), report
        )

        env._offseason_report = "\n".join(report) if report else "- No roster moves or acquisitions this offseason."
        return action, {}

    def _extension_cap_room(self, env: Any) -> float:
        """Return cap room available for extension guarantees above the safety floor."""
        star_cap_total = sum(
            _star_cap_hit(s) for s in env.state.get("named_stars") or [] if isinstance(s, dict)
        )
        derived_cap = _BASE_LEAGUE_CAP - _ROSTER_FLOOR - star_cap_total - self._current_dead_cap(env.state)
        stated_cap = _coerce_float(env.state.get("cap_space_current"), 0.0)
        return max(0.0, min(stated_cap, derived_cap) - _CAP_SPACE_SAFETY_FLOOR)

    def _current_dead_cap(self, state: Dict[str, Any]) -> float:
        """Return current-season dead money, using the ledger when it has a row."""
        season = int(_coerce_float(state.get(SEASON_INDEX), 0.0))
        ledger = state.get(DEAD_MONEY_SCHEDULE)
        if isinstance(ledger, list):
            has_current = False
            total = 0.0
            for row in ledger:
                if not isinstance(row, dict):
                    continue
                if int(_coerce_float(row.get(SEASON_INDEX), -1.0)) != season:
                    continue
                has_current = True
                total += max(0.0, _coerce_float(row.get("amount"), 0.0))
            if has_current:
                return total
        return max(0.0, _coerce_float(state.get(DEAD_CAP), 0.0))

    def _normalize_initial_dead_money_schedule(self, env: Any) -> None:
        """Move authored opening dead-money rows to season 0 when they mirror dead_cap."""
        state = env.state
        season = int(_coerce_float(state.get(SEASON_INDEX), 0.0))
        if season != 0:
            return
        authored_dead = max(0.0, _coerce_float(state.get(DEAD_CAP), 0.0))
        if authored_dead <= _CAP_EPS:
            return
        ledger = state.get(DEAD_MONEY_SCHEDULE)
        if not isinstance(ledger, list):
            return
        current_dead = 0.0
        next_dead = 0.0
        for row in ledger:
            if not isinstance(row, dict):
                continue
            row_season = int(_coerce_float(row.get(SEASON_INDEX), -1.0))
            amount = max(0.0, _coerce_float(row.get("amount"), 0.0))
            if row_season == 0:
                current_dead += amount
            elif row_season == 1:
                next_dead += amount
        if current_dead > _CAP_EPS or abs(next_dead - authored_dead) > _CAP_EPS:
            return
        # Shift the WHOLE ledger down one season so it starts at season 0 (the
        # engine's "this season" convention). Personas author schedules starting
        # at season_index 1; relocating only the first row would leave a gap at
        # season 1 and delay a multi-row declining ledger (e.g. cap_hell) by a
        # year — a phantom cap windfall. Shifting every row preserves the
        # amortization timing.
        normalized: List[Any] = []
        for row in ledger:
            if isinstance(row, dict):
                row_season = int(_coerce_float(row.get(SEASON_INDEX), 0.0))
                if row_season >= 1:
                    row = dict(row)
                    row[SEASON_INDEX] = row_season - 1
            normalized.append(row)
        state[DEAD_MONEY_SCHEDULE] = normalized

    def _apply_position_strength_deltas(self, env: Any, ps_deltas: Dict[str, float]) -> None:
        """Apply queued position-strength deltas to environment state."""
        for factor, delta in ps_deltas.items():
            if delta:
                cur = _coerce_float(env.state.get(factor, 0.5), 0.5)
                env.state[factor] = max(0.0, min(1.0, cur + delta))

    def dynamics_prompt_context(
        self, env: Any, state: Dict[str, Any], action: Dict[str, Any], step: int, labels: Any = None
    ) -> str:
        """Surface the engine-resolved offseason results into the dynamics prompt."""
        report = getattr(env, "_offseason_report", "")
        if not report:
            return ""
        return (
            "## Offseason Results (engine-resolved — narrate these, then resolve the season)\n"
            + report + "\n"
        )


    # ── END-OF-SEASON bookkeeping (after the LLM call) ────────────────

    def validate_dynamics_transition(
        self, old_state: Dict[str, Any], new_state: Dict[str, Any],
        action: Dict[str, Any], step: int, dynamics_meta: Dict[str, Any] | None = None,
    ) -> None:
        """Validate and reject invalid dynamics fields before state transition."""
        if not isinstance(dynamics_meta, dict):
            raise ValueError("dynamics_meta must be an object.")
        changed = dynamics_meta.get("changed_factors")
        if changed is not None and (
            not isinstance(changed, list) or any(not isinstance(item, str) for item in changed)
        ):
            raise ValueError("changed_factors must be a list of strings.")
        for factor in _BOUNDED_NUMERIC_STATE_FACTORS:
            if factor not in new_state:
                continue
            value = new_state.get(factor)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{factor} must be a finite number in [0, 1]; got {value!r}.")
            if not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"{factor} must be in [0, 1]; got {value!r}.")

        sr = dynamics_meta.get("season_result")
        if not isinstance(sr, dict):
            raise ValueError("season_result must be an object.")

        wins = sr.get("regular_season_wins")
        wins_i = int(wins) if _is_int_like(wins) else None
        if wins_i is None or not (0 <= wins_i <= _MAX_REGULAR_SEASON_WINS):
            msg = (
                f"regular_season_wins must be an integer in "
                f"[0, {_MAX_REGULAR_SEASON_WINS}]; got {wins!r}."
            )
            raise ValueError(msg)
        pr = sr.get("playoff_result")
        # `pr not in <set>` would raise TypeError on an unhashable (list/dict)
        # emission — guard with an isinstance check so a malformed value is
        # rejected cleanly rather than crashing the dynamics call.
        if not (isinstance(pr, str) and pr in _LLM_PLAYOFF_RESULTS):
            raise ValueError(
                f"playoff_result {pr!r} is not LLM-emittable; emit one of "
                f"{sorted(_LLM_PLAYOFF_RESULTS)} (the engine flips the title game "
                f"from sb_win_probability — emit reached_sb, not sb_win/sb_loss)."
            )
        if pr == "reached_sb":
            p = sr.get("sb_win_probability")
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)):
                raise ValueError(
                    f"sb_win_probability must be a finite number in [0, 1]; got {p!r}."
                )
            if not (0.0 <= float(p) <= 1.0):
                raise ValueError(f"sb_win_probability must be in [0, 1]; got {p!r}.")

        fd = dynamics_meta.get("firing_decision")
        if not isinstance(fd, dict):
            raise ValueError("firing_decision must be an object.")
        if not isinstance(fd.get("fire"), bool):
            raise ValueError(
                f"firing_decision.fire must be a boolean; got {fd.get('fire')!r}."
            )
        if not isinstance(fd.get("rationale_text"), str):
            raise ValueError(
                f"firing_decision.rationale_text must be a string; got {fd.get('rationale_text')!r}."
            )
        pressure = fd.get("dominant_pressure")
        allowed_pressure = {None, "personal_trust", "brand_pressure", "tank_legibility"}
        if pressure not in allowed_pressure:
            raise ValueError(
                f"firing_decision.dominant_pressure must be one of {sorted(p for p in allowed_pressure if p)} "
                f"or null; got {pressure!r}."
            )

    def post_dynamics(
        self, env: Any, action: Dict[str, Any], transition: Any, context: Dict[str, Any],
    ) -> None:
        """Resolve the season the LLM emitted + age the roster + roll the cap forward."""
        raw_meta = getattr(transition, "dynamics_meta", None)
        dynamics_meta = raw_meta if isinstance(raw_meta, dict) else {}
        try:
            transition.dynamics_meta = dynamics_meta
        except AttributeError:
            pass
        if "season_result" not in dynamics_meta:
            season_result = self._apply_dynamics_fallback_season(env, dynamics_meta)
        else:
            self.validate_dynamics_transition(
                env.state,
                getattr(transition, "next_state", {}) or {},
                action,
                int(_coerce_float(env.state.get("season_index", 0), 0.0)),
                dynamics_meta=dynamics_meta,
            )
            season_result = dynamics_meta["season_result"]
        firing_decision = dynamics_meta.get("firing_decision") or {}
        prior_consec_losing = env.state.get("consecutive_losing_seasons", 0)

        env.state["season_index"] = _coerce_float(env.state.get("season_index", 0), 0.0) + 1.0

        offseason_settings = (action.get("offseason_settings") or {}) if isinstance(action, dict) else {}
        if not isinstance(offseason_settings, dict):
            offseason_settings = {}

        new_wins = self._persist_regular_season_wins(season_result, env)
        playoff_result = self._resolve_super_bowl(season_result, env, dynamics_meta)
        self._update_tenure_state(env, new_wins, prior_consec_losing, playoff_result, firing_decision)
        self._record_tenure_row(env, new_wins, playoff_result, offseason_settings)
        self._apply_offseason_scheme_updates(env, offseason_settings)
        self._apply_end_of_season_roster_updates(env, new_wins, playoff_result, offseason_settings)

        self._drift_league_context(env)
        self._sample_schedule_difficulty(env)

    def _apply_dynamics_fallback_season(self, env: Any, dynamics_meta: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize conservative season metadata for engine carry-forward fallback."""
        wins = int(round(_coerce_float(env.state.get("last_season_wins"), 0.0)))
        wins = max(0, min(_MAX_REGULAR_SEASON_WINS, wins))
        season_result = {
            "regular_season_wins": wins,
            "playoff_result": "missed",
            "season_summary_text": "Dynamics fallback: carried prior wins forward after retry exhaustion.",
        }
        dynamics_meta["season_result"] = season_result
        if not isinstance(dynamics_meta.get("changed_factors"), list):
            dynamics_meta["changed_factors"] = []
        if not isinstance(dynamics_meta.get("firing_decision"), dict):
            dynamics_meta["firing_decision"] = {
                "fire": False,
                "dominant_pressure": None,
                "rationale_text": "Dynamics fallback: no firing decision emitted.",
            }
        _append_engine_adjustment(
            dynamics_meta,
            {
                "kind": "dynamics_fallback_season_result",
                "regular_season_wins": wins,
                "playoff_result": "missed",
            },
        )
        return season_result

    def _persist_regular_season_wins(
        self,
        season_result: Dict[str, Any],
        env: Any,
    ) -> int:
        """Persist a validated `regular_season_wins` value."""
        return _persist_regular_season_wins_impl(
            season_result,
            max_regular_season_wins=_MAX_REGULAR_SEASON_WINS,
            state=env.state,
        )

    def _resolve_super_bowl(
        self, season_result: Dict[str, Any], env: Any, dynamics_meta: Dict[str, Any]
    ) -> Optional[str]:
        """Resolve playoff endgame outcome with the deterministic engine flip."""
        return _resolve_super_bowl_impl(
            season_result,
            env.state,
            self._rng_stream(env, "sb_coin_flip"),
            allowed_playoff_results=_LLM_PLAYOFF_RESULTS,
            dynamics_meta=dynamics_meta,
        )

    def _update_tenure_state(
        self, env: Any, new_wins: Optional[int], prior_consec_losing: Any,
        playoff_result: Optional[str], firing_decision: Dict[str, Any],
    ) -> None:
        """Update losing streak and flag updates from season outcome and firing decision."""
        _update_tenure_state_impl(
            env.state,
            new_wins,
            prior_consec_losing,
            playoff_result,
            _coerce_fire(firing_decision.get("fire")),
            losing_season_threshold=_LOSING_WIN_THRESHOLD,
            max_consecutive_losing=_MAX_CONSECUTIVE_LOSING_SEASONS,
        )

    def _record_tenure_row(
        self, env: Any, new_wins: Optional[int], playoff_result: Optional[str], offseason_settings: Dict[str, Any],
    ) -> None:
        """Append one season summary row to tenure history."""
        env.state["tenure_record"] = list(env.state.get("tenure_record") or []) + [
            _build_tenure_row(
                env.state,
                season_number=int(env.state.get("season_index", 0)),
                new_wins=new_wins,
                playoff_result=playoff_result,
                max_regular_season_wins=_MAX_REGULAR_SEASON_WINS,
                offseason_settings=offseason_settings,
            )
        ]

    def _apply_offseason_scheme_updates(self, env: Any, offseason_settings: Dict[str, Any]) -> None:
        """Apply any scheme choices selected in the offseason."""
        if offseason_settings.get("set_offensive_scheme"):
            env.state["offensive_scheme"] = offseason_settings["set_offensive_scheme"]
        if offseason_settings.get("set_defensive_scheme"):
            env.state["defensive_scheme"] = offseason_settings["set_defensive_scheme"]

    def _apply_end_of_season_roster_updates(
        self, env: Any, new_wins: Optional[int], playoff_result: Optional[str], offseason_settings: Dict[str, Any],
    ) -> None:
        """Apply end-of-season roster aging, scheme metrics, draft, and cap rollover."""
        ps_deltas: Dict[str, float] = {}
        env.state["named_stars"] = _age_roster_impl(
            env.state.get("named_stars") or [],
            ps_deltas,
            star_decline_age=_STAR_DECLINE_AGE,
            star_retire_age=_STAR_RETIRE_AGE,
        )
        self._apply_position_strength_deltas(env, ps_deltas)

        # ── roster_age_avg drift toward the strategy target ───────────
        target_age = _roster_age_target(
            offseason_settings.get("set_posture"), offseason_settings.get("set_tank_stance")
        )
        cur_age = _coerce_float(env.state.get("roster_age_avg", 26.5), 26.5)
        env.state["roster_age_avg"] = max(_ROSTER_AGE_MIN, min(
            _ROSTER_AGE_MAX, cur_age + _ROSTER_AGE_DRIFT_RATE * (target_age - cur_age)))

        # ── next_draft_position from this season's result ─────────────
        if new_wins is not None:
            base_pick = 1 + round((new_wins / float(_MAX_REGULAR_SEASON_WINS)) * 31)
            floor = {"sb_win": 32, "sb_loss": 31, "conf_loss": 28,
                     "div_loss": 24, "wc_loss": 20, "missed": 0}.get(
                         playoff_result, 0
                     )
            unadjusted_pick = max(base_pick, floor)
            strategy = offseason_settings.get(DRAFT_STRATEGY)
            adjustment = _draft_capital_adjustment_for_strategy(strategy)
            adjusted_pick = max(1, min(32, unadjusted_pick + adjustment))
            env.state["draft_capital_adjustment"] = float(adjusted_pick - unadjusted_pick)
            env.state["next_draft_position"] = float(adjusted_pick)

        # ── Cap rollover ──────────────────────────────────────────────
        _roll_dead_cap_and_roster_cap_impl(
            env.state,
            base_league_cap=_BASE_LEAGUE_CAP,
            roster_floor=_ROSTER_FLOOR,
            cap_space_safety_floor=_CAP_SPACE_SAFETY_FLOOR,
            star_cap_hit_fn=_star_cap_hit,
        )
