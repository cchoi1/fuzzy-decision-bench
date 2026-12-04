# NFL Head Coach: design proposal

The policy is an NFL head coach over a ten-season tenure. Each season it sets the offseason plan:
cap levers (free-agent and trade push, extension budget), star moves (extend, trade, cut, hold),
coordinator moves, trade targets, schemes, tank stance, public posture and draft strategy. The
engine resolves the offseason (contracts, dead money, draft, free-agent and trade rolls from seeded
RNG streams); one LLM dynamics call then resolves the season (wins, playoff depth, Super Bowl win
probability, firing). The engine flips the Super Bowl coin, ages the roster and rolls the cap
forward. A firing ends the tenure. The objective is expected rings: the sum of the judged Super Bowl
win probability over seasons that reach the Super Bowl.
