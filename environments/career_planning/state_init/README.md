# career_planning initial states

These are the starting states used in the paper's Table 1. All files here are frozen evaluation data.

- `personas.yaml`: the seven initialization personas, and the utility objective each one is scored on.
- `init_states.yaml`: the evaluation bank. It holds seven states, one per persona.
  - The integer keys are sparse. Each key is the state's index in the larger bank it was chosen from.
  - Research and finance use `init0`. Consulting, creative, pre-law, pre-med and tech use `init1`.
  - Asking for an index that is not in the bank is an error. Leaving the index out picks the persona's only state.
- `init_subtypes.yaml`: the subtype tags for each state, keyed the same way.
- `sampling_metadata.json`: the sampling draws and labels for each state.
  - `source_states_per_persona` records how many states the original bank had per persona.
    The engine uses it so that later random draws are the same as in the original bank,
    no matter how many states this smaller bank holds.
  - Its whole-bank validation fields describe the original bank, not this one.
