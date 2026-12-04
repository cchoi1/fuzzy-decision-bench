"""Tools that build the prompt for the LLM agent.

- `action_catalog_prompt.py`: turns the environment's `action.yaml` into a list of actions the model can read.
- `action_menu.py`: shows action details only when the model asks for them.
- `prompt_extras.py`: loads optional, environment-specific prompt hooks.

The system prompt template is `llm_policy_system.md` in this package.
"""
