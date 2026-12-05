"""Supported model selections. Unknown selections never fall back."""
import re


CODEX_MODELS = ("gpt-5.6-terra", "gpt-5.6-sol", "gpt-6-astra", "gpt-5.6-luna", "gpt-5.5")
# Claude Code subscription models. Fable is excluded because some plans bill it from paid usage credits.
CLAUDE_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")
PROVIDER_MODELS = {"codex": CODEX_MODELS, "claude-code": CLAUDE_MODELS}
SUBSCRIPTION_MODELS = CODEX_MODELS + CLAUDE_MODELS
OPENROUTER = "openrouter"
PROVIDERS = (*PROVIDER_MODELS, OPENROUTER)
_OPENROUTER_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*(?::[a-z0-9][a-z0-9._-]*)?")
# Selecting a provider without a model uses its default. Claude defaults to the latest Sonnet
# because Opus safeguards can refuse biology manuscripts at the first request.
DEFAULT_MODELS = {"codex": "gpt-5.6-terra", "claude-code": "claude-sonnet-5-5"}


def provider_for(model):
    """Return the transport for a pinned subscription model or an OpenRouter slug."""
    for provider, models in PROVIDER_MODELS.items():
        if model in models:
            return provider
    if (isinstance(model, str) and model not in ('openrouter/auto', 'openrouter/free')
            and _OPENROUTER_MODEL.fullmatch(model)):
        return OPENROUTER
    raise ValueError('Select a supported subscription model or explicitly provide an exact OpenRouter model ID (publisher/model).')


def evidence_policy(source_packet, *, live_retrieval=True):
    if source_packet is not None:
        return 'frozen'
    return 'live' if live_retrieval else 'none'


def reasoning_effort(provider):
    return 'provider-default' if provider == OPENROUTER else 'medium'
