"""Optional pure-function entry point for replay conversation handling."""

from typing import Any

from bot import respond_to_message


def respond(state: dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """Return the next conversation action for a merchant reply.

    ``state`` may include ``merchant_id``, ``customer_id``, ``trigger_id``,
    ``messages``, ``sent_bodies``, and the auto-reply counters used by bot.py.
    """
    return respond_to_message(state, merchant_message, "merchant")
