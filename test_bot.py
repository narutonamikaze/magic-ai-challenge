import unittest
import asyncio

import bot


class BotImprovementTests(unittest.TestCase):
    def setUp(self):
        bot.contexts.clear()
        bot.conversations.clear()
        bot.sent_bodies.clear()
        bot.sent_suppression_keys.clear()
        bot.opted_out_merchants.clear()
        bot.opted_out_customers.clear()
        bot.auto_reply_counts.clear()

    def test_auto_reply_is_counted_across_conversation_ids(self):
        message = "Thank you for contacting us! Our team will respond shortly."
        states = []
        for i in range(1, 4):
            state = {
                "merchant_id": "m_test",
                "customer_id": None,
                "conversation_id": f"conv_auto_{i}",
                "turn": i + 1,
                "auto_reply_count": 0,
                "last_auto_reply": None,
                "messages": [],
                "sent_bodies": [],
                "ended": False,
            }
            states.append(state)
            result = bot.respond_to_message(state, message)
        self.assertEqual(states[0]["auto_reply_count"], 1)
        self.assertEqual(states[1]["auto_reply_count"], 2)
        self.assertEqual(states[2]["auto_reply_count"], 3)
        self.assertEqual(states[2]["ended"], True)
        self.assertEqual(result["action"], "end")

    def test_hostile_reply_ends_and_suppresses_merchant(self):
        state = {
            "merchant_id": "m_hostile",
            "customer_id": None,
            "turn": 2,
            "auto_reply_count": 0,
            "last_auto_reply": None,
            "messages": [],
            "sent_bodies": [],
            "ended": False,
        }
        result = bot.respond_to_message(state, "Why are you bothering me. Stop messaging me.")
        self.assertEqual(result["action"], "end")
        self.assertIn("m_hostile", bot.opted_out_merchants)

    def test_intent_transition_does_not_ask_a_qualifier(self):
        state = {
            "merchant_id": "m_test",
            "customer_id": None,
            "turn": 3,
            "auto_reply_count": 0,
            "last_auto_reply": None,
            "messages": [],
            "sent_bodies": [],
            "ended": False,
        }
        result = bot.respond_to_message(state, "Ok, let's do it. What's next?")
        self.assertEqual(result["action"], "send")
        body = result["body"].lower()
        self.assertNotIn("would you", body)
        self.assertNotIn("can you tell", body)

    def test_context_same_version_is_idempotent(self):
        body = bot.ContextBody(
            scope="category",
            context_id="dentists",
            version=1,
            payload={"slug": "dentists"},
        )
        first = asyncio.run(bot.push_context(body))
        second = asyncio.run(bot.push_context(body))
        self.assertTrue(first["accepted"])
        self.assertTrue(second["accepted"])
        self.assertEqual(first["ack_id"], second["ack_id"])
        self.assertEqual(first["stored_at"], second["stored_at"])

    def test_context_lower_version_is_stale(self):
        first = bot.ContextBody(
            scope="merchant",
            context_id="m_test",
            version=3,
            payload={"merchant_id": "m_test"},
        )
        stale = bot.ContextBody(
            scope="merchant",
            context_id="m_test",
            version=2,
            payload={"merchant_id": "m_test"},
        )
        asyncio.run(bot.push_context(first))
        response = asyncio.run(bot.push_context(stale))
        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
