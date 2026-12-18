"""Conversation topic tracking, reference capture and expanded resolution graph."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from empath.care import Care
from empath.cases import CaseStore


class ConversationContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.care = Care(demo=True)

    def test_delivery_reference_decline_and_billing_context(self):
        care = self.care
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp) / "cases.sqlite").create("test")

            def reply(case, text, action, ref=None):
                case = care.respond(case, text, defer_insights=True)
                message = case["messages"][-1]
                self.assertEqual(message["action"], action, (text, message))
                if ref:
                    self.assertEqual(message["source"]["ref"], ref, text)
                return case

            case = reply(case, "I am at delivery problem.", "answer", "service.json#delivery/1")
            case = reply(case, "No, that didn't help.", "answer", "service.json#delivery/2")
            case = reply(case, "My order reference is BR2051409B8.", "reference", "service.json#delivery/2")
            self.assertEqual(case["reference"], "BR2051409B8")
            self.assertTrue(case["offered"])
            self.assertIn("BR2051409B8", case["messages"][-1]["text"])
            self.assertIn("provide the order reference", case["messages"][-1]["text"])
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#delivery/2")

            case = reply(case, "No, I don't need it.", "decline")
            self.assertFalse(case["offered"])
            self.assertNotIn("I don’t have a reliable answer", case["messages"][-1]["text"])
            case = reply(case, "No.", "clarify")
            self.assertNotEqual(case["messages"][-1]["action"], "offer")

            case = reply(case, "Billing.", "ask_billing", "billing-intake#1")
            case = reply(case, "Be a mint.", "ask_billing", "billing-intake#1")
            self.assertFalse(case["offered"])
            case = reply(case, "I said payment.", "ask_payment_need", "billing-intake#7")
            case = reply(case, "posted", "ask_payment_order", "billing-intake#3")
            case = reply(case, "unpaid", "graph_answer", "investigation#1")
            self.assertEqual(case["issue"], "payment-discrepancy")
            case = reply(case, "posted", "ticket")
            self.assertEqual(case["status"], "waiting")
            self.assertEqual(case["ticket"]["reference"], "BR2051409B8")

    def test_reference_acceptance_creates_single_ticket(self):
        care = self.care
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp) / "cases.sqlite").create("test")
            case = care.respond(case, "having a delivery problem.", defer_insights=True)
            case = care.respond(case, "No, that didn't help.", defer_insights=True)
            case = care.respond(case, "My order reference is BR2051409B8.", defer_insights=True)
            self.assertEqual(case["messages"][-1]["action"], "reference")
            case = care.respond(case, "Yes, please.", defer_insights=True)
            self.assertEqual(case["messages"][-1]["action"], "ticket")
            self.assertEqual(case["status"], "waiting")
            self.assertEqual(case["ticket"]["reference"], "BR2051409B8")

    def test_reference_without_issue_does_not_offer_handoff(self):
        care = self.care
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp) / "cases.sqlite").create("test")
            case = care.respond(case, "My order number is BR2051409B8.", defer_insights=True)
            self.assertEqual(case["messages"][-1]["action"], "reference")
            self.assertEqual(case["reference"], "BR2051409B8")
            self.assertFalse(case["offered"])
            self.assertNotIn("human representative", case["messages"][-1]["text"])
            case = care.respond(case, "No.", defer_insights=True)
            self.assertNotEqual(case["messages"][-1]["action"], "decline")
            self.assertNotIn("pass this to a representative", case["messages"][-1]["text"])

    def test_faq_opening_phrasings_and_abstentions(self):
        care = self.care
        cases = {
            "having a delivery problem.": "service.json#delivery/1",
            "having trouble signing in": "service.json#signin/1",
            "having a returns problem": "service.json#returns/1",
            "I want to send it back": "service.json#returns/1",
            "I was billed twice": "service.json#duplicate/1",
            "I ordered the wrong item": "service.json#wrong-order/1",
            "when do you close": "service.json#hours/1",
        }
        with TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp) / "cases.sqlite")
            for text, expected in cases.items():
                case = care.respond(store.create("test"), text, defer_insights=True)
                message = case["messages"][-1]
                self.assertEqual(message["action"], "answer", (text, message))
                self.assertEqual(message["source"]["ref"], expected, text)
            for text in ("what is the weather", "Can I change my billing address?", "having a product problem"):
                case = care.respond(store.create("test"), text, defer_insights=True)
                self.assertEqual(case["messages"][-1]["action"], "unknown", text)

    def test_expanded_issues_are_in_the_graph(self):
        kb = self.care.kb
        checked = {
            "CustomerIssue:delivery tracking issue": {
                ("ISSUE_REQUIRES_ESCALATION", "EscalationCondition:support review"),
                ("ISSUE_REQUIRES_TROUBLESHOOTING", "TroubleshootingStep:delivery tracking procedure"),
            },
            "CustomerIssue:sign-in recovery issue": {
                ("ISSUE_REQUIRES_ESCALATION", "EscalationCondition:support review"),
                ("ISSUE_REQUIRES_TROUBLESHOOTING", "TroubleshootingStep:account recovery procedure"),
            },
            "CustomerIssue:duplicate charge issue": {
                ("ISSUE_REQUIRES_ESCALATION", "EscalationCondition:billing review"),
                ("ISSUE_RELATES_TO_POLICY", "Policy:payment review policy"),
            },
            "CustomerIssue:return or refund request": {
                ("ISSUE_REQUIRES_ESCALATION", "EscalationCondition:support review"),
                ("ISSUE_RELATES_TO_POLICY", "Policy:return review policy"),
            },
            "CustomerIssue:wrong order issue": {
                ("ISSUE_REQUIRES_ESCALATION", "EscalationCondition:support review"),
            },
        }
        for seed, expected in checked.items():
            edges = kb.retrieve_graph_context([seed], 1)
            found = {(e["rel"], e["b"]) for e in edges if e["a"] == seed}
            self.assertTrue(expected <= found, (seed, expected - found))


if __name__ == "__main__":
    unittest.main()
