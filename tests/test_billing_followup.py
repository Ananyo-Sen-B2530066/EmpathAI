from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from empath.care import Care
from empath.cases import CaseStore


class BillingFollowupTest(unittest.TestCase):
    def test_short_payment_answers(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

        def reply(case, text, action):
            case = care.respond(case, text)
            self.assertEqual(case["messages"][-1]["action"], action)
            return case

        billing = reply(case, "I have a billing issue.", "ask_billing")
        payment = reply(billing, "payment that didn't go to", "ask_payment_charge")
        self.assertEqual(payment["messages"][-1]["source"]["ref"], "billing-intake#2")
        self.assertTrue(any(e["rel"]=="ANSWER_LEADS_TO" for e in payment["messages"][-1]["paths"]))
        paraphrase = reply(billing, "My card payment keeps failing", "ask_payment_charge")
        negative = reply(paraphrase, "Nothing came out of my account", "ask_checkout_error")
        review = reply(negative, "The terminal said transaction declined", "checkout_review")
        reply(review, "yes", "ticket")
        reply(payment, "no", "ask_checkout_error")
        reply(payment, "I want a human agent", "ticket")
        order = reply(payment, "yes", "ask_payment_order")
        mismatch = reply(order, "unpaid", "graph_answer")
        self.assertEqual(mismatch["issue"], "payment-discrepancy")
        paid = reply(order, "paid", "ask_payment_resolved")
        reply(paid, "yes", "resolve")

    def test_repeated_payment_phrase_clarifies_before_progressing(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp)/"cases.sqlite")
            case = store.create("repeat")

            case = care.respond(case, "I have a payment issue.")
            self.assertEqual(case["messages"][-1]["action"], "ask_billing")

            case = care.respond(case, "payment issue payment issue")
            message = case["messages"][-1]
            self.assertEqual(message["action"], "ask_payment_need")
            self.assertEqual(message["source"]["ref"], "billing-intake#7")
            self.assertTrue(case["repeat"])
            self.assertEqual(case["failures"], 1)

            case = care.respond(case, "payment issue payment issue")
            self.assertEqual(case["messages"][-1]["action"], "offer")
            self.assertTrue(case["offered"])
            case = care.respond(case, "yes")
            self.assertEqual(case["messages"][-1]["action"], "ticket")

            branch = store.create("branch")
            for text in ("I have a payment issue.", "payment issue payment issue"):
                branch = care.respond(branch, text)
            failed = care.respond(branch, "payment didn't go through")
            self.assertEqual(failed["messages"][-1]["action"], "ask_payment_charge")
            self.assertEqual(failed["messages"][-1]["source"]["ref"], "billing-intake#2")
            duplicate = care.respond(branch, "a charge")
            self.assertEqual(duplicate["messages"][-1]["source"]["ref"], "service.json#duplicate/1")

    def test_invoice_mismatch_sequence(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

        def reply(case, text, action, ref=None):
            case = care.respond(case, text)
            message = case["messages"][-1]
            self.assertEqual(message["action"], action, (text, message))
            if ref:
                self.assertEqual(message["source"]["ref"], ref)
            return case

        billing = reply(case, "I have a billing issue.", "ask_billing", "billing-intake#1")
        need = reply(billing, "This is about a invoice.", "ask_invoice_need", "invoice-help#1")
        mismatch = reply(need, "I have got the wrong invoice.", "ask_invoice_mismatch", "invoice-help#2")
        general = reply(mismatch, "I have got a wrong invoice.", "invoice_general_review", "invoice-help#5")
        self.assertTrue(general["offered"])
        amount = reply(general, "The amount is wrong.", "invoice_amount_review", "invoice-help#4")
        ticket = reply(amount, "yes", "ticket")
        self.assertIn("DEMO-", ticket["messages"][-1]["text"])

    def test_invoice_download_and_paraphrases(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

        def reply(case, text, action, ref=None):
            case = care.respond(case, text)
            message = case["messages"][-1]
            self.assertEqual(message["action"], action, (text, message))
            if ref:
                self.assertEqual(message["source"]["ref"], ref)
            return case

        download = reply(case, "I need an invoice PDF", "answer", "service.json#invoice/1")
        mismatch = reply(download, "I have got the wrong invoice.", "ask_invoice_mismatch", "invoice-help#2")
        other = reply(mismatch, "different order", "invoice_other_order", "invoice-help#3")
        self.assertTrue(other["offered"])

        fresh = CaseStore(Path(tmp)/"cases.sqlite").create("test2")
        reply(fresh, "I got the wrong bill", "ask_invoice_mismatch", "invoice-help#2")

    def test_invoice_issue_is_in_the_graph(self):
        care = Care(demo=True)
        edges = care.kb.retrieve_graph_context(["CustomerIssue:incorrect invoice"], 1)
        self.assertTrue(any(e["rel"] == "ISSUE_RELATES_TO_POLICY" and
                            e["b"] == "Policy:invoice review policy" for e in edges))
        self.assertTrue(any(e["rel"] == "ISSUE_REQUIRES_ESCALATION" and
                            e["b"] == "EscalationCondition:billing review" for e in edges))
