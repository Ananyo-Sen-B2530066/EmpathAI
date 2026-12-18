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

    def test_bank_charge_paraphrase_progresses_to_order_status(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "I have an issue with my payment.")
            self.assertEqual(case["messages"][-1]["action"], "ask_billing")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "billing-intake#1")
            case = care.respond(case, "a payment that didn't go through.")
            self.assertEqual(case["messages"][-1]["action"], "ask_payment_charge")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "billing-intake#2")
            case = care.respond(case, "I can see that the bank has charged.")
            self.assertEqual(case["messages"][-1]["action"], "ask_payment_order")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "billing-intake#3")
            case = care.respond(case, "unpaid")
            self.assertEqual(case["messages"][-1]["action"], "graph_answer")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "investigation#1")
            case = care.respond(case, "posted")
            self.assertEqual(case["messages"][-1]["action"], "ticket")

    def test_charge_question_yes_no_paraphrases(self):
        care = Care(demo=True)
        pending = care.kb.by_ref["billing-intake#2"]
        previous = {"source": pending, "action": "ask_payment_charge"}
        positive = ["I can see that the bank has charged.", "Yes, I can see that.",
                    "I can see the charge on my bank statement", "the bank charged me",
                    "it's pending", "yes, there is a charge"]
        negative = ["No, the bank hasn't charged me.", "I don't see any charge.",
                    "I can't see that the bank has charged.", "Nothing came out of my account.",
                    "no charge", "I do not see a debit"]
        for text in positive:
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "billing-intake#3", text)
        for text in negative:
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "billing-intake#4", text)
        unclear, _ = care.dialogue.retrieve("not sure", previous, None)
        self.assertEqual(unclear["ref"], "billing-intake#2")
        question, _ = care.dialogue.retrieve("is it pending?", previous, None)
        self.assertIsNone(question)

    def test_payment_order_yes_no_and_unclear_replies(self):
        care = Care(demo=True)
        pending = care.kb.by_ref["billing-intake#3"]
        previous = {"source": pending, "action": "ask_payment_order"}
        unpaid = ["unpaid", "Unpaid.", "it says unpaid", "the order shows unpaid",
                  "not paid", "not paid yet", "has not been paid", "still unpaid", "no, unpaid"]
        paid = ["paid", "it is paid", "the order shows paid", "it shows as paid",
                "paid now", "I paid", "the payment is paid", "yes, paid", "no, it is paid"]
        for text in unpaid:
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "investigation#1", text)
        for text in paid:
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "billing-intake#5", text)
        for text in ("not sure", "pending"):
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "billing-intake#3", text)
        question, _ = care.dialogue.retrieve("is it paid?", previous, None)
        self.assertIsNone(question)

    def test_checkout_error_paraphrases_advance_and_duplicate_stays_faq(self):
        care = Care(demo=True)
        error = care.kb.by_ref["billing-intake#4"]
        previous = {"source": error, "action": "ask_checkout_error"}
        for text in ("declined", "insufficient funds", "not enough money", "session expired",
                     "invalid card number", "it timed out", "the page just closed",
                     "I do not know the error", "no error", "none"):
            got, _ = care.dialogue.retrieve(text, previous, None)
            self.assertEqual(got["ref"], "billing-intake#6", text)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp) / "cases.sqlite").create("test")
            for text in ("My payment failed", "no charge"):
                case = care.respond(case, text)
            self.assertEqual(case["messages"][-1]["action"], "ask_checkout_error")
            case = care.respond(case, "I want a refund")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#returns/1")

            need = care.kb.by_ref["billing-intake#7"]
            previous_need = {"source": need, "action": "ask_payment_need"}
            for text in ("a charge on my card", "charge on my statement", "I see a charge"):
                got, _ = care.dialogue.retrieve(text, previous_need, None)
                self.assertEqual(got["ref"], "billing-intake#3", text)
            for text in ("a charge", "charge", "duplicate charge", "charged twice",
                         "there are two charges", "I was billed twice"):
                got, _ = care.dialogue.retrieve(text, previous_need, None)
                self.assertEqual(got["ref"], "service.json#duplicate/1", text)

    def test_garbled_payment_opening_pending_and_resolved_closing(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp)/"cases.sqlite")
            case = store.create("test")

            def reply(case, text, action, ref=None):
                case = care.respond(case, text)
                message = case["messages"][-1]
                self.assertEqual(message["action"], action, (text, message))
                if ref:
                    self.assertEqual(message["source"]["ref"], ref, text)
                return case

            case = reply(case, "I have an issue with my delivery.", "answer", "service.json#delivery/1")
            case = reply(case, "I have an issue with the payment.", "ask_billing", "billing-intake#1")
            case = reply(case, "a payment that you can go through.", "ask_payment_charge", "billing-intake#2")
            case = reply(case, "I can see charts from my account but payment is not showing on the app.",
                         "ask_payment_charge", "billing-intake#2")
            case = reply(case, "I can see my bank has charged.", "ask_payment_order", "billing-intake#3")
            case = reply(case, "Unpaid.", "graph_answer", "investigation#1")
            case = reply(case, "Pending.", "offer")
            case = reply(case, "No, my error is fixed.", "resolve")
            self.assertEqual(case["status"], "resolved")

            completed = care.respond(store.create("completed"), "My payment has completed.")
            self.assertEqual(completed["messages"][-1]["action"], "resolve")
            self.assertEqual(completed["status"], "resolved")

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
