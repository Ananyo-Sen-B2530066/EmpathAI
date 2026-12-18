"""A customer confirming a fix must close the case, not trigger the fallback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from empath.care import Care, recognize_intent
from empath.cases import CaseStore


class ResolutionWordingTest(unittest.TestCase):
    def test_confirmation_phrases(self):
        for text in ("Yes, that did help.", "yes, it did", "that helped", "yes it helped",
                     "that worked", "that fixed it", "it's working now", "yes, that's it",
                     "all good now", "ok that worked, thanks", "great, thanks", "sorted",
                     "that solved it", "that did the trick", "No, the problem is resolved.",
                     "No, it's fixed now.", "The problem is resolved.", "No, the issue is solved.",
                     "It's resolved.", "No, my error is fixed.", "My payment has completed.",
                     "my payment went through", "the payment is complete",
                     "No, my payment has completed."):
            self.assertEqual(recognize_intent(text), "resolved", text)

    def test_negated_phrases_stay_unresolved(self):
        for text in ("No, that didn't help.", "that didn't answer my question",
                     "that did not solve it", "didn't fix it", "not helpful",
                     "it helped a little but still broken", "No, the problem is not resolved.",
                     "No, the problem isn't resolved.", "No, it's not fixed yet.",
                     "No, that didn't resolve it.", "my payment hasn't completed",
                     "my payment has not gone through", "my error isn't fixed",
                     "my payment didn't go through"):
            self.assertEqual(recognize_intent(text), "unresolved", text)

    def test_questions_are_not_confirmations(self):
        for text in ("I need help with delivery", "can you check my order?",
                     "that worked?", "is my refund approved?"):
            self.assertEqual(recognize_intent(text), "question", text)

    def test_delivery_case_closes_after_confirmation(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

            def reply(case, text, action, source=None):
                case = care.respond(case, text)
                message = case["messages"][-1]
                self.assertEqual(message["action"], action, (text, message))
                if source:
                    self.assertEqual(message["source"]["ref"], source)
                return case

            case = reply(case, "I have a delivery problem.", "answer", "service.json#delivery/1")
            case = reply(case, "No, that didn't help.", "answer", "service.json#delivery/2")
            case = reply(case, "Yes, that did help.", "resolve")
            self.assertEqual(case["status"], "resolved")
            self.assertIn("mark this conversation resolved", case["messages"][-1]["text"])

    def test_confirmation_without_a_step_still_closes(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "Thanks, it works now.")
            self.assertEqual(case["messages"][-1]["action"], "resolve")
            self.assertEqual(case["status"], "resolved")

    def test_affirmative_offer_acceptance(self):
        for text in ("yes", "sure, please do", "yes, please", "go ahead", "ok do it"):
            self.assertEqual(recognize_intent(text), "affirm", text)

    def test_delivery_opening_phrasings_reach_the_article(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp)/"cases.sqlite")
            for text in ("having a delivery problem.", "Having a delivery problem.",
                         "having trouble with delivery", "having a problem with my delivery",
                         "having delivery issues", "I'm having a delivery problem",
                         "where is my order", "my delivery has not arrived"):
                case = care.respond(store.create("test"), text, defer_insights=True)
                message = case["messages"][-1]
                self.assertEqual(message["action"], "answer", text)
                self.assertEqual(message["source"]["ref"], "service.json#delivery/1", text)

    def test_unrelated_questions_still_abstain(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp)/"cases.sqlite")
            for text in ("what is the weather", "Does the shop repair telescopes?",
                         "Which cryptocurrency will rise tomorrow?", "having a nice day", "tell me a joke"):
                case = care.respond(store.create("test"), text, defer_insights=True)
                self.assertEqual(case["messages"][-1]["action"], "unknown", text)

    def test_reference_then_negative_confirmation_resolves(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "I have an issue with my delivery.")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#delivery/1")
            case = care.respond(case, "No, I can't see the track shipment.")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#delivery/2")
            case = care.respond(case, "My tracking reference is B285B49024A12.")
            self.assertEqual(case["messages"][-1]["action"], "reference")
            self.assertEqual(case["reference"], "B285B49024A12")
            case = care.respond(case, "No, the problem is resolved.")
            self.assertEqual(case["messages"][-1]["action"], "resolve")
            self.assertEqual(case["status"], "resolved")
            self.assertEqual(case["reference"], "B285B49024A12")

    def test_lowercase_delivery_case_runs_to_resolution(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "having a delivery problem.")
            self.assertEqual(case["messages"][-1]["action"], "answer")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#delivery/1")
            case = care.respond(case, "No, that didn't help.")
            self.assertEqual(case["messages"][-1]["action"], "answer")
            self.assertEqual(case["messages"][-1]["source"]["ref"], "service.json#delivery/2")
            case = care.respond(case, "Yes, that did help.")
            self.assertEqual(case["messages"][-1]["action"], "resolve")
            self.assertEqual(case["status"], "resolved")


if __name__ == "__main__":
    unittest.main()
