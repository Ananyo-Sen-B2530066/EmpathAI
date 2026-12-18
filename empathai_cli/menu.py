from .asr import recognition_test
from .emotions import facial_test, speech_test
from .integration import integration
from .report import console, Report, ROOT
from .service import graph_test, text_test
from .system_status import status
from .voice import voice_test


TESTS = [
    ("Facial Emotion Recognition Test","facial_emotion",facial_test),
    ("Speech Emotion Recognition Test","speech_emotion",speech_test),
    ("Live Speech Recognition Test","speech_recognition",recognition_test),
    ("Graph-RAG Retrieval Test","graph_rag",graph_test),
    ("Complete Customer-Care Voice Test","customer_care",voice_test),
    ("Complete Customer-Care Text Test","customer_care",text_test),
    ("Full System Integration Test","integration",integration),
]


def previous():
    paths = sorted(ROOT.glob("*/*.md"),key=lambda p:p.stat().st_mtime,reverse=True)
    if not paths:
        console.print("No previous reports.")
        return
    for i,path in enumerate(paths,1):
        console.print(i,str(path))
    choice = input("Report number, or Enter to return: ").strip()
    if choice.isdigit() and 1<=int(choice)<=len(paths):
        console.print(paths[int(choice)-1].read_text())


def main():
    console.rule("EmpathAI · terminal model test bench")
    console.print(status())
    while True:
        for i,(title,_,_) in enumerate(TESTS,1):
            console.print(f"{i}. {title}")
        console.print("8. Model and Backend Status\n9. View Previous Test Reports\n0. Exit")
        try:
            choice = input("Select: ").strip()
            if choice=="0":
                break
            if choice=="8":
                console.print(status())
                try:
                    import sounddevice as sd
                    console.print(str(sd.query_devices()))
                except Exception as exc:
                    console.print("Audio backend unavailable:",str(exc))
                continue
            if choice=="9":
                previous()
                continue
        except (EOFError,KeyboardInterrupt):
            break
        if choice not in [str(i) for i in range(1,len(TESTS)+1)]:
            console.print("Choose a listed number.")
            continue
        title,category,run = TESTS[int(choice)-1]
        report = Report(category)
        report.event("TEST",title)
        try:
            outcome = run(report)
        except (EOFError,KeyboardInterrupt):
            outcome = "stopped"
        except Exception as exc:
            outcome = "unavailable" if isinstance(exc,(ImportError,OSError)) else "fail"
            report.event("ERROR",type(exc).__name__,error=str(exc),backend_error=getattr(exc,"stderr",None))
        report.save(outcome)
