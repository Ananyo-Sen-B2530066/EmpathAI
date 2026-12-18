"""Render the architecture figure, slides, report and narrated walkthrough on macOS."""
from pathlib import Path
import os
import json
import re
import subprocess as sp
import textwrap

from markdown_it import MarkdownIt
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from reportlab.pdfgen.canvas import Canvas

work = Path(os.environ["EMPATH_BUILD"]).resolve()
dest = Path("demo")
ink, teal, mint, paper, white, gold = "103039", "076C65", "A8F4D5", "F5F6EE", "FFFFFF", "F4BE65"
fonts = Path("/System/Library/Fonts/Supplemental")
deck = Presentation()
deck.slide_width, deck.slide_height = Pt(960), Pt(540)
pdf = Canvas(str(dest/"EmpathAI-slides.pdf"), pagesize=(960, 540))
pdf.setTitle("EmpathAI | Architecture and evidence")


def font(size, bold=False):
    return ImageFont.truetype(str(fonts/("Arial Bold.ttf" if bold else "Arial.ttf")), size*2)


def start(bg=paper, slide=True):
    global im, d, s
    im = Image.new("RGB", (2560, 1440), "#"+bg)
    d = ImageDraw.Draw(im)
    s = deck.slides.add_slide(deck.slide_layouts[6]) if slide else None
    if s:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = RGBColor.from_string(bg)


def box(x, y, w, h, c):
    d.rectangle((x*2, y*2, (x+w)*2-1, (y+h)*2-1), fill="#"+c)
    if s:
        shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, *[Pt(i*.75) for i in (x,y,w,h)])
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(c)
        shape.line.fill.background()
        shape.shadow.inherit = False


def text(x,y,value,size=24,c=ink,bold=False):
    f = font(size,bold)
    for line in value.split("\n"):
        width = f.getlength(line)/2
        assert x+width <= 1279, (line,width)
        d.text((2*x,2*y),line,font=f,fill="#"+c,anchor="lt")
        if s:
            frame = s.shapes.add_textbox(Pt(x*.75),Pt((y-size*.13)*.75),
                                         Pt(min(1280-x,width*1.08+12)*.75),Pt(size)).text_frame
            frame.margin_top = frame.margin_left = frame.margin_bottom = frame.margin_right = 0
            frame.word_wrap = False
            run = frame.paragraphs[0].add_run()
            run.text = line
            run.font.name, run.font.size, run.font.bold = "Arial", Pt(size*.75), bold
            run.font.color.rgb = RGBColor.from_string(c)
        y += round(size*1.32)


def picture(path,x,y,w):
    img = Image.open(path)
    im.paste(img.resize((w*2,round(w*2*img.height/img.width)),Image.Resampling.LANCZOS),(x*2,y*2))
    s.shapes.add_picture(str(path),Pt(.75*x),Pt(.75*y),width=Pt(.75*w))


def heading(section,title):
    start()
    text(58,42,"EMPATHAI     /     "+section.upper(),17,teal,True)
    text(58,91,title,43,ink,True)


def finish(name,notes):
    number = len(deck.slides)
    s.notes_slide.notes_text_frame.text = notes
    path = work/(name+".png")
    im.save(path)
    pdf.drawImage(str(path),0,0,width=960,height=540)
    pdf.showPage()
    print(number,name,flush=True)


def columns(section,title,items,footer,name,notes):
    heading(section,title)
    for j,(h,body) in enumerate(items):
        x = 58+j*392
        box(x,202,370,335,white)
        box(x,202,370,6,teal)
        text(x+22,238,f"0{j+1}",20,teal,True)
        text(x+22,290,h,28,ink,True)
        text(x+22,359,textwrap.fill(body,27),22)
    text(58,606,footer,23,teal,True)
    finish(name,notes)


def architecture():
    start(slide=False)
    for i,(title,body) in enumerate([
        ("1. Ask","Type a message\nor speak."),("2. Read","Turn speech into\nwritten words."),
        ("3. Decide","Find the next\nhelpful step."),("4. Reply","Check the facts\nand cite the source.")]):
        x=20+317*i
        box(x,24,273,142,ink)
        text(x+20,45,title,27,mint,True)
        text(x+20,91,body,22,white)
        if i<3:
            text(x+280,80,"→",29,teal,True)
    for i,(title,body) in enumerate([
        ("What can we say?","Approved help articles supply\nthe instructions and policies."),
        ("How should we say it?","The customer’s words come first.\nVoice can support that reading."),
        ("What happened already?","Saved messages show which steps\nthe customer has already received.")]):
        x=20+415*i
        box(x,270,394,148,white)
        box(x,270,394,6,teal)
        text(x+16,295,title,25,teal,True)
        text(x+16,343,body,21)
        d.line([(2*(x+197),540),(2*(x+197),438),(1580,438),(1580,332)],fill="#"+teal,width=5)
    im.crop((0,0,2560,878)).save("docs/architecture.png")


def slides():
    start(ink)
    text(68,62,"LOCAL RESEARCH PROTOTYPE     /     DECEMBER 2026",19,mint,True)
    text(64,176,"EmpathAI",101,white,True)
    text(68,326,"How should support respond\nwhen a customer is frustrated?",46,mint,True)
    text(68,603,"Motivation   ·   01 How it works   ·   02 Model comparison   ·   03 Demo   ·   04 Results",22,white)
    for i,h in enumerate([52,111,72,186,282,124,222,140,70,104,38]):
        box(896+i*28,343-h//2,13,h,mint if i!=4 else gold)
    finish("cover","Open with the password example. The prototype uses a fictional service and local model inference.")
    heading("MOTIVATION   /   PAST WORK","What past work told us, and what we changed")
    text(58,150,"Nine papers on emotion in conversation set the design rules we tested in this project.",22)
    for i,(ltitle,lcite,rtitle,rsub) in enumerate([
        ("Emotion depends on context","DialogueGCN 2019  ·  MELD 2019  ·  M3ED 2022",
         "Model the whole conversation","Turn graph for review; case memory for replies"),
        ("Fusion helps, but stays fragile","CMU-MOSEI 2018  ·  Lian survey 2023",
         "Treat voice as a weak cue","Calibrated, time-bounded, never the sole trigger"),
        ("Small, acted data limits accuracy","Wang & Yang 2025  ·  IEMOCAP",
         "Check accuracy and macro-F1","MELD speech: 42.6% accuracy, 0.210 macro-F1"),
        ("Emotion causes stay hard to prove","SemEval-2024 Task 3  ·  MIPS 2024",
         "Never claim a cause or change policy","The human reviewer decides what it means")]):
        y=196+i*88
        box(58,y,560,76,white)
        text(74,y+12,ltitle,20,ink,True)
        text(74,y+43,lcite,17,teal)
        text(626,y+20,"→",24,teal,True)
        box(664,y,558,76,ink)
        text(680,y+12,rtitle,20,mint,True)
        text(680,y+43,rsub,17,white)
    text(58,580,"The rule we chose: the customer’s words lead; evidence stays cited and the human decides.",22,teal,True)
    text(58,636,"Chen 2018 · Zadeh 2018 · Poria 2019 · Ghosal 2019 · Zhao 2022 · Lian 2023 · Wang 2024 · Cheng 2024 · Wang & Yang 2025",17,ink)
    finish("motivation","The nine papers are in docs/literature. EmotionLines (Chen et al., 2018) labelled every utterance in multi-party dialogue; MELD (Poria et al., 2019) added audio and video for about 13,000 utterances and showed context and multimodality matter; DialogueGCN (Ghosal et al., 2019) built a graph over speakers; M3ED (Zhao et al., 2022) covered 56 TV series; CMU-MOSEI (Zadeh et al., 2018) showed the modalities interact; the 2023 Entropy survey (Lian et al.) reviews fusion methods and dataset limits. SemEval-2024 Task 3 (Wang et al., 2024) and the MIPS system (Cheng et al., 2024) tackle emotion-cause extraction, where the third-placed system reached only 0.3435 weighted F1. Wang and Yang (2025) report 73 to 74 percent on IEMOCAP with a fine-tuned Wav2vec2.0 and stress that speech-emotion datasets are small and complex. Each arrow maps one finding to a design choice: context goes into the conversation graph and case memory; voice is bounded and calibrated; we report macro-F1 and calibration; and the system never asserts a cause or changes policy.")
    heading("01   /   How it works","How does a question become an answer?")
    picture("docs/architecture.png",34,169,1212)
    text(58,630,"A human can take over the saved case. The assistant then stops replying.",24,teal,True)
    finish("architecture","Read across the top. Speech becomes text; typed messages skip transcription. The system checks three things below: approved advice, tone and history. For technical questions: Vosk and Whisper handle speech, LangGraph routes the turn, FAISS and Kùzu find support material, and SQLite saves the case.")
    columns("01   /   How it works","“I’m frustrated. I still can’t sign in.”",[
        ("Remember","The customer already received the password reset instructions. Repeating them is unlikely to help."),
        ("Find the next step","The sign-in article says to check the spam folder and confirm the account email address."),
        ("Choose the tone","The customer said they were frustrated. The reply can begin with a brief apology before giving the next step.")],
        "The help article determines the advice. The customer’s wording guides the opening.",
        "evidence","Ask what would change if the customer simply said the reset failed. The same article still supplies the next step. If the service cannot find reliable guidance, it can ask a question or offer review.")
    first, second = [json.loads(Path(f"docs/meld-{name}.json").read_text())
                     for name in ("refresh", "balanced")]
    runs = [first["baseline"], first["tuned"], second["tuned"]]
    winner = max(range(3), key=lambda i: runs[i]["dev"]["macro_f1"])
    names = ["Original", "Round 1", "Round 2"]
    heading("02   /   Model comparison","Did fine-tuning help the text model?")
    text(58,155,"DistilRoBERTa on MELD   /   9,989 training turns   ·   1,109 validation turns   ·   2,610 test turns",22)
    for x,label in [(58,"Training"),(511,"Validation F1"),(765,"Test accuracy"),(1020,"Test F1")]:
        text(x,227,label,22,teal,True)
    for i,(run,desc) in enumerate(zip(runs,["Original pretrained model","Round 1: tune the last layer","Round 2: weight rare emotions"])):
        y=282+69*i
        if i==winner:
            box(42,y-14,1174,54,ink)
        for x,value in [(58,desc),(511,f'{run["dev"]["macro_f1"]:.3f}'),
                        (765,f'{run["test"]["accuracy"]:.2%}'),(1020,f'{run["test"]["macro_f1"]:.3f}')]:
            text(x,y,value,24,white if i==winner else ink,i==winner)
    text(58,505,"Round 2 caught more fear cases (5 → 14 of 50) but fewer neutral cases (1,004 → 873 of 1,256).",22)
    text(58,558,"Macro-F1 gives each emotion equal weight. Accuracy counts every correct prediction.",22)
    text(58,615,f"{names[winner]} led on validation macro-F1. Round 2 led on test macro-F1.",25,teal,True)
    finish("comparison","Round 1 updated the classifier and final transformer block. Round 2 continued from its best checkpoint, updated two blocks and weighted classes by inverse square root of training frequency. We chose by validation macro-F1. The test split was inspected after round 1 and the upstream model used MELD, so these results are exploratory. The live demo uses round 1.")
    heading("02   /   Model comparison","What changed when we retrained the models?")
    text(58,157,"Test macro-F1 on the same 135 MELD turns with words, voice and face available.",23)
    original = first["original_matched"]
    pilots = [original, first["pilot"]["matched_subset"], second["pilot"]["matched_subset"]]
    for x,label in [(58,"Model"),(539,"Original"),(773,"Round 1"),(1008,"Round 2")]:
        text(x,227,label,22,teal,True)
    for i,(key,label) in enumerate([("text","Words alone"),("fusion","Words + voice + face"),
                                    ("gnn","All three + conversation history")]):
        y=282+62*i
        text(58,y,label,23,ink,i==0)
        for x,results in zip((539,773,1008),pilots):
            text(x,y,f'{results[key]["macro_f1"]:.3f}',24,ink,i==0)
    counts = [sum(row[4] for row in p["fusion"]["confusion"]) for p in pilots]
    box(58,481,1160,106,ink)
    text(80,499,"How often did the combined model predict neutral?   (63 actual neutral turns)",22,white)
    text(80,544,"     ·     ".join(f"{n}: {c} of 135" for n,c in zip(names,counts)),24,mint,True)
    text(58,626,"The live demo uses round 1 for text, fusion and graph analysis. Voice and face models stayed fixed.",22,teal,True)
    finish("insight","The original fusion model missed all 72 non-neutral turns. Both retraining runs weighted rare classes more heavily. With the original text features, the revised training settings alone reached 0.272 for fusion and 0.247 for the graph. The small pilot cannot establish performance on customer calls. See docs/meld-refresh.md.")
    heading("02   /   Model comparison","Does the backbone matter? A separate face study")
    text(58,150,"Same recipe, two backbones: VGG16 and ResNet18, each pretrained and trained from scratch.",22)
    text(58,190,"Model",20,teal,True)
    text(340,190,"Best validation accuracy",20,teal,True)
    for i,(label,value,ok) in enumerate([
        ("ResNet18, pretrained",79.23,True),("ResNet18, from scratch",76.36,True),
        ("Simple CNN",68.32,True),("VGG16, pretrained",21.98,False),("VGG16, from scratch",21.98,False)]):
        y=222+i*52
        text(58,y,label,21,ink,ok)
        box(340,y,500,22,"E6E9DF")
        box(340,y,round(value*6.2),22,teal if ok else "C7D2CF")
        text(340+round(value*6.2)+14,y,f"{value:.2f}%",21,ink,True)
    box(58,500,1160,104,ink)
    text(76,516,"Pretrained ResNet18 led the custom version by 2.87 percentage points on validation.",22,white)
    text(76,556,"Both VGG16 runs peaked at epoch 1. The training logs alone cannot explain the plateau.",22,mint)
    text(58,628,"Face is a core modality (Lian 2023). Separate task: 9 face classes, 2,284 test images, not MELD. Single seed.",20,teal)
    finish("facemodels","The nine-class notebook is separate from MELD. Only pretrained ResNet18 has a reported test result. Both VGG16 variants ran six epochs. Inspect predicted class counts before attributing the plateau to a single-class collapse.")
    heading("02   /   Model comparison","Can we trust a confident voice prediction?")
    text(58,174,"Gap between confidence and correctness   /   Smaller is better",22,teal,True)
    for i,(name,v) in enumerate([("Raw",.563),("Scaled",.097)]):
        y=260+105*i
        text(58,y+6,name,23,ink,True)
        box(172,y,545,38,white)
        box(172,y,round(v*545/.6),38,teal)
        text(741,y+5,f"{v:.3f}",24,ink,True)
    box(874,194,340,284,ink)
    text(902,232,"42.6%",67,mint,True)
    text(902,329,"Accuracy stayed flat.\nAlways predicting neutral\nwould reach 48.1%.",22,white)
    text(58,529,"Separate test: 2,610 MELD recordings. The voice model can predict only four of seven emotions.",22)
    text(58,607,"Adjusting confidence made scores more realistic. It did not correct any wrong labels.",23,teal,True)
    finish("metrics","Explain that calibration adjusts how strongly the model expresses a guess. The chart shows expected calibration error across ten confidence groups. Scores of 0.563 and 0.097 come from the full test set, unlike the 135 examples on the last slides. The voice model supports anger, joy, neutral and sadness.")
    for j,(key,title,labels,notes) in enumerate([
        ("follow","Does the assistant remember what failed?",["Ask: “I forgot my password.”\nOpen the cited source.","Say: “I am frustrated and it\nstill does not work.”","Look for an apology and a\nnew step: check spam."],"Show service.json#signin/1, then service.json#signin/2. The new step comes from the article. The acknowledgment comes from the explicit wording."),
        ("scored","What if the voice sounds angry?",["Play the duplicate-charge\nsample in the speech lab.","Compare the anger scores:\n100% rounded, then 52.4%.","The text is neutral. Voice\nalone adds no apology."],"Select Sample, Demo Duplicate Charge, then Analyze recording. The voice is synthetic, so we cannot judge the speaker’s actual feelings. Try the password sample next: explicit frustration takes priority even when the voice model predicts neutral."),
        ("desk","What does the human agent receive?",["Choose Request a human\nin the customer chat.","Open Conversation inbox.\nFind the previous advice\nand ticket reference.","Choose Take over. The\nagent can now reply."],"The customer requested a person. Emotion alone cannot create a ticket. The queue is simulated. Explain that the customer can continue the same conversation without repeating the issue.")]):
        heading("03   /   What the demo shows",title)
        picture(work/(key+".png"),52,180,800)
        for i,line in enumerate(labels):
            text(890,210+143*i,f"0{i+1}",18,teal,True)
            text(890,247+143*i,line,23)
        finish("show"+key,notes)
    heading("04   /   Does it work?","What the checks establish")
    text(58,150,"The first four checks exercise the service desk. The last two measure individual models.",22)
    for i,(value,label,body) in enumerate([
        ("0.917","Retrieval recall@3","Hybrid search on 10 authored questions; vector search alone scored 0.867."),
        ("8 / 8","Care scenarios passed","Clarify, recover, abstain, hand off and analyse uploaded media."),
        ("3 / 3","Expected escalations found","Across 16 labelled turns, with no false positives."),
        ("0.84–1.70 s","First audio after final text","Four synthetic turns in Chrome with round 1."),
        (f'{runs[winner]["test"]["accuracy"]:.2%}',"Text test accuracy",f"{names[winner]} on 2,610 MELD turns. Original accuracy: 47.89%."),
        ("79.16%","Face study test accuracy","ResNet18 pretrained, 9 classes. A separate dataset.")]):
        x=58+(i%3)*392
        y=200+(i//3)*196
        box(x,y,370,176,white)
        box(x,y,370,6,teal)
        text(x+20,y+20,value,34,teal,True)
        text(x+20,y+74,label,19,ink,True)
        text(x+20,y+104,textwrap.fill(body,38),17)
    text(58,616,"Authored tests show the architecture works. Real customers, other machines and fresh installs are untested.",20,teal,True)
    finish("checks","Retrieval recall measures passage coverage. Both original and updated models passed the eight scenarios; three expected escalations are too few to estimate reliability. First audio timing excludes speech capture and endpoint detection. The text card reports the checkpoint selected by validation macro-F1. The face result comes from a separate nine-class notebook. Neither experiment measures customer resolution. Real customer calls remain untested.")
    start(ink)
    text(60,58,"EMPATHAI     /     RUN THE DEMO",19,mint,True)
    text(60,145,"Try the same sentence in two tones",48,white,True)
    for i,(a,b) in enumerate([("Open offline","demo/EmpathAI.html   •   Saved scores and policy examples"),
                               ("Test a recording","Speech lab   •   localhost:8502   •   Microphone or upload"),
                               ("Follow a case","Customer care   •   localhost:8501   •   Chat and agent inbox")]):
        text(60,265+i*93,a,25,mint,True)
        text(350,265+i*93,b,24,white)
    text(60,590,"Say “I can’t sign in” twice. Check the transcript first, then compare the voice scores.",23,gold)
    text(60,643,"The demo shows how the system responds. Only the speaker can confirm how they feel.",21,white)
    finish("end","Use README.md for startup commands. The HTML works without Python. Select Microphone in the lab to test two deliveries of the same sentence. If the transcript changes, explain that the words are also changing the input. Real customer accuracy remains unmeasured.")
    pdf.save()
    deck.save(dest/"EmpathAI.pptx")


def report():
    source = re.sub(r"```mermaid.*?```", "", Path("REPORT.md").read_text(), flags=re.S)
    html = MarkdownIt().enable("table").render(source)
    html = html.replace('docs/architecture.png',Path("docs/architecture.png").resolve().as_uri())
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome",args=["--allow-file-access-from-files"])
        page = b.new_page()
        page_path = work/"report.html"
        page_path.write_text("""<!doctype html><meta charset="utf-8"><style>
        @page{size:A4;margin:19mm 18mm 20mm}body{font:11pt/1.43 Arial;color:#103039;margin:0}
        h1{font-size:25pt;line-height:1.1}h2,h3{color:#076c65;break-after:avoid}
        h2{font-size:19pt;border-top:3px solid;padding-top:10px;break-before:page}
        h1+h2,h1+p+h2{break-before:auto}p,li{orphans:3;widows:3}
        table{font-size:10pt;width:100%;border-collapse:collapse}td,th{padding:6px;text-align:left}
        tr{break-inside:avoid}tr:nth-child(even){background:#eef6f2}th{background:#103039;color:white}
        code{font-size:9pt;overflow-wrap:anywhere}img{width:100%}h3{font-size:13pt}
        </style>"""+html)
        page.goto(page_path.as_uri())
        assert page.locator("img").evaluate("e=>e.naturalWidth>0")
        page.pdf(path="demo/EmpathAI-report.pdf",prefer_css_page_size=True,print_background=True,
                 display_header_footer=True,header_template="<span></span>",
                 footer_template='<div style="width:100%;font:10px Arial;color:#076c65;margin:0 18mm">EMPATHAI &nbsp; / &nbsp; TECHNICAL REPORT <span style="float:right" class="pageNumber"></span></div>')
        b.close()


if __name__ == "__main__":
    architecture()
    slides()
    report()
