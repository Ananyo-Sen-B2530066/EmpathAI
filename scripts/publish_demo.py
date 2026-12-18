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
         "Judge with macro-F1, not accuracy","Our pilot: 42.6% accuracy, 0.210 macro-F1"),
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
    scores = json.loads(Path("models/research/metrics.json").read_text())["matched_subset"]
    heading("02   /   Model comparison","Which signals help us recognize emotion?")
    text(58,162,"Five approaches, tested on the same 135 lines of acted dialogue from MELD.",23)
    for x,label in [(58,"What the model uses"),(515,"Accuracy"),(838,"Macro F1")]:
        text(x,224,label,22,teal,True)
    for i,(key,label) in enumerate([("text","Words alone"),("speech","Voice alone"),("face","Face alone"),
                                     ("fusion","Words + voice + face"),("gnn","All three + conversation history")]):
        row=scores[key]
        y=270+55*i
        text(58,y,label,22,ink,key=="text")
        for x,metric,fmt in [(515,"accuracy",".1%"),(838,"macro_f1",".3f")]:
            value=row[metric]
            box(x,y,200,20,white)
            box(x,y,round(400*value),20,teal if key=="text" else "789493")
            text(x+216,y,format(value,fmt),21,ink,True)
    text(58,562,"Accuracy counts correct guesses. Macro F1 gives each of the seven emotions equal weight.",22)
    text(58,619,"Words alone scored highest when every emotion counted equally.",25,teal,True)
    finish("comparison","The combined model appears to win on accuracy. Ask the audience which model they would pick. Macro F1 averages each emotion’s balance of precision and recall. Both measures reward higher values. The text checkpoint may have seen MELD during training. Source: models/research/metrics.json, matched_subset.")
    heading("02   /   Model comparison","Why the highest accuracy can mislead")
    text(58,166,"How often did the combined model choose “neutral”?",25,teal,True)
    for i,(label,count) in enumerate([("Actual neutral examples",63),("Predicted neutral",134)]):
        y=246+i*123
        text(58,y,label,24,ink,True)
        text(608,y,f"{count} / 135",23,teal,True)
        box(58,y+45,672,27,white)
        box(58,y+45,round(672*count/135),27,teal)
    box(792,213,424,273,ink)
    text(820,245,"0 of 72",58,mint,True)
    text(820,330,"The combined model missed\nevery example with an emotion\nother than neutral.",24,white)
    text(58,534,"Adding conversation history helped identify anger, but the model still missed joy and sadness.",22)
    text(58,611,"Design choice: start with the customer’s words and use voice as supporting evidence.",23,teal,True)
    finish("insight","The fusion model got 62 neutral examples right and one neutral example wrong. Words alone got 60 answers right, 29 of them outside neutral. The model with history identified 13 of 18 anger examples but predicted only anger and neutral. These small pilot results cannot establish which model will work best on real calls.")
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
    text(76,516,"VGG16 never trained: training accuracy stayed at 21.7% and loss near 1.96.",22,white)
    text(76,556,"Both variants scored 21.98%, so the backbone made no difference. A failed run, not a fair test.",22,mint)
    text(58,628,"Face is a core modality (Lian 2023). Separate task: 9 face classes, 2,284 test images, not MELD. Single seed.",20,teal)
    finish("facemodels","This is a different dataset and label set from the MELD comparison. Do not combine the numbers. The 2023 survey by Lian et al. names face as one of three core emotion modalities; VGG16 and ResNet18 are standard convolutional backbones. ResNet18 pretrained reached 79.2% validation and 79.16% test. From scratch reached 76.4%, a modest 2.9-point edge. VGG16 stalled because training accuracy never rose above 21.7%, so the network collapsed to one prediction; early stopping fired at epoch 5. A fair VGG16 test needs a lower backbone learning rate, a head-only warm-up and longer patience. Only the best model was scored on test.")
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
    text(58,150,"Every number was measured on this machine. Small authored checks prove the pipeline runs.",22)
    for i,(value,label,body) in enumerate([
        ("0.917","Retrieval recall@3","Hybrid search on 10 authored questions; vector search alone scored 0.867."),
        ("8 / 8","Care scenarios passed","Clarify, recover, abstain, hand off and analyse uploaded media."),
        ("3 / 3","Expected escalations found","Across 16 labelled turns, with no false positives."),
        ("0.87–1.65 s","First audio after final text","Four live turns in one isolated Chrome run."),
        ("0.563 → 0.097","Speech calibration error","2,610 MELD test clips; accuracy stayed at 42.6%."),
        ("79.16%","Face study test accuracy","ResNet18 pretrained, 9 classes. A separate dataset.")]):
        x=58+(i%3)*392
        y=200+(i//3)*196
        box(x,y,370,176,white)
        box(x,y,370,6,teal)
        text(x+20,y+20,value,34,teal,True)
        text(x+20,y+74,label,19,ink,True)
        text(x+20,y+104,textwrap.fill(body,38),17)
    text(58,616,"Authored tests show the architecture works. Real customers, other machines and fresh installs are untested.",20,teal,True)
    finish("checks","Each card is a measured result from this project. Retrieval: recall@3 of 0.917 on ten authored questions, against 0.867 for vector search alone; this measures retrieval, not answer accuracy. Scenarios: eight of eight passed, covering clarification, recovery, abstention, media analysis and human takeover. Escalation: all three expected escalations found across sixteen labelled turns with no false positives; three positives is too few to estimate real reliability. Live call: first audio arrived 0.87 to 1.65 seconds after the final transcript across four turns in one isolated Chrome run; capture and end-of-speech detection are excluded, and concurrent benchmarks caused timeouts. Speech calibration: expected calibration error fell from 0.563 to 0.097 on 2,610 MELD clips, while accuracy stayed at 42.6 percent and macro-F1 at 0.210; always guessing neutral would score 48.1 percent. Face study: ResNet18 pretrained reached 79.16 percent test accuracy on 2,284 nine-class images, single seed; VGG16 collapsed at 21.98 percent. Real microphones, noisy rooms and fresh Windows or Linux installs are not yet tested.")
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
