"""Render the captured app screens with local narration and open captions."""
from pathlib import Path
import os
import subprocess as sp
import textwrap
from PIL import Image, ImageDraw, ImageFont

work = Path(os.environ["EMPATH_BUILD"]).resolve()
chapters = [
    ("cover","Customer care","Empath A I helps customers work through a problem and reach a person when they need one."),
    ("intro","01   /   Start a case","Here’s a customer who forgot their password. They can type, upload a recording, or start a live call."),
    ("source","02   /   Check the source","The first reply explains how to request a reset email. Open Source to compare the answer with the approved article."),
    ("follow","03   /   Continue the conversation","The customer says they’re frustrated. The assistant acknowledges that and suggests checking the spam folder."),
    ("handoff","04   /   Request a person","The customer chooses Request a human. That puts the case in a simulated queue and pauses the assistant."),
    ("desk","05   /   Review the case","The representative sees the previous steps and can take over. The customer does not have to start again."),
    ("architecture","06   /   Architecture","Chat and voice share one workflow. The knowledge graph supplies evidence. A separate policy chooses the opening."),
    ("lab","07   /   Speech lab","Now open the speech lab. Select the duplicate charge sample, and listen to this synthetic caller."),
    ("lab","Sample audio   /   Duplicate charge","I was charged twice for the same purchase. Can you help me?", "data/audio/demo_duplicate_charge.wav"),
    ("scored","08   /   Compare scores","The raw anger score rounds to a hundred percent. Calibration brings it down to fifty two point four percent."),
    ("scored","08   /   Compare scores","The transcript scores as neutral. The voice prediction alone cannot add an apology."),
    ("wording","Sample audio   /   Account access","I am frustrated. I still cannot sign in to my account.", "scripts/demo_password.wav"),
    ("wording","09   /   Verify the transcript","Whisper misheard part of “sign in”, but captured “I am frustrated”. Those words take priority over the neutral voice score."),
    ("metrics","10   /   Read the benchmark","On twenty six hundred and ten acted test clips, calibration reduced overconfidence. Accuracy stayed at forty two point six percent."),
    ("comparison","11   /   The live text model","The app uses round one. It scored highest on validation macro F one and classified about sixty one percent of test transcripts correctly."),
    ("end","12   /   Try it yourself","Open the offline walkthrough in a browser. To test your own recording, follow the speech lab instructions in the read me.")
]


def run(*args):
    sp.run(["ffmpeg","-loglevel","error","-y",*map(str,args)],check=True)


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf", size)


def stamp(t):
    seconds, ms = divmod(round(1000*t),1000)
    return f"00:{seconds//60:02}:{seconds%60:02},{ms:03}"


def render():
    captions, parts, clock = [], [], 0
    for i,(key,chapter,words,*sample) in enumerate(chapters):
        track = work/f"audio{i}.aiff"
        if sample:
            track = Path(sample[0])
        else:
            sp.run(["say","-v","Samantha","-r","160","-o",track,words],check=True)
        duration = float(sp.check_output(["ffprobe","-v","error","-show_entries","format=duration",
                                         "-of","csv=p=0",track]))
        frames = round((duration+1.05)*24)
        source = Image.open(work/(key+".png")).convert("RGB")
        frame = Image.new("RGB",(1920,1080),"#103039")
        draw = ImageDraw.Draw(frame)
        draw.text((68,20),chapter.upper(),font=font(28,True),fill="#A8F4D5")
        draw.text((1852,20),"EMPATHAI    /    PRODUCT DEMO",anchor="ra",font=font(26,True),fill="white")
        if key in ("intro","source","follow","handoff","desk"):
            source=source.crop((480,85,1700,1080))
        elif key in ("lab","scored","wording"):
            source=source.crop((50,95,1690,945))
        source.thumbnail((1784,840),Image.Resampling.LANCZOS)
        frame.paste(source,((1920-source.width)//2,64+(840-source.height)//2))
        caption = words.replace("Empath A I","EmpathAI").replace("fifty two point four","52.4").replace(
            "twenty six hundred and ten","2,610").replace("forty two point six","42.6").replace("read me","README")
        caption = caption.replace("macro F one", "macro-F1").replace("sixty one percent", "61%")
        lines = textwrap.wrap(caption,78)
        for j,line in enumerate(lines):
            assert draw.textlength(line,font=font(39)) < 1840
            draw.text((960,988+(j-(len(lines)-1)/2)*49),line,anchor="mm",font=font(39),fill="white")
        draw.rectangle((0,1072,1919,1079),fill="#28505a")
        frame.save(work/"frame.png")
        # Animate the progress bar and draw attention to the current control.
        filters = (f"[0:v]fps=24[base];color=c=0xA8F4D5:s=1920x8:r=24[bar];"
                   f"[base][bar]overlay=x='1920*({i}+t/{frames/24})/{len(chapters)}-1920':y=1072")
        focus = {1:(504,743,912,104),2:(571,451,845,181),3:(517,255,897,108),
                 4:(493,327,934,101),5:(499,638,243,86),7:(198,733,239,99),
                 9:(197,305,983,135),10:(197,503,1524,108),12:(196,234,1507,76)}
        if i in focus:
            x,y,w,h = focus[i]
            filters += f",drawbox=x={x}:y={y}:w={w}:h={h}:color=0x07897c:t=4:enable='between(t,1.5,{frames/24-.6})'"
        filters += f",fade=in:d=0.18,fade=out:st={frames/24-.18}:d=0.18"
        part = work/f"scene{i}.mp4"
        run("-loop",1,"-framerate",24,"-i",work/"frame.png","-i",track,
            "-filter_complex",filters,"-af","adelay=300:all=1,apad","-t",frames/24,
            "-c:v","libx264","-threads",4,"-preset","veryfast","-crf",17,"-pix_fmt","yuv420p",
            "-c:a","aac","-ar",48000,"-ac",2,"-b:a","160k",part)
        parts.append(f"file '{part.name}'")
        captions.append(f"{i+1}\n{stamp(clock)} --> {stamp(clock+frames/24-.1)}\n"+'\n'.join(lines))
        clock += frames/24
        print(i+1,chapter,round(clock,2),flush=True)
    (work/"parts.txt").write_text("\n".join(parts))
    Path("demo/EmpathAI.srt").write_text("\n\n".join(captions)+"\n")
    run("-f","concat","-safe",0,"-i",work/"parts.txt","-c","copy","-movflags","+faststart",
        "demo/EmpathAI.mp4")


if __name__ == "__main__":
    render()
