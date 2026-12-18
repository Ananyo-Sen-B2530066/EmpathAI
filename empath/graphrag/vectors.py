from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import numpy as np
from huggingface_hub import snapshot_download

DEFAULT_MODEL="sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=3)
def encoder(name):
    from sentence_transformers import SentenceTransformer
    patterns=["*.json","model.safetensors","vocab.txt","tokenizer.model","*.model","1_Pooling/*"]
    try:
        path=snapshot_download(name,allow_patterns=patterns,ignore_patterns=["onnx/*","openvino/*"],local_files_only=True)
    except FileNotFoundError:
        path=snapshot_download(name,allow_patterns=patterns,ignore_patterns=["onnx/*","openvino/*"])
    return SentenceTransformer(path,device="cpu"), Path(path).name


def generate_embeddings(texts, model, cache):
    network,revision=encoder(model)
    keys=[hashlib.sha256(f"{model}:{revision}:{t}".encode()).hexdigest() for t in texts]
    with sqlite3.connect(cache,timeout=30) as con:
        con.execute("CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, data BLOB NOT NULL)")
        values={}
        missing={}
        for key,text in zip(keys,texts):
            row=con.execute("SELECT data FROM vectors WHERE id=?",(key,)).fetchone()
            if row:
                values[key]=np.frombuffer(row[0],dtype="<f4")
            else:
                missing[key]=text
        if missing:
            encoded=network.encode(list(missing.values()),normalize_embeddings=True,show_progress_bar=False)
            for key,vec in zip(missing,encoded):
                values[key]=np.asarray(vec,dtype="<f4")
                con.execute("INSERT OR IGNORE INTO vectors VALUES(?,?)",(key,values[key].tobytes()))
    return np.stack([values[k] for k in keys])


def worker(*args,query=None):
    result=subprocess.run([sys.executable,str(Path(__file__).with_name("faiss_worker.py")),*map(str,args)],
                          input=json.dumps(query) if query is not None else None,text=True,capture_output=True,check=True)
    return json.loads(result.stdout) if result.stdout else None
