"""Metadata-only by default. Acquisition requires an explicit reviewed revision and file."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import requests
from huggingface_hub import HfApi, hf_hub_download

SOURCES = {
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset":"intent examples",
    "rescommons/Full-Ecom-Chatbot-Dataset":"e-commerce dialogue evaluation",
    "MakTek/Customer_support_faqs_dataset":"FAQ retrieval research only",
    "clinc/clinc_oos":"out-of-scope intent evaluation",
    "pfb30/multi_woz_v22":"dialogue state research",
    "google-research-datasets/taskmaster2":"dialogue structure",
    "ai-training-datasets/multi-domain-support":"multi-domain candidate",
    "kapturecx/Vartalaap":"restricted-access review before use",
    "Tobi-Bueck/customer-support-tickets":"ticket routing research",
}


def inspect(repo):
    row = dict(source="https://huggingface.co/datasets/"+repo, repo=repo, intended_use=SOURCES[repo],
               licence=None, schema=None, record_count=None, modality=None, download_status="metadata only",
               files=[], revision=None)
    try:
        info = HfApi().dataset_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        row.update(licence=card.get("license"), gated=info.gated, revision=info.sha,
                   files=[s.rfilename for s in info.siblings], modality=[t.removeprefix("modality:") for t in info.tags if t.startswith("modality:")])
        url = "https://datasets-server.huggingface.co/info"
        res = requests.get(url, params={"dataset":repo}, timeout=15)
        configs = res.json().get("dataset_info", {}) if res.ok else {}
        if not configs and card.get("dataset_info"):
            items = card["dataset_info"]
            configs = {x.get("config_name","default"):x for x in (items if isinstance(items,list) else [items])}
        row["schema"] = {k:v.get("features") for k,v in configs.items()}
        counts = {}
        for k,v in configs.items():
            splits = v.get("splits",{})
            counts[k] = {s["name"]:s.get("num_examples") for s in (splits.values() if isinstance(splits,dict) else splits)}
        row["record_count"] = counts or None
        row["access"] = "gated" if info.gated else "public listing"
        candidates = [f for f in row["files"] if f.endswith((".csv",".parquet",".jsonl",".json",".zip"))]
        if candidates and not info.gated:
            from huggingface_hub import hf_hub_url, get_hf_file_metadata
            get_hf_file_metadata(hf_hub_url(repo,candidates[0],repo_type="dataset",revision=info.sha))
            row["access"] = "file metadata reachable: "+candidates[0]
    except Exception as exc:
        row["verification_note"] = type(exc).__name__
    return row


def inventory():
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(inspect,SOURCES))
    url = "https://www.consumerfinance.gov/data-research/consumer-complaints/"
    row = dict(source=url, repo="CFPB", licence="review CFPB terms and narrative/privacy restrictions",
               modality="tabular/text", intended_use="aggregate complaint research only",download_status="metadata only",
               schema=None,record_count=None)
    try:
        row["page_http"] = requests.get(url,timeout=15).status_code
        data = requests.get("https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/",
                            params={"size":1,"no_aggs":"true"},timeout=15).json()["hits"]
        row.update(record_count=data["total"], schema=list(data["hits"][0]["_source"]))
    except Exception as exc:
        row["verification_note"] = type(exc).__name__
    rows.append(row)
    return rows


def acquire(args):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    record = next(r for r in json.loads(args.registry.read_text()) if r["repo"]==args.acquire)
    if not (args.approve and record["revision"] == args.revision and args.file in record["files"] and record["schema"]):
        raise ValueError("Review licence, schema, revision and exact file first; pass --approve explicitly.")
    suffix = Path(args.file).suffix
    fmt = {".csv":"csv",".jsonl":"json",".parquet":"parquet"}.get(suffix)
    if not fmt or not args.split:
        raise ValueError("Choose one reviewed CSV/JSONL/Parquet file and its original split.")
    root = Path("data/discovered")/record["repo"]/args.revision
    source = hf_hub_download(record["repo"], args.file,repo_type="dataset",revision=args.revision,local_dir=root/"raw")
    ds = load_dataset(fmt,data_files={args.split:source},split=args.split,streaming=True)
    sample = pd.DataFrame(list(ds.take(100)))
    dest = root/args.split
    dest.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pandas(sample,preserve_index=False),dest/(Path(source).stem+".preview.parquet"))
    (root/"metadata.json").write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,default=Path("docs/dataset-registry.json"))
    p.add_argument("--acquire",choices=SOURCES)
    p.add_argument("--file")
    p.add_argument("--revision")
    p.add_argument("--split",choices=["train","validation","test"])
    p.add_argument("--approve",action="store_true")
    args=p.parse_args()
    if args.acquire:
        acquire(args)
    else:
        args.registry.write_text(json.dumps(inventory(),indent=2)+"\n")
