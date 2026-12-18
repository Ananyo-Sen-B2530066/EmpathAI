"""Isolate FAISS's bundled OpenMP runtime from macOS PyTorch's runtime."""
import json
import sys
import faiss
import numpy as np

if __name__=="__main__":
    op, path = sys.argv[1:3]
    if op=="build":
        vectors=np.load(sys.argv[3],allow_pickle=False)
        index=faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index,path)
    elif op=="search":
        query=np.asarray(json.load(sys.stdin),dtype="float32").reshape(1,-1)
        index=faiss.read_index(path)
        scores,ids=index.search(query,min(int(sys.argv[3]),index.ntotal))
        print(json.dumps(list(zip(ids[0].tolist(),scores[0].tolist()))))
