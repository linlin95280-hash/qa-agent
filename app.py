
import os,pickle
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

EMBEDDING_MODEL="text-embedding-3-small"
CHAT_MODEL="gpt-4.1-mini"
INDEX="index.pkl"

def read_docs():
    texts=[]
    for p in Path("docs").rglob("*"):
        if p.is_file() and p.suffix.lower() in [".txt",".md"]:
            texts.append((str(p), p.read_text(encoding="utf-8",errors="ignore")))
    return texts

def chunks(text,size=800,overlap=100):
    out=[];i=0;s=0
    while s<len(text):
        e=min(len(text),s+size)
        out.append(text[s:e]); 
        if e==len(text): break
        s=e-overlap;i+=1
    return out

def build(client):
    rows=[]
    for src,txt in read_docs():
        for idx,ch in enumerate(chunks(txt)):
            emb=client.embeddings.create(model=EMBEDDING_MODEL,input=[ch]).data[0].embedding
            rows.append({"source":src,"chunk":idx,"text":ch,"embedding":emb})
    pickle.dump(rows, open(INDEX,"wb"))
    return rows

def load(): return pickle.load(open(INDEX,"rb"))

def sim(a,b):
    a=np.array(a); b=np.array(b)
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def ask(client,index,q):
    qemb=client.embeddings.create(model=EMBEDDING_MODEL,input=[q]).data[0].embedding
    ranked=sorted(index,key=lambda x:sim(qemb,x["embedding"]),reverse=True)[:4]
    ctx="\n\n".join([f"[引用{i+1}] {r['text']}" for i,r in enumerate(ranked)])
    prompt=f"仅根据资料回答，若不知道就说文档中没有足够信息。\n问题:{q}\n资料:\n{ctx}"
    ans=client.chat.completions.create(model=CHAT_MODEL,messages=[{"role":"user","content":prompt}])
    print("\n回答：\n"+ans.choices[0].message.content)
    print("\n来源：")
    for i,r in enumerate(ranked,1): print(i,r["source"])

if __name__=="__main__":
    load_dotenv()
    client=OpenAI()
    index=build(client) if (not Path(INDEX).exists() or "--rebuild" in __import__("sys").argv) else load()
    while True:
        q=input("请输入问题(exit退出): ").strip()
        if q.lower() in ["exit","quit"]: break
        if q: ask(client,index,q)
