"""Resumable range download of the pinned official weights when full-file downloads stall."""
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path

import requests
from huggingface_hub import model_info,hf_hub_download

ROOT=Path(__file__).resolve().parents[1]


def main():
    import huggingface_hub.file_download as hub
    hub.are_symlinks_supported=lambda cache_dir=None:False
    manifest_path=ROOT/"data/claims/extraction_manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'model':'Qwen/Qwen3-4B-Instruct-2507','revision':'cdbee75f17c01a7cc42f958dc650907174af0554'}
    info=model_info(manifest["model"],revision=manifest["revision"],files_metadata=True)
    out=ROOT/"runs/model_assets/qwen3-4b-instruct-2507";out.mkdir(parents=True,exist_ok=True)
    verified={}
    def digest_file(path):
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        return digest.hexdigest()
    for file in info.siblings:
        name=file.rfilename
        if "/" in name or name.endswith(".md") or name.startswith("."):
            continue
        if not name.endswith(".safetensors"):
            if name.endswith((".json",".model",".txt")):
                source=hf_hub_download(manifest["model"],name,revision=manifest["revision"])
                shutil.copyfile(source,out/name)
            continue
        expected=file.lfs.sha256; size=file.size; target=out/name
        if target.exists() and target.stat().st_size==size:
            actual=digest_file(target)
            if actual!=expected:raise ValueError('Existing weight file does not match official SHA256: '+name)
            verified[name]={'size':size,'sha256':actual}
            print("Verified existing",name,flush=True);continue
        chunk=32*1024*1024;parts=out/(name+".parts");parts.mkdir(exist_ok=True)
        url=f"https://huggingface.co/{manifest['model']}/resolve/{manifest['revision']}/{name}"
        def fetch(start):
            stop=min(size,start+chunk)-1;part=parts/str(start)
            if part.exists() and part.stat().st_size==stop-start+1:return
            for attempt in range(8):
                try:
                    resumed=part.stat().st_size if part.exists() else 0
                    first=start+resumed
                    began=time.monotonic()
                    with requests.get(url+f"?download=true&part={first}&nonce={time.time_ns()}",headers={"Range":f"bytes={first}-{stop}"},stream=True,timeout=(20,25)) as r:
                        r.raise_for_status()
                        if r.status_code!=206 or not r.headers.get("content-range","").startswith(f"bytes {first}-{stop}/"):
                            raise ValueError("Server did not honor exact range")
                        with part.open("ab" if resumed else "wb") as stream:
                            for block in r.iter_content(1024*1024):
                                stream.write(block)
                                if time.monotonic()-began>60:raise TimeoutError("Resume slow range on a fresh connection")
                    if part.stat().st_size!=stop-start+1:raise ValueError("Incomplete range")
                    return
                except Exception:
                    if attempt==7:raise
                    time.sleep(2)
        offsets=list(range(0,size,chunk))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for i,_ in enumerate(pool.map(fetch,offsets)):
                if (i+1)%10==0:print(name,i+1,"/",len(offsets),"ranges",flush=True)
        digest=hashlib.sha256()
        with target.with_suffix(".assembling").open("wb") as stream:
            for start in offsets:
                with (parts/str(start)).open("rb") as part:
                    for block in iter(lambda:part.read(1024*1024),b""):digest.update(block);stream.write(block)
        if digest.hexdigest()!=expected:raise ValueError("Official SHA256 mismatch")
        target.with_suffix(".assembling").replace(target)
        verified[name]={'size':size,'sha256':expected}
        print("Verified",name,expected,flush=True)
    (out/'download_manifest.json').write_text(json.dumps({'model':manifest['model'],'revision':manifest['revision'],'official_sha256_verified':verified},indent=2)+'\n',encoding='utf-8')
    print(out,flush=True)


if __name__=="__main__":main()
