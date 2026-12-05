import urllib.request, urllib.error, io, zipfile
B="https://esm-db.eu/esmws/eventdata/1/query?eventid=INT-20230206_0000008"
V={
 "min":         "&station=2708&format=ascii",
 "net":         "&network=TK&station=2708&format=ascii",
 "proc":        "&network=TK&station=2708&format=ascii&processing-type=MP",
 "dtype":       "&network=TK&station=2708&format=ascii&processing-type=MP&data-type=ACC",
 "loc--":       "&network=TK&station=2708&location=--&format=ascii",
 "chanHN?":     "&network=TK&station=2708&channel=HN%3F&format=ascii",
 "chanHN*":     "&network=TK&station=2708&channel=HN*&format=ascii",
 "chanHNE":     "&network=TK&station=2708&channel=HNE&format=ascii",
 "mine":        "&network=TK&station=2708&location=--&channel=HN%3F&format=ascii&processing-type=MP&data-type=ACC",
}
for k,q in V.items():
    try:
        r=urllib.request.urlopen(urllib.request.Request(B+q,headers={"User-Agent":"seismic-tmd"}),timeout=180); b=r.read()
        info=f"{r.status} {len(b)}B"
        if b[:2]==b"PK":
            z=zipfile.ZipFile(io.BytesIO(b)); info+=" ZIP "+str(z.namelist()[:6])
            n=[x for x in z.namelist() if not x.endswith('/')][0]; info+="\n   HEAD: "+repr(z.read(n)[:900])
        else: info+=" "+repr(b[:300])
    except urllib.error.HTTPError as e: info=f"HTTP {e.code}: {e.read()[:400]!r}"
    except Exception as e: info=f"ERR {e}"
    print(f"## {k}: {info}", flush=True)
