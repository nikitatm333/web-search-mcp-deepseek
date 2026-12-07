import json, os, pathlib, sys, requests

q = " ".join(sys.argv[1:]) or "DeepSeek V4 release"

r = requests.post(
    "https://api.deepseek.com/v1/tools/search",
    headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
    json={"query": q, "count": 10, "need_content": True, "ori_question": q},
    timeout=20,
)
r.raise_for_status()
data = r.json()

fix = pathlib.Path("/app/fixtures")
fix.mkdir(exist_ok=True)
(fix / ("_".join(q.split())[:40] + ".json")).write_text(
    json.dumps(data, ensure_ascii=False, indent=2))

for x in data["results"]:
    print(f'{x["rerank_score"]:.2f} a{x.get("authority")} '
          f'{(x.get("date") or "")[:10]} {len(x.get("content") or "")}b '
          f'{x["url"][:72]}')
    print("   ", (x.get("summary") or "")[:110].replace("\n", " "))