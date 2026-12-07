# web-search-mcp на основе DeepSeek Search API в локальном ai inference

## База: librechat + VLLM
### DeepSeek Search API: 
| API | Цена за 1000 запросов |
|---|---|
| Search API | **$0.75** |
| Fetch API (чтение страницы) | **$0.75** | выход | $1.32 / $3.96 за 1M (пик), $0.66 / $1.98 (ночь) |

Нужно подчеркнуть что тарификация идет за число **успешных** (200, с непустым результатом)

### Yandex Search API: 
| Тип запроса | ₽ за 1000 запросов |
|---|---|
| Синхронный, дневной | **488** |
| Синхронный, ночной (00:00–07:59 МСК) | **366** |
| Отложенный / async (в ~16 раз дешевле) | **30,5** |

Но есть нюансы связанные с ограничением по числу запросов в час и часто видел в логах 403 по непонятным причинам со стороны провайдера.

### Качество:
DeepSeek Search API покрывает ширкий пул запросов и показывает действительно хорошие результаты на вопросы из широкого круга, в то время как яндекс показывает хорошие результаты на рунете, но с честной оговоркой про ограничения которые сохраняются на текущий момент. 

## Реализация web-search-mcp
Я нашел для себя отпимальный вариант: 2 провайдера (допустим, Яндекс и DeepSeek), дедпулим по URL и сливаем через RRF. Если есть совпадения у обеих провайдеров - поднимаем ее выше. Прогон через reranker, но финальный порядок - смесь его и RRF: иначе провайдер с длинными описаниями задавливает остальных. Главное — резервация: каждому провайдеру гарантировано место в выдаче. Плюс кеш.

## Реализация провайдера DeepSeek Search API
В качестве базы будет выступать:
- MAIN_MODEL=huihui-ai/Huihui-granite-4.1-3b-abliterated
- GPU_ID_GF_RTX_3050=NVIDIA GeForce RTX 3050
- WEB_APP=LIBRECHAT(обычно я работаю с open-webui, но в качестве экспаеримента пробую librechat)
- VLLM=vllm/vllm-openai:v0.22.1-cu129

```
tnv@debian:~/ai_inference$ ls
doc  docker-compose.yml  dozzle  vllm-main  web-search-mcp  web-ui
```
Вся наша микросервисная ai инфраструктура поднимается с помощью docker-compose.yml:

```
include:
  - ./web-ui/web-ui.yml
  - ./vllm-main/vllm-main.yml
  - ./dozzle/dozzle.yml
  - ./web-search-mcp/web-search-mcp.yml
networks:
  default:
    name: service
    external: true

```
Для начала обратимся к официальной документации https://api-docs.deepseek.com/guides/search/#request-1, получим api ключ DeepSeek и протестируем работоспособность. Для теста:
```
tnv@debian:~/ai_inference$ ls web-search-mcp/
app  Dockerfile
tnv@debian:~/ai_infratest/ai_inference$ ls web-search-mcp/app/
fixtures  providers  requirements.txt
tnv@debian:~/ai_infratest/ai_inference$ ls web-search-mcp/app/providers/
deepseek.py
tnv@debian:~/ai_infratest/ai_inference$ cat web-search-mcp/app/providers/deepseek.py 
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
```
> need_content=True — главный источник «раздувания» ответа, если нужно только описание ставим False
> Цена: $0.75 за 1000 успешных запросов (≈ 5 ¥ / 1000). Списывается только при HTTP 200 и непустом results; count на цену не влияет.

Запускаем из контейнера:
root@788efd102b85:/app# python providers/deepseek.py "Как работать с DeepSeek Search API"

Получаем 10 результатов

> Получив .json перепишем deepseek.py:
def parse(data: dict) -> list[dict]:
    return data.get("results") or []

Так выглядит results:
{ "results": [ { … }, { … } ] }
Его поля:
```
tnv@debian:~/ai_inference/web-search-mcp/app$ python3 -c "
import json
from deepseek import parse
docs = parse(json.load(open('fixtures/Как_работать_с_DeepSeek_Search_API.json')))
print(len(docs))
print(list(docs[0]))
"
10
['title', 'site_name', 'site_icon', 'authority', 'rerank_score', 'date', 'url', 'summary', 'snippet', 'content']
```
Также можно посмотреть на источники более подробно:
```
tnv@debian:~/ai_inference/web-search-mcp/app$ python3 -c "
import json
from deepseek import parse
for i in parse(json.load(open('fixtures/Как_работать_с_DeepSeek_Search_API.json'))):
    print(i['url'])"
https://pypi.org/project/deepseek-search-everywhere-mcp/2.0.2/#security#1
https://pypi.org/project/deepseek-search-everywhere-mcp/1.1.0/#1
https://pypi.org/project/deepseek-search-fetch-mcp/#1
https://news.qiniu.com/archives/1792373734665#1
https://api-docs.deepseek.com/zh-cn/guides/search/
https://www.qiniu.com/ai/model/deepseek/deepseek-search
https://api-docs.deepseek.com/guides/search/
https://api-docs.deepseek.com/api/search/
https://blog.csdn.net/qq_39914918/article/details/170814444#1
https://www.npmjs.com/package/deepseek-websearch-mcp#1
```
Как минимум нам понадобится norm_url, чтобы избавится от артефактов:
### deepseek.py:
```
from urllib.parse import parse_qsl, urlencode, urlparse


CONTENT_MAX_CHARS = 6000
SUMMARY_MAX_CHARS = 1200

_TRACKING = {"yclid", "gclid", "fbclid", "msclkid"}


def _s(value) -> str:
    return (value or "").strip()


def domain(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def norm_url(url: str) -> str:
    p = urlparse(url)
    kept = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING]
    base = p.netloc.removeprefix("www.") + p.path.rstrip("/")
    return (base + "?" + urlencode(kept) if kept else base).lower()


def parse(data: dict) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for rank, item in enumerate(data.get("results") or []):
        url = _s(item.get("url"))
        key = norm_url(url)
        if not url or key in seen:
            continue
        seen.add(key)
        out.append({
            "rank": rank,
            "title": _s(item.get("title")) or _s(item.get("site_name")) or domain(url),
            "site": _s(item.get("site_name")) or domain(url),
            "url": url,                                  
            "snippet": _s(item.get("snippet")),
            "summary": _s(item.get("summary"))[:SUMMARY_MAX_CHARS],
            "content": _s(item.get("content"))[:CONTENT_MAX_CHARS],
            "date": (item.get("date") or "")[:10],       
            "score": item.get("rerank_score"),           
            "authority": item.get("authority"),          
        })
    return out
```

Теперь можно добавить search():
```
async def search(query: str) -> list[dict]:
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(
            "https://api.deepseek.com/v1/tools/search",
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
            json={"query": query, "count": 10, "need_content": True},
        )
    return parse(r.json())

# Сразу протестирую в контейнере   
root@16736bf7d58d:/app# python3 -c "
import asyncio
from deepseek import search
d = asyncio.run(search('как работать с deepseek search api'))
print(len(d), d[0]['url'] if d else 'пусто')"
10 https://api-docs.deepseek.com/zh-cn/news/news261113/
root@16736bf7d58d:/app# 
```

## Каркас сервиса
Наша задача построить конвеер. На выходе мы должны получить продукт, который модель получает на выходе.
```
app/
├── config.py     
├── deepseek.py   клиент API: parse() и search()
├── budget.py     отбор и бюджет            
├── tools.py      MCP-инструменты
├── server.py     /mcp и /health
├── fixtures/     сырые ответы API для проверок
└── tests/        
tnv@debian:~/ai_inference/web-search-mcp$ ls
app  Dockerfile  web-search-mcp.yml
```
### web-search-mcp.yml
```
services:
  web-search-mcp:
    build: .
    image: web-search-mcp:latest
    container_name: web-search-mcp
    volumes:
      - ./app:/app
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
      - MCP_AUTH_TOKEN=${WEB_SEARCH_MCP_AUTH_TOKEN}
      - PORT=8000
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python3", "-c",
             "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)"]
      interval: 60s
      timeout: 10s
      retries: 3
    networks:
      - service

networks:
  service:
    name: service
    external: true
```
