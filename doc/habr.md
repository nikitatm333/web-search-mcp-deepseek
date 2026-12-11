# web-search-mcp на основе DeepSeek Search API

Локальная AI-инфраструктура редко обходится без веб-поиска: модели нужны свежие данные, а не только то, что попало в обучение. RAG закрывает часть задач, но с веб-поиском и deep search всё сложнее: мы зависим от провайдеров поисковых движков. Яндекс даёт хорошие возможности и его легко оплатить, но цены кусаются; Google, DuckDuckGo и другие стоят примерно столько же, а вот с оплатой из России возникают трудности.

В этой статье мы собираем `web-search-mcp`: MCP-сервер, который оборачивает DeepSeek Search API и отдаёт модели инструмент веб-поиска. Стек локальный: LibreChat как веб-интерфейс, vLLM как inference-сервер, Docker Compose как способ всё поднять. В конце подключаем сервер к LibreChat и проверяем на живом запросе.

## Стоимость и качество поисковых API

### DeepSeek Search API

| API | Цена за 1000 запросов |
|---|---|
| Search API | **$0.75** |
| Fetch API (чтение страницы) | **$0.75** |

Тарификация идёт за число **успешных** запросов: HTTP 200 и непустой результат. Неудачные попытки не списываются, а параметр `count` на цену не влияет.

> Генерация самой модели тарифицируется отдельно, по токенам, и к стоимости Search API не относится.

### Yandex Search API

| Тип запроса | ₽ за 1000 запросов |
|---|---|
| Синхронный, дневной | **488** |
| Синхронный, ночной (00:00-07:59 МСК) | **366** |
| Отложенный / async (в ~16 раз дешевле) | **30,5** |

Есть нюансы: ограничение по числу запросов в час, и мы периодически видели в логах 403 по непонятным причинам со стороны провайдера.

### Сравнение качества

DeepSeek Search API покрывает широкий пул запросов и показывает хорошие результаты на вопросы из разных областей. Яндекс сильнее на рунете, но с честной оговоркой про ограничения, которые сохраняются на текущий момент. Для локального ассистента это значит, что провайдеров в идеале должно быть несколько, но начать можно с одного.

## Провайдер DeepSeek: первое обращение к API

В качестве базы:

- MAIN_MODEL=huihui-ai/Huihui-granite-4.1-3b-abliterated
- GPU_ID_GF_RTX_3050=NVIDIA GeForce RTX 3050
- WEB_APP=LIBRECHAT (обычно мы работаем с open-webui, но в качестве эксперимента пробуем LibreChat)
- VLLM=vllm/vllm-openai:v0.22.1-cu129

Вся микросервисная AI-инфраструктура поднимается одним `docker-compose.yml`:

```yaml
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

Обратимся к официальной документации https://api-docs.deepseek.com/guides/search/#request-1, получим API-ключ DeepSeek и проверим работоспособность. Для первого теста достаточно короткого скрипта:

```text
tnv@debian:~/ai_inference$ ls web-search-mcp/
app  Dockerfile
tnv@debian:~/ai_inference$ ls web-search-mcp/app/
deepseek.py  fixtures  requirements.txt
tnv@debian:~/ai_inference$ cat web-search-mcp/app/deepseek.py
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

`need_content=True` - главный источник «раздувания» ответа. Если нужно только описание, ставим `False`. Цена не зависит от `count`: $0.75 за 1000 успешных запросов, списывается только при HTTP 200 и непустом `results`.

Запускаем из контейнера:

```text
root@788efd102b85:/app# python deepseek.py "Как работать с DeepSeek Search API"
```

Получаем 10 результатов. Сохранив ответ в JSON, его можно спокойно разобрать локально. Минимальный парсер выглядит так:

```python
def parse(data: dict) -> list[dict]:
    return data.get("results") or []
```

Структура ответа:

```json
{ "results": [ { … }, { … } ] }
```

Поля одного результата:

```text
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

И сами источники:

```text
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

Уже на этом этапе видно, что ссылки приходят с артефактами: якорями, трекинг-параметрами, разными вариантами одного адреса. Поэтому нужен `norm_url` - нормализация URL и дедупликация.

### deepseek.py

```python
import os
from urllib.parse import parse_qsl, urlencode, urlparse

import httpx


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
    base = p.netloc.lower().removeprefix("www.") + p.path.rstrip("/")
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

Одна деталь в `norm_url`: домен приводится к нижнему регистру до срезания `www.`. Если поменять порядок, адрес вида `https://WWW.Example.com` перестанет нормализоваться и дедупликация пропустит дубль.

Теперь добавляем `search()`:

```python
async def search(query: str, count: int = 10, need_content: bool = True) -> list[dict]:
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(
            "https://api.deepseek.com/v1/tools/search",
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
            json={"query": query, "count": count, "need_content": need_content},
        )
    r.raise_for_status()
    return parse(r.json())
```

и проверяем в контейнере:

```text
root@16736bf7d58d:/app# python3 -c "
import asyncio
from deepseek import search
d = asyncio.run(search('как работать с deepseek search api'))
print(len(d), d[0]['url'] if d else 'пусто')"
10 https://api-docs.deepseek.com/zh-cn/news/news261113/
root@16736bf7d58d:/app#
```

## Структура проекта

Для MVP достаточно двух файлов с кодом:

```text
web-search-mcp/
├── app/
│   ├── server.py
│   └── deepseek.py
├── Dockerfile
└── web-search-mcp.yml
```

- `deepseek.py` - HTTP-клиент и разбор ответа: `parse()`, `search()`.
- `server.py` - MCP-сервер: объявляет инструмент и запускает транспорт.
- `Dockerfile` - образ на `python:3.12-slim`.
- `web-search-mcp.yml` - описание сервиса в compose.

Разделение простое: `deepseek.py` отвечает за то, как получить данные, `server.py` - за то, как отдать их модели.

## MCP: что это и кто с кем разговаривает

Если пойти в сеть и поискать определение MCP, скорее всего вы увидите что-то такое:

«…это открытый стандартизированный протокол прикладного уровня, предназначенный для унификации взаимодействия между большими языковыми моделями (LLM) и внешними источниками данных или вычислительными инструментами…»

Для поверхностного понимания - нормально. Но есть одна оговорка, без которой дальше будет путаница.

Строго говоря, LLM не взаимодействует с протоколом напрямую. Модель не открывает соединений, не шлёт HTTP-запросов и вообще не знает слова «MCP». Всё, что она умеет, - это, получив контекст, ответить либо текстом, либо **намерением** вызвать инструмент. Это намерение она формулирует в формате своего провайдера: у OpenAI это `tool_calls`, у Anthropic - блоки `tool_use`, у открытых моделей - что-то своё. Формат везде разный, и MCP тут ни при чём.

Дальше намерение подхватывает приложение, внутри которого работает модель, и уже оно переводит это намерение в сообщение протокола. То есть MCP - это язык, на котором разговаривают приложение и поставщик инструментов, а модель лишь сообщает, чего хочет.

При этом о доступных инструментах модель узнаёт не из протокола - она его не видит. Приложение заранее кладёт ей в контекст список: «есть такие функции, вот их аргументы». Модель читает этот список и выбирает. Если описание кривое - она выберет неправильно или сочинит несуществующий аргумент.

Такое разделение даёт три свойства. Во-первых, сервер можно написать один раз и использовать в любом host. Во-вторых, host полностью контролирует, какие возможности видит модель и какие вызовы разрешать - это основа политики безопасности. В-третьих, протокол остаётся нейтральным к модели: смена LLM не требует менять серверы.

### Архитектура: три роли

MCP различает три сущности.

- Host - приложение, с которым взаимодействует человек: чат-клиент, IDE, backend сервиса. Host содержит модель и управляет одним или несколькими MCP-клиентами.
- Client - компонент внутри host, поддерживающий соединение ровно с одним сервером. Клиент отвечает за транспорт, рукопожатие, сессии, отправку запросов и приём ответов. На каждый сервер - свой клиент.
- Server - программа, публикующая возможности: инструменты, ресурсы, шаблоны промптов. Сервер ничего не знает о модели и о других серверах.

```text
┌────────────────────────── Host ──────────────────────────┐
│                                                          │
│   ┌─────────────┐         ┌──────────────────────────┐   │
│   │   Модель    │◄───────►│  MCP-клиент              │   │
│   │   (LLM)     │ контекст│  (транспорт, сессия)     │   │
│   └─────────────┘         └───────────┬──────────────┘   │
└───────────────────────────────────────┼──────────────────┘
                                        │ JSON-RPC
                                        ▼
                          ┌──────────────────────────┐
                          │  MCP-сервер              │
                          │  (инструменты, ресурсы)  │
                          └──────────────────────────┘
```

### Как устроен протокол

Технически MCP работает поверх JSON-RPC 2.0. Сообщения бывают трёх видов: запрос (есть `id`, ждёт ответ), ответ (тот же `id`, одно из полей `result` или `error`) и уведомление (нет `id`, ответа не ждёт).

Транспортов два. `stdio` - клиент запускает сервер как подпроцесс и общается через `stdin`/`stdout`. `Streamable HTTP` - сервер публикует один HTTP-эндпоинт, обычно `/mcp`: `POST` для сообщений, опциональный `GET` для потока событий, сессия через заголовок `Mcp-Session-Id`.

Соединение проходит цикл: инициализация, работа, завершение. На инициализации стороны обмениваются `initialize`, согласуют версию протокола (строка-дата, например `2025-06-18`) и возможности (`capabilities`), после чего клиент отправляет `notifications/initialized`. Для инструментов дальше используются два метода: `tools/list` возвращает список с именем, описанием и схемой аргументов `inputSchema`, а `tools/call` выполняет инструмент по имени и возвращает результат в `content[]` с признаком `isError`.

## Реализация MCP-сервера

Весь сервер - это `server.py`:

```python
import os

from mcp.server.mcpserver import MCPServer
from starlette.responses import PlainTextResponse

from deepseek import search

PORT = int(os.getenv("PORT", "8000"))

mcp = MCPServer("web-search-mcp")


@mcp.tool()
async def web_search(query: str, count: int = 10, content: bool = False) -> list[dict]:
    """DeepSeek Search API.

    Возвращает список документов: title, site, url, snippet, summary, date.
    При content=True добавляет тело страницы (до 6000 символов).
    """
    docs = await search(query, count=count, need_content=content)
    if not content:
        for d in docs:
            d.pop("content", None)
    return docs[:count]


@mcp.custom_route("/health", methods=["GET"])
async def health(request):
    return PlainTextResponse("ok")


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=PORT)
```

`mcp = MCPServer("web-search-mcp")` создаёт сервер. В актуальной версии библиотеки объект называется `MCPServer`; в ранних версиях он назывался `FastMCP`, отсюда путаница в старых примерах.

`@mcp.tool()` - главный декоратор. Он делает две вещи. Первая: кладёт функцию в реестр инструментов под именем `web_search`. Вторая: читает сигнатуру и аннотации типов и строит из них JSON-схему аргументов, которую потом получит клиент. Именно из `query: str`, `count: int` и `content: bool` рождается описание «этот инструмент принимает строку, число и булево значение». Это поведение SDK, а не требование протокола: протоколу достаточно готовой JSON-схемы, а SDK генерирует её за нас.

`async def` нужен потому, что `search()` внутри ходит в сеть. Тело функции намеренно скучное: вызвать `search()`, при `content=False` выкинуть из документов поле `content`, обрезать список до `count`.

`@mcp.custom_route("/health")` - обычный HTTP-эндпоинт, не MCP. Он нужен docker-compose, чтобы проверять живость процесса.

`mcp.run(transport="streamable-http", host="0.0.0.0", port=PORT)` запускает транспорт. `streamable-http` включает сетевой режим, эндпоинт по умолчанию - `/mcp`. `0.0.0.0` обязателен, если сервер должен быть доступен из других контейнеров.

Чего в файле нет: обработки `initialize`, выдачи `Mcp-Session-Id`, разбора `tools/list` и `tools/call`, JSON-RPC. Всё это уже реализовано внутри библиотеки `mcp`; мы описываем только то, что сервер умеет.

### web-search-mcp.yml

```yaml
services:
  web-search-mcp:
    build: .
    image: web-search-mcp:latest
    container_name: web-search-mcp
    volumes:
      - ./app:/app
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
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

Несколько замечаний по файлу. `volumes: ./app:/app` монтирует код внутрь контейнера: после правки `server.py` достаточно `docker restart`, а `--build` нужен только при изменении `requirements.txt`. `healthcheck` проверяет лишь живость HTTP-процесса через `/health`, но не работоспособность самого поиска. Авторизацию в MVP не делаем: `MCP_AUTH_TOKEN` появится позже, когда на стороне сервера будет проверка токена, - сейчас такая переменная просто игнорируется.

Собираем и запускаем:

```bash
docker compose up -d --build web-search-mcp
```

### Как проверить без готового клиента

В пакете `mcp` уже есть готовый `Client`: он проводит рукопожатие, запоминает `Mcp-Session-Id`, выставляет заголовки и умеет ровно две вещи, которые нам нужны, - `list_tools()` и `call_tool()`.

```bash
docker exec -i web-search-mcp python3 - <<'EOF'
import asyncio
from mcp import Client

async def main():
    async with Client("http://localhost:8000/mcp") as c:
        tools = await c.list_tools()
        print("tools:", [t.name for t in tools.tools])

        res = await c.call_tool("web_search", {"query": "deepseek search api", "count": 3})
        print("is_error:", res.is_error)
        for b in res.content:
            print(b.type, "|", b.text[:200])

asyncio.run(main())
EOF
```

Любое приложение с MCP, и LibreChat в том числе, делает два содержательных запроса (не считая рукопожатия). Сначала спрашивает, какие есть инструменты:

```python
tools = await c.list_tools()
```

Потом вызывает нужный:

```python
res = await c.call_tool("web_search", {"query": "deepseek search api", "count": 3})
```

## Подключение к LibreChat: librechat.yaml

Все настройки LibreChat, включая MCP, живут в `librechat.yaml`. У нас файл лежит в `web-ui/` и монтируется в контейнер:

```yaml
version: 1.3.19

endpoints:
  custom:
    - name: Work
      apiKey: ${VLLM_API_KEY}
      baseURL: http://vllm-main:8000/v1
      models:
        default: [granite-4.1-3b]
        fetch: true
      titleConvo: true
      titleModel: current_model
      modelDisplayLabel: Work · local

interface:
  customWelcome: Work
  landingFooter: false

mcpSettings:
  allowedAddresses:
    - 'web-search-mcp:8000'

mcpServers:
  web-search:
    type: streamable-http
    url: http://web-search-mcp:8000/mcp
    timeout: 30000
    initTimeout: 10000
    serverInstructions: true
```

Разберём блоки.

**`version`** - версия схемы конфигурации LibreChat. По ней приложение понимает, какие поля допустимы.

**`endpoints.custom`** - локальный OpenAI-совместимый endpoint на vLLM. `baseURL` указывает на `vllm-main:8000` по имени контейнера внутри docker-сети, `models.default` - имя модели, `fetch: true` - подтягивать список моделей у сервера, `titleModel: current_model` - генерировать заголовки диалогов той же моделью.

**`interface`** - косметика: приветствие и футер.

**`mcpSettings`** - общие настройки MCP. Здесь важен `allowedAddresses`: это список `host:port`, которым разрешено подключаться к приватным адресам. `web-search-mcp` - внутреннее docker-имя, а LibreChat по умолчанию блокирует MCP-серверы на приватных IP (защита от SSRF). Без этой строки сервер молча пропускается, а в логах появляется `[MCP] Domain not allowed; skipping all server tools`. Если бы MCP-сервер был на публичном домене, строка была бы не нужна.

**`mcpServers`** - сами серверы. Ключ (`web-search`) - имя, под которым сервер появится в интерфейсе. Поля:

- `type` - транспорт: `stdio`, `sse`, `streamable-http` (алиас `http`) или `websocket`. У нас `streamable-http`.
- `url` - адрес MCP-эндпоинта: `http://web-search-mcp:8000/mcp`.
- `timeout` - таймаут запросов к серверу в миллисекундах.
- `initTimeout` - таймаут инициализации.
- `serverInstructions` - включать ли инструкции сервера в контекст модели: `true` - свои, `false` - не включать, строка - переопределить.
- `headers` - опционально, для авторизации, например `Authorization: 'Bearer ${TOKEN}'`.
- `customUserVars` и `oauth` - для серверов с пользовательскими кредами или OAuth; нам не нужны.

LibreChat читает конфигурацию только при старте, поэтому после правки:

```bash
docker compose restart librechat
```

Проверяем логи:

```bash
docker compose logs librechat 2>&1 | grep -i mcp
```

Ожидаемо:

```text
[MCP][web-search] URL: http://web-search-mcp:8000/mcp
[MCP][web-search] Tools: web_search
[MCP][web-search] Initialized in: 45ms
[MCP] Initialized with 1 configured server and 1 tool.
```

Практическая оговорка: `docker compose restart` перезапускает уже существующий контейнер с его старым конфигом монтирования. Если контейнер когда-то создавался из другого каталога, рестарт упадёт на монтировании файла - тогда нужен `docker compose up -d --force-recreate librechat`.

## Проверка в чате

Теперь посмотрим на всё глазами пользователя. В чате, в панели ввода, есть кнопка **MCP Servers**: включаем `web-search` (статус `Connected`) и спрашиваем:

> Привет, найди в сети актуальную версию Qwen

Модель решает, что без поиска не обойтись, и вызывает инструмент:

```text
Выполнено: web_search          0,8 с
```

Под вызовом - то, что вернул сервер (обрезано):

```json
{
  "rank": 0,
  "title": "Model releases and updates - Alibaba Cloud - qwen3.7-max-2026-05-20",
  "site": "Alibaba Cloud",
  "url": "https://www.alibabacloud.com/help/en/model-studio/newly-released-models#16",
  "snippet": "The Max model, the largest and most capable in the Qwen3.7 series...",
  "date": "2026-11-20",
  "score": 2.479
}
{
  "rank": 1,
  "title": "Model releases and updates - Alibaba Cloud - Internet of Things",
  "url": "https://www.alibabacloud.com/help/en/model-studio/newly-released-models?...#1",
  "snippet": "qwen4-max - Qwen4-Max is the next-generation flagship multimodal model...",
  "date": "2026-11-15",
  "score": 2.479
}
...
```

Инструмент вернул десять источников: официальную страницу Alibaba Cloud с релизами, блог Qwen, Hugging Face, пару новостных перепечаток. Через секунду модель собрала из них ответ:

Qwen4-Max - новый флагман, 2,4 T параметров, нативное зрение (изображения, видео), контекст до 1 млн токенов, релиз 16 ноября 2026. Есть также открытая Qwen4-35B-A3B (4 декабря 2026), MoE ~35B всего / ~3,8B активных. До этого - Qwen3.8, Qwen3.7 (Max/Plus), Qwen3.6.

Но именно здесь хорошо видно, что поиск и синтез - разные этапы, и провалиться может любой из них. Сервер отдал чистый JSON, а вот итоговый текст - уже работа модели, и у небольшой `granite-4.1-3b` он поплыл:

- ответ наполовину на немецком («Aktuelle версия»), хотя вопрос по-русски;
- обрывки вида «3 б трехдневных сырьевых активных параметров» - мусор генерации;
- числа не сходятся с источниками: модель пишет «≈ 0,05 USD/100k», а в выдаче «0,075 USD за 1M» - разница на порядок;
- противоречие по контексту: Hugging Face говорит про 1M токенов у Qwen4-35B-A3B, а EmpirioLabs - про 128K. Модель это не подсветила, а смешала в один ответ.

То есть MCP-часть работает как задумано, а качество финального ответа упирается уже в две вещи: в то, насколько чисто API отдаёт выдачу, и в то, насколько хорошо модель умеет её пересказывать. Первое лечится дедупликацией, слиянием провайдеров и отсечкой мусора; второе - выбором модели и промптом. Дальше можно идти либо в сторону качества поиска, либо в сторону качества синтеза.

## Вывод

Если захотите повторить и улучшить у себя - начните с малого, это почти бесплатно:

- почистите URL от трекинг-параметров и склейте дубли;
- ограничьте число результатов с одного домена (2-3), иначе один сайт забивает всю выдачу;
- обрежьте `content` и `summary` - контекст и деньги скажут спасибо;
- добавьте простой кеш по запросу, чтобы не платить дважды за одно и то же;
- отдавайте модели структурированный JSON, а не текст, который надо парсить.

А когда база стабилизируется, следующий шаг - агрегация нескольких провайдеров. Мы видим это так: два провайдера (например, Яндекс и DeepSeek), дедупликация по URL и слияние через RRF - если результат есть у обоих, он поднимается выше. Дальше прогон через reranker, но финальный порядок - смесь reranker и RRF, иначе провайдер с длинными описаниями задавливает остальных. И резервация: каждому провайдеру гарантировано место в выдаче. Плюс кеш. Это уже не MVP, а следующий этап.
