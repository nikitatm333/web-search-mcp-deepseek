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
Запускаем из контейнера:
root@788efd102b85:/app# python providers/deepseek.py "Как работать с DeepSeek Search API"


Так как count = 10, получаем 10 документов
> count — сколько результатов просим вернуть, по умолчанию 10, максимум 50.

Так выглядит results:
{ "results": [ { … }, { … } ] }
Его поля:
- title — заголовок страницы
- site_name — имя источника (PyPI, DeepSeek, …)
- site_icon — фавикон источника
- authority — авторитет домена, 0–4
- rerank_score — релевантность запросу, 0–3
- date — дата публикации
- url — ссылка
- summary — пересказ страницы
- snippet — фрагмент, совпадающий с запросом
- content — полный текст страницы, Markdown

### Реализация провайдера
Тесты провели, поэтому идем дальше - провайдер.



