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