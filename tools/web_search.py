from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
import os

try:
    from tavily import TavilyClient
    _TAVILY_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised via availability checks
    TavilyClient = None  # type: ignore[assignment]
    _TAVILY_IMPORT_ERROR = exc


class CallArgs(BaseModel):
    query: str = Field(..., description='Search query to look up')
    # call_reason: str = Field(..., description='The reason for calling this tool')

class WebSearchTool(BaseTool):
    """
    Use the API provided by the tavily platform for web searches.
    To avoid occupying excessive context, only return the answer summarized by the LLM.
    """  # noqa
    name: str = 'web_search'
    description: str = (
        'A web search tool for retrieving medical knowledge. Can be used to search typical findings '
        'of diseases, understand medical terms, or find relevant clinical guidelines and research. '
        'Input a clear search query, e.g., "typical findings of COVID-19 on chest X-rays". '
        'Output an LLM-generated answer to the query by summarizing the most relevant search results.'
    )
    args_schema: type[BaseModel] = CallArgs

    _client: TavilyClient = PrivateAttr()
    _max_results: int = PrivateAttr()
    _include_domains: list[str] = PrivateAttr()
    _available: bool = PrivateAttr(default=False)
    _init_error: str | None = PrivateAttr(default=None)

    def __init__(self, tavily_api_key: str, max_results: int = 5):
        super().__init__()
        self._max_results = max_results
        self._include_domains = [
            'pubmed.ncbi.nlm.nih.gov',  # 医学文献数据库
            'www.uptodate.com',  # 临床实践指南
            'www.medscape.com',  # 临床知识库  # noqa
            'www.cdc.gov',  # 公共卫生指南
            'www.who.int',  # 世界卫生组织
            'radiopaedia.org',  # 放射学病例  # noqa
            'www.rsna.org',  # 放射学病例  # noqa
            'www.acr.org',  # 影像学指南
            'en.wikipedia.org',  # 通用知识
            'scholar.google.com',  # 通用论文
        ]
        self._client = None  # type: ignore[assignment]

        if _TAVILY_IMPORT_ERROR is not None:
            self._init_error = f'tavily import failed: {_TAVILY_IMPORT_ERROR}'
            return
        if not tavily_api_key or not tavily_api_key.strip():
            self._init_error = 'missing TAVILY_API_KEY'
            return

        try:
            self._client = TavilyClient(tavily_api_key)
            self._available = True
        except Exception as exc:
            self._init_error = str(exc)

    def _run(self, query: str, **kwargs) -> tuple[dict, dict]:
        if not self._available or self._client is None:
            return {
                'error': self._init_error or 'web_search is unavailable',
                'degraded': True,
                'query': query,
            }, {'status': 'error'}
        try:
            response = self._client.search(
                query=query,
                include_answer='advanced',
                search_depth='advanced',
                max_results=self._max_results,
                include_domains = self._include_domains
            )
            output = {'answer': response['answer']}
            return output, {'status': 'success'}
        except Exception as e:
            return {'error': str(e)}, {'status': 'error'}
