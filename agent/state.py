from langgraph.graph.message import add_messages
from langchain.messages import AnyMessage
from typing import TypedDict, Annotated
from engine.infer_engine import Messages


class MessagesState(TypedDict, total=False):
    # 智能体主机相关信息
    agent_messages: Annotated[list[AnyMessage], add_messages]
    agent_times: int
    vqa_info: str
    image_path: str
    # 后续适配不同模态
    tool_modalities: list[str]
    # LRM 相关信息
    lrm_messages: Messages
    io_ids: tuple[list[int], list[int]]
    token_dicts: list[dict]
    # Sentence Parse 相关信息
    sentences: list[list[dict]]
    sentences_dict: dict
    # Claim Extract 相关信息
    claims: list[dict]
    # Uncertainty Quantify 相关信息
    unreliable_claims: list[dict]
    # Memory 相关信息
    tool_cache: dict[str, dict]
    memory_raw: list[dict]
    memory_list: list[dict]
    judge_memory_text: str
    pending_tool_records: list[dict]
    pending_advise_records: list[dict]
    pending_judge_records: list[dict]
    # memory_node 自己决定下一跳
    memory_next: str
    # Advise Organize 相关信息
    advises: list
    # LRM Rethink 相关信息
    rethink_times: int
