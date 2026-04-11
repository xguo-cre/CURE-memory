import os
import json
import copy
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from vllm import LLM
from PIL import Image
from langgraph.graph import StateGraph, START, END
from langchain.messages import ToolMessage, AIMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from agent.state import MessagesState
from engine.infer_engine import Messages, InferenceEngine
from engine.beam_search_engine import BeamEngine
from engine.log_engine import LogEngine
from nodes.sentence_parse import sentence_parse
from nodes.claim_extract import ClaimExtractor
from nodes.entropy_uq import EntropyUQ
from nodes.ccp_uq import CCPAnalyzer
from nodes.nli_uq import NLITasklUQ
from nodes.agent_judge import build_agent_input
from nodes.lrm_rethink import build_rethink_input
from nodes.memory_node import run_memory_node
from agent.memory_utils import (
    build_tool_cache_key,
    format_tool_output_content,
    is_cacheable_tool,
    render_judge_memory_text,
)
from tools import *
from utils import parse_llm_json_output, load_prompts_from_file
transformers.logging.set_verbosity_error()


TOOL_MODALITY_REQUIREMENTS = {
    'chest_xray_classification': 'xray',
    'chest_xray_segmentation': 'xray',
    'chest_xray_report_generation': 'xray',
}

class Agent:
    def __init__(self, args, temperature: int = 0):
        self.args = args

        if self.lrm_only_enabled:
            self.agent_model = None
            self.agent_tools = {}
        else:
            # 智能体实例
            agent_model = ChatOpenAI(
                model=args.agent_model_name,
                temperature=temperature,
                api_key=SecretStr(os.environ['API_KEY']),
                base_url=os.environ['BASE_URL'])
            tools = [
                ChestXRayClassificationTool(cache_dir=args.tool_model_dir, device=args.agent_device),
                ChestXRaySegmentationTool(cache_dir=args.tool_model_dir, device=args.agent_device),
                ChestXRayReportGenerationTool(cache_dir=args.hf_model_dir, device=args.agent_device),
                LlavaMedTool(cache_dir=args.hf_model_dir, device=args.agent_device),
                WebSearchTool(tavily_api_key=os.environ['TAVILY_API_KEY']),
            ]
            self.agent_model = agent_model.bind_tools(tools)
            self.agent_tools = {tool.name: tool for tool in tools}

        # 引擎初始化
        lrm_model = LLM(model=args.lrm_model_name, dtype='bfloat16', max_model_len=args.max_model_len,
                        tensor_parallel_size=1, gpu_memory_utilization=args.gpu_memory_utilization)
        self.lrm_engine = InferenceEngine(args, model=lrm_model)

        if self.lrm_only_enabled:
            self.beam_engine = None
            self.claim_extractor = None
            self.token_level_uq = None
            self.claim_level_uq = None
            self.context_level_uq = None
        else:
            self.beam_engine = BeamEngine(model=lrm_model)

            # 其他模块实例
            self.claim_extractor = ClaimExtractor(args)
            self.token_level_uq = EntropyUQ()
            nli_model_name = os.path.join(args.hf_model_dir, 'microsoft/deberta-large-mnli')  # noqa
            nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)  # noqa
            nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
            nli_model.to(args.agent_device).eval()
            self.claim_level_uq = CCPAnalyzer(nli_tokenizer, nli_model, self.beam_engine)
            self.context_level_uq = NLITasklUQ(nli_tokenizer, nli_model)

        self.agent = self._build_workflow()

    def _build_workflow(self):
        agent_builder = StateGraph(MessagesState)  # type: ignore

        # Add nodes
        agent_builder.add_node('lrm_inference_node', self.lrm_inference_node)  # type: ignore
        if self.lrm_only_enabled:
            agent_builder.add_edge(start_key=START, end_key='lrm_inference_node')
            agent_builder.add_edge(start_key='lrm_inference_node', end_key=END)
            return agent_builder.compile()
        agent_builder.add_node('sentence_parse_node', self.sentence_parse_node)  # type: ignore
        agent_builder.add_node('claim_extract_node', self.claim_extract_node)  # type: ignore
        agent_builder.add_node('uncertainty_quantify_node', self.uncertainty_quantify_node)  # type: ignore
        agent_builder.add_node('agent_judge_node', self.agent_judge_node)  # type: ignore
        agent_builder.add_node('tool_call_node', self.tool_call_node)  # type: ignore
        if self.memory_enabled:
            agent_builder.add_node('memory_node', self.memory_node)  # type: ignore
        agent_builder.add_node('advise_organize_node', self.advise_organize_node)  # type: ignore
        agent_builder.add_node('lrm_rethink_node', self.lrm_rethink_node)  # type: ignore

        # Add edges to connect nodes
        agent_builder.add_edge(start_key=START, end_key='lrm_inference_node')
        agent_builder.add_edge(start_key='lrm_inference_node', end_key='sentence_parse_node')
        agent_builder.add_edge(start_key='sentence_parse_node', end_key='claim_extract_node')
        agent_builder.add_edge(start_key='claim_extract_node', end_key='uncertainty_quantify_node')
        agent_builder.add_edge(start_key='uncertainty_quantify_node', end_key='agent_judge_node')
        agent_builder.add_conditional_edges(source='agent_judge_node', path=self.should_call_tool,
                                            path_map=['tool_call_node', 'advise_organize_node'])
        if self.memory_enabled:
            agent_builder.add_edge(start_key='tool_call_node', end_key='memory_node')
            agent_builder.add_edge(start_key='advise_organize_node', end_key='memory_node')
            agent_builder.add_conditional_edges(
                source='memory_node',
                path=self.after_memory,
                path_map={
                    'agent_judge_node': 'agent_judge_node',
                    'lrm_rethink_node': 'lrm_rethink_node',
                    '__end__': END,
                },
            )
        else:
            agent_builder.add_edge(start_key='tool_call_node', end_key='agent_judge_node')
            agent_builder.add_conditional_edges(source='advise_organize_node', path=self.should_rethink,
                                                path_map=['lrm_rethink_node', END])
        agent_builder.add_conditional_edges(source='lrm_rethink_node', path=self.maximum_rethink,
                                            path_map=['sentence_parse_node', END])

        # Compile the agent
        return agent_builder.compile()

    @property
    def memory_enabled(self) -> bool:
        return bool(getattr(self.args, 'memory', False))

    @property
    def lrm_only_enabled(self) -> bool:
        return bool(getattr(self.args, 'lrm_only', False))

    def lrm_inference_node(self, state: MessagesState):
        lrm_messages = state['lrm_messages']
        io_text, io_ids, token_dicts = self.lrm_engine.run(lrm_messages)
        lrm_messages.add(role='assistant', text=io_text[1])
        return {'lrm_messages': lrm_messages, 'io_ids': io_ids, 'token_dicts': token_dicts}

    @staticmethod
    def sentence_parse_node(state: MessagesState):
        token_dicts = state['token_dicts']
        sentences = sentence_parse(token_dicts)
        sentences_dict = {}
        for i, s in enumerate(sentences):
            sentences_dict.update({f'{i}': ''.join(d['text'] for d in s).strip().replace('\n', '\\n')})
        return {'sentences': sentences, 'sentences_dict': sentences_dict}

    def claim_extract_node(self, state: MessagesState):
        sentences_dict = state['sentences_dict']
        claims = self.claim_extractor.run(sentences_dict)
        return {'claims': claims}

    def uncertainty_quantify_node(self, state: MessagesState):
        """
        实现 Uncertainty Quantification (UQ)，分为三个层次：
        1. token-level UQ: 计算所有 token 香农熵的 z-score，找出高熵 token，将相关原子声明标记为不可靠
        2. claim-level UQ: 计算原句中所有包含在原子声明中的 word 的 CCP 指标，取最小值聚合为原子声明的 CCP 指标，将低指标原子声明标记为不可靠
        3. context-level UQ: 基于 NLI 模型交叉判定所有原子声明的关系，记录产生矛盾的双方原子声明，将矛盾次数多的原子声明标记为不可靠
        """
        token_dicts = state['token_dicts']
        sentences = state['sentences']
        claims = state['claims']
        if not claims:  # 如果 claims 是空列表，则 unreliable_claims 也返回空列表
            return {'unreliable_claims': []}
        input_ids, output_ids = state['io_ids']
        unreliable_claim_ids = set()
        unreliable_claim_ids.update(self.token_level_uq.run(token_dicts, sentences, claims))
        unreliable_claim_ids.update(self.claim_level_uq.run(sentences, claims, input_ids, output_ids))
        unreliable_claim_ids.update(self.context_level_uq.run(claims))
        unreliable_claims = [claims[i] for i in sorted(unreliable_claim_ids)]
        return {'unreliable_claims': unreliable_claims}

    def agent_judge_node(self, state: MessagesState):
        """找出 incorrect claims，response.content 为 dict[str, str]"""
        if not state['unreliable_claims']:
            response = AIMessage('')
        else:
            messages = build_agent_input(state, self.args.prompt_file)
            response = self.agent_model.invoke(messages)
        return {'agent_messages': [response], 'agent_times': state.get('agent_times', 0) + 1}

    @staticmethod
    def _cache_entry(raw_output, status: str) -> dict:
        return {
            'raw_output': raw_output,
            'status': status,
        }

    def tool_call_node(self, state: MessagesState):
        result = []
        pending_tool_records = []
        tool_cache = copy.deepcopy(state.get('tool_cache', {}))
        tool_modalities = set(state.get('tool_modalities', ['general']))
        for tool_call in state['agent_messages'][-1].tool_calls:
            tool_name = tool_call['name']
            tool_args = copy.deepcopy(tool_call['args'])
            cache_hit = False

            required_modality = TOOL_MODALITY_REQUIREMENTS.get(tool_name)
            if required_modality is not None and required_modality not in tool_modalities:
                raw_output = {
                    'error': (
                        f'This sample does not support the required "{required_modality}" tool modality in the current '
                        'pipeline. Please rely on general visual reasoning or tools that are not modality-specific instead.'
                    ),
                    'degraded': True,
                }
                status = 'error'
                result.append(ToolMessage(
                    tool_call_id=tool_call['id'],
                    content=format_tool_output_content(raw_output),
                    name=tool_name,
                    status=status,
                    additional_kwargs={'args': tool_args, 'cache_hit': False},
                ))
                continue

            tool = self.agent_tools[tool_name]

            if self.memory_enabled and is_cacheable_tool(tool_name):
                cache_key = build_tool_cache_key(tool_name, tool_args)
                cache_entry = tool_cache.get(cache_key)
                if cache_entry is not None:
                    raw_output = cache_entry['raw_output']
                    status = cache_entry['status']
                    cache_hit = True
                else:
                    output = tool.invoke(tool_args)
                    raw_output, status = output[0], output[1]['status']
                    if status == 'success':
                        tool_cache[cache_key] = self._cache_entry(raw_output, status)
                        pending_tool_records.append({
                            'source': tool_name,
                            'raw': raw_output,
                        })
            else:
                output = tool.invoke(tool_args)
                raw_output, status = output[0], output[1]['status']
                if self.memory_enabled and status == 'success':
                    pending_tool_records.append({
                        'source': tool_name,
                        'raw': raw_output,
                    })

            result.append(ToolMessage(
                tool_call_id=tool_call['id'],
                content=format_tool_output_content(raw_output),
                name=tool_name,
                status=status,
                additional_kwargs={'args': tool_args, 'cache_hit': cache_hit},
            ))
        output_state = {'agent_messages': result}
        if self.memory_enabled:
            output_state.update({
                'tool_cache': tool_cache,
                'pending_tool_records': pending_tool_records,
            })
        return output_state

    def memory_node(self, state: MessagesState):
        return run_memory_node(state)

    @staticmethod
    def advise_organize_node(state: MessagesState):
        # 获取信息
        agent_messages = state['agent_messages']
        sentences_dict = state['sentences_dict']
        unreliable_claims = state['unreliable_claims']

        # 解析智能体输出的 JSON 内容
        incorrect_dict = parse_llm_json_output(agent_messages[-1].content)
        if not incorrect_dict or not isinstance(incorrect_dict, dict):
            return {
                'advises': [],
                'pending_advise_records': [],
                'pending_judge_records': [],
            }

        # 组织 advises，其中的字典键为 sentence（句子文本）和 mistake（错误原因）
        advises: list[dict[str, str]] = []
        for k, v in incorrect_dict.items():
            if int(k) >= len(unreliable_claims):
                continue  # 确保智能体返回的字典键不超过 unreliable_claims 的范围
            incorrect_claim = unreliable_claims[int(k)]
            sentence_text = sentences_dict[incorrect_claim['sentence']]
            advises.append({'sentence': sentence_text, 'mistake': v})
        output = {
            'advises': advises,
            'pending_advise_records': [],
            'pending_judge_records': [],
        }
        if advises:
            output['pending_advise_records'] = [{'source': 'advise_organize', 'raw': advises}]
        elif state.get('agent_times', 0) > 1:
            output['pending_judge_records'] = [{'source': 'agent_judge', 'raw': incorrect_dict}]
        return output

    def lrm_rethink_node(self, state: MessagesState):
        lrm_messages = build_rethink_input(state, self.args.prompt_file)
        io_text, io_ids, token_dicts = self.lrm_engine.run(lrm_messages)
        lrm_messages.add(role='assistant', text=io_text[1])
        del state['agent_messages'], state['agent_times']
        output = {
            'lrm_messages': lrm_messages,
            'io_ids': io_ids,
            'token_dicts': token_dicts,
            'rethink_times': state.get('rethink_times', 0) + 1,
        }
        if self.memory_enabled:
            output['judge_memory_text'] = render_judge_memory_text(state.get('memory_list', []))
        return output

    @staticmethod
    def should_call_tool(state: MessagesState):
        if state['agent_messages'][-1].tool_calls:
            return 'tool_call_node'
        return 'advise_organize_node'

    @staticmethod
    def should_rethink(state: MessagesState):
        if state['advises']:
            return 'lrm_rethink_node'
        return END

    @staticmethod
    def after_memory(state: MessagesState):
        return state.get('memory_next', '__end__')

    def maximum_rethink(self, state: MessagesState):
        if state['rethink_times'] < self.args.maximum_rethink_times:
            return 'sentence_parse_node'
        return END

    def show_agent(self, path='docs/agent_graph.png'):
        png_bytes = self.agent.get_graph(xray=True).draw_mermaid_png()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(png_bytes)
        print(f'Graph saved to {path}')

    @staticmethod
    def _safe_json_loads(text: str):
        try:
            return json.loads(text)
        except Exception:
            return text

    def _summarize_event(self, node_name: str, output: dict) -> dict:
        summary = {'node': node_name}
        if node_name.startswith('lrm_') and 'lrm_messages' in output:
            lrm_messages = output['lrm_messages'].data
            summary['assistant_text'] = lrm_messages[-1]['content'][0]['text']
        elif node_name == 'sentence_parse_node':
            summary['sentence_count'] = len(output.get('sentences_dict', {}))
            summary['sentences_dict'] = output.get('sentences_dict', {})
        elif node_name == 'claim_extract_node':
            summary['claim_count'] = len(output.get('claims', []))
            summary['claims'] = output.get('claims', [])
        elif node_name == 'uncertainty_quantify_node':
            summary['unreliable_claim_count'] = len(output.get('unreliable_claims', []))
            summary['unreliable_claims'] = output.get('unreliable_claims', [])
        elif node_name == 'agent_judge_node':
            agent_message = output['agent_messages'][0]
            summary['agent_times'] = output.get('agent_times', 0)
            summary['tool_calls'] = agent_message.tool_calls
            summary['content'] = parse_llm_json_output(agent_message.content) or agent_message.content
        elif node_name == 'tool_call_node':
            tool_messages = []
            for message in output.get('agent_messages', []):
                additional_kwargs = message.additional_kwargs if isinstance(message.additional_kwargs, dict) else {}
                tool_messages.append({
                    'name': message.name,
                    'tool_call_id': message.tool_call_id,
                    'status': message.status,
                    'cache_hit': additional_kwargs.get('cache_hit', False),
                    'args': additional_kwargs.get('args', additional_kwargs),
                    'content': self._safe_json_loads(message.content),
                })
            summary['tool_messages'] = tool_messages
            summary['pending_tool_records'] = output.get('pending_tool_records', [])
        elif node_name == 'memory_node':
            summary['memory_raw_count'] = len(output.get('memory_raw', []))
            summary['memory_list_count'] = len(output.get('memory_list', []))
            summary['memory_next'] = output.get('memory_next', '')
        elif node_name == 'advise_organize_node':
            summary['advise_count'] = len(output.get('advises', []))
            summary['advises'] = output.get('advises', [])
            summary['pending_advise_records'] = output.get('pending_advise_records', [])
            summary['pending_judge_records'] = output.get('pending_judge_records', [])
        return summary

    def invoke(self, case_id: str, image: str, text: str, qa_info: str,
               resize: tuple[float, float] = (512, 512), tool_modalities: list[str] | None = None) -> dict:
        # 缩放图像并重命名到缓存目录，防止图像名泄露信息给智能体
        os.makedirs(self.args.agent_temp_dir, exist_ok=True)
        target_path = os.path.join(self.args.agent_temp_dir, 'image.png')
        with Image.open(image) as img:
            if img.mode != 'L':
                img = img.convert('L')
            img.thumbnail(resize, Image.Resampling.LANCZOS)
            img.save(target_path)

        # 构建 LRM 的输入信息列表，初始化智能体状态
        lrm_messages = Messages()
        lrm_messages.add(role='system', text=load_prompts_from_file(self.args.prompt_file)['VQA_system'])
        lrm_messages.add(role='user', text=text, image=target_path)
        vqa_info = f'Image: "{target_path}"\n' + qa_info
        initial_state = MessagesState(
            lrm_messages=lrm_messages,
            vqa_info=vqa_info,
            image_path=target_path,
            tool_modalities=tool_modalities or ['general'],
        )
        if self.memory_enabled:
            initial_state.update({
                'tool_cache': {},
                'memory_raw': [],
                'memory_list': [],
                'judge_memory_text': '',
                'pending_tool_records': [],
                'pending_advise_records': [],
                'pending_judge_records': [],
            })

        log_engine = LogEngine(case_id=case_id, base_dir=getattr(self.args, 'log_dir', 'log'))
        # 使用 .stream() 循环获取每个节点的输出
        final_output = ''
        trace_steps = []
        for event in self.agent.stream(initial_state):  # type: ignore
            for node_name, output in event.items():
                log_engine.run(node_name=node_name, output=output)
                trace_steps.append(self._summarize_event(node_name, output))
                if node_name.startswith('lrm_'):
                    final_output = output['lrm_messages'].data[-1]['content'][0]['text']
        rethink_count = sum(1 for step in trace_steps if step['node'] == 'lrm_rethink_node')
        tool_call_count = sum(len(step.get('tool_messages', [])) for step in trace_steps if step['node'] == 'tool_call_node')
        return {
            'output': final_output,
            'trace': {
                'case_id': case_id,
                'image': target_path,
                'tool_called': tool_call_count > 0,
                'tool_call_count': tool_call_count,
                'rethink_count': rethink_count,
                'steps': trace_steps,
            }
        }
