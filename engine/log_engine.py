import os
import copy
import time
import json
import logging
from datetime import datetime
from utils import parse_llm_json_output


class LogEngine:
    def __init__(self, case_id: str, base_dir: str | None = None, skip_keys: set | None = None):
        self.case_id = case_id
        self.base_dir = base_dir if base_dir else 'log'
        self.skip_keys = skip_keys if skip_keys else {'io_ids', 'token_dicts', 'sentences'}
        self.logger = self.logger_init()
        self.last_time = time.time()

    @staticmethod
    def logger_init():
        """创建全局的 logger"""
        logger = logging.getLogger('LogEngine')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger

    def handler_init(self, case_id: str | int, node_name: str):
        """为每个日志文件创建独立的 handler"""
        # 创建 case 目录
        if type(case_id) != str:
            case_id = str(case_id)
        case_dir = os.path.join(self.base_dir, case_id)
        os.makedirs(case_dir, exist_ok=True)

        # 拼接日志文件名
        now = datetime.now()
        timestamp = now.strftime('%Y-%m-%d_%H:%M:%S.%f')
        log_path = os.path.join(case_dir, f'{timestamp}_{node_name}.log')

        # 为每个节点创建新 handler
        handler = logging.FileHandler(log_path, encoding='utf-8')
        formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        return handler

    def format_dump(self, node_name: str, output: dict):
        if node_name == 'tool_call_node':  # 特殊处理 tool_call_node 数据
            for item in output['agent_messages']:
                additional_kwargs = item.additional_kwargs if isinstance(item.additional_kwargs, dict) else {}
                info = {
                    'args': additional_kwargs.get('args', additional_kwargs),
                    'cache_hit': additional_kwargs.get('cache_hit', False),
                    'content': item.content,
                    'status': item.status,
                    'tool_call_id': item.tool_call_id
                }
                text = json.dumps(info, indent=2, ensure_ascii=False, default=str)
                self.logger.info(f'{item.name}: {text}')
            if 'pending_tool_records' in output:
                text = json.dumps(output['pending_tool_records'], indent=2, ensure_ascii=False, default=str)
                self.logger.info(f'pending_tool_records: {text}')
        else:
            # 过滤 skip_keys
            filtered_output = {k: v for k, v in output.items() if k not in self.skip_keys}
            for k, v in filtered_output.items():
                if k == 'lrm_messages':  # 特殊处理 lrm_messages 数据
                    v = copy.deepcopy(v.data)
                    v[1]['content'][1]['image_url']['url'] = v[1]['content'][1]['image_url']['url'][:40] + '...'
                if k == 'agent_messages':  # 特殊处理 agent_messages 数据
                    if not (content := parse_llm_json_output(v[0].content)):
                        content = v[0].content
                    v = {'content': content, 'tool_calls': v[0].tool_calls}
                try:
                    text = json.dumps(v, indent=2, ensure_ascii=False, default=str)
                except (TypeError, ValueError):
                    text = str(v)
                self.logger.info(f'{k}: {text}')

    def run(self, node_name: str, output: dict):
        """
        为每个节点生成独立日志文件，目录结构：
        temp/case_id/2026-02-15_15:32:11.123456_node_name.log
        """
        # 计算运行时间
        now = time.time()
        elapsed = now - self.last_time
        self.last_time = now

        # 写入日志
        handler = self.handler_init(self.case_id, node_name)
        self.logger.info(f'Node: {node_name}')
        self.logger.info(f'Execution time: {elapsed:.6f} sec')

        # 写入格式化输出
        self.format_dump(node_name, output)

        # 关闭 handler
        handler.close()
        self.logger.removeHandler(handler)
