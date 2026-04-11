import re
import math
import heapq
import torch
from vllm import LLM, TokensPrompt
from vllm.sampling_params import BeamSearchParams
from vllm.logprobs import Logprob


class BeamEngine:
    """基于 vLLM 的大模型 Beam Search 引擎"""
    def __init__(self, model: LLM):
        self.model = model
        self.tokenizer = self.model.llm_engine.tokenizer
        self.word_boundary_pattern = re.compile(r'[\s.,;:!?)\]}]')

    def _is_word_boundary(self, token_text: str) -> bool:
        """判断是否为 word 边界"""
        return bool(self.word_boundary_pattern.search(token_text)) if token_text else False

    def next_word(self, prefix_ids: list[int], num_beams: int = 5, max_tokens: int = 5, beam_width: int = 5):
        """
        给定前缀 prefix_ids，生成下一个 word-level 候选词以及其概率。
        一个 word 可能由多个 token 组成，若下一个生成的 token 包含词边界，则判定前面的 token 组成完整 word。
        :param prefix_ids: 输入的 prefix token ids
        :param num_beams: 返回的候选词数量
        :param max_tokens: 单个词的最大 token 数量
        :param beam_width: 每次扩展时考虑的 top-k 候选
        :return: 排序后的 [(word_text, prob), ...] 列表
        """
        complete_list: list[tuple[str, float]] = []  # 存储所有完成的词文本和概率
        todo_list: list[list[Logprob]] = []  # 存储所有待完成的序列，每个序列存储一系列 Logprob

        # 第一次 beam search
        inputs = [TokensPrompt(prompt_token_ids=prefix_ids)]
        beam_params = BeamSearchParams(beam_width=beam_width, max_tokens=1)
        sequences = self.model.beam_search(inputs, beam_params)[0].sequences

        # 处理第一次的结果，全部加入 todo_list（因为要从第二个词才开始判断是否包含边界）
        for sequence in sequences:
            # 只生成一个词因此不用对 sequence.logprobs 循环
            token_dict = sequence.logprobs[0]
            best_key = sequence.tokens[-1]
            token_dict[best_key].rank = best_key  # 原本的 rank 信息没用了，正好用来存 token_id
            best_token = token_dict[best_key]
            todo_list.append([best_token])

        # 后续 beam search 条件是 todo_list 不为空，且分支中的 token 数量不超过限制
        while todo_list and len(todo_list[0]) < max_tokens:
            # 如果当前完成列表中的最小概率大于 todo_list 中的最大分支概率，则停止
            if complete_list and (min(item[1] for item in complete_list) >
                    max(sum(token.logprob for token in item) for item in todo_list)):
                break
            # 对所有的 todo_list 生成 inputs 并进行一个 token 的 beam search
            inputs = [TokensPrompt(prompt_token_ids=prefix_ids + [token.rank for token in item])
                      for item in todo_list]
            beam_params = BeamSearchParams(beam_width=beam_width, max_tokens=1)
            outputs = self.model.beam_search(inputs, beam_params)
            new_todo_list = []  # 新的 todo_list，接受下一次的待办项目
            for i, output in enumerate(outputs):  # 对每个待办序列的输出循环
                boundary_list: list[Logprob] = []  # 存储生成了词边界的 token，用于计算概率和
                for sequence in output.sequences:  # 对每个 beam 生成的新序列循环
                    # 只生成一个词因此不用对 sequence.logprobs 循环
                    token_dict = sequence.logprobs[0]
                    best_key = sequence.tokens[-1]
                    token_dict[best_key].rank = best_key  # 原本的 rank 信息没用了，正好用来存 token_id
                    best_token = token_dict[best_key]
                    # 判断 token 是否是词边界
                    if self._is_word_boundary(best_token.decoded_token):
                        # 是词边界则加入边界列表
                        boundary_list.append(best_token)
                    else:  # 不是词边界则拼接原来的序列，再加入 todo_list 准备下一次的 beam
                        new_todo_list.append(todo_list[i] + [best_token])
                if boundary_list:  # 如果有词产生了词边界，那么将前面的完整词加入 complete_list
                    word_text = ''.join(token.decoded_token for token in todo_list[i])
                    word_log_prob = (torch.logsumexp(torch.tensor([token.logprob for token in boundary_list]), dim=0) +
                                     sum(token.logprob for token in todo_list[i])).item()
                    complete_list.append((word_text, word_log_prob))
            todo_list = new_todo_list  # 更新 todo_list

        # 如果 todo_list 中还有序列，则直接合并进完成列表
        for item in todo_list:
            word_text = ''.join(token.decoded_token for token in item)
            word_log_prob = sum(token.logprob for token in item)
            complete_list.append((word_text, word_log_prob))

        # 对最终的 complete_list 进行排序，选出概率最大的 num_beams 个候选并转为普通概率
        top_k_elements = heapq.nlargest(num_beams, complete_list, key=lambda x: x[1])
        result = [(word, math.exp(log_p)) for word, log_p in top_k_elements]
        return result
