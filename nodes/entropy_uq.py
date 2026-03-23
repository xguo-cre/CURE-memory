import re
import torch


class EntropyUQ:
    def __init__(self, k: int = 5, z_threshold: float = 1.5):
        self.k = k
        self.z_threshold = z_threshold
        self.word_boundary_pattern = re.compile(r'[\s.,;:!?)\]}]')

    def top_k_entropy(self, log_probs: torch.Tensor) -> torch.Tensor:
        """计算 Top-k 重新归一化概率分布的熵 H = -sum(p * log_p)"""
        # 对 log_probs 再次执行 log_softmax，这在数学上等同于重新归一化
        norm_log_probs = torch.nn.functional.log_softmax(log_probs[..., :self.k], dim=-1)
        probs = torch.exp(norm_log_probs)
        return -torch.sum(probs * norm_log_probs, dim=-1)

    @staticmethod
    def z_score(x: torch.Tensor) -> torch.Tensor:
        """Z = (x - mean) / std"""
        mean, std = torch.std_mean(x)
        return (x - mean) / (std + 1e-9)

    def reconstruct_full_word(self, token_dicts: list[dict], pos: int) -> str:
        """给定一个起始索引，向前和向后探测，拼凑出完整的单词"""
        # 向前找到当前单词的起始点
        start = pos
        while start > 0:
            # 如果当前位置已经是词首，则停止，否则，继续向前
            if self.word_boundary_pattern.search(token_dicts[start]['text']):
                break
            start -= 1
        # 向后合并后续所有非词首的子词
        end = pos
        while end + 1 < len(token_dicts):
            # 如果下一个 token 是新的词首，则停止，否则，继续向后
            if self.word_boundary_pattern.search(token_dicts[end + 1]['text']):
                break
            end += 1
        # 拼凑字符串得到完整单词
        full_word = ''.join([token_dicts[i]['text'] for i in range(start, end + 1)])
        return full_word.strip().lower()

    def run(self, token_dicts: list[dict], sentences: list[list[dict]], atomic_claims: list[dict]) -> set[int]:
        """
        计算所有 token 香农熵的 z-score，找出高熵 token，将相关原子声明标记为不可靠
        :param token_dicts: LRM 输出的 token 的信息字典列表
        :param sentences: 按句子划分的 token 的信息字典列表
        :param atomic_claims: 提取的原子事实信息字典列表
        :return: 不可靠原子声明的 id 集合
        """
        # 1. 计算所有 token 的香农熵的 z-score
        all_log_probs = torch.stack([d['log_probs'] for d in token_dicts])
        all_entropies = self.top_k_entropy(all_log_probs)
        z_scores = self.z_score(all_entropies)

        # 2. 找出所有 z-score 超过设定阈值的 token 作为不确定 token
        uncertain_tokens_pos = [i for i, z in enumerate(z_scores) if z > self.z_threshold]

        # 3. 将不确定 token 映射到到对应原子事实
        unreliable_claim_ids = set()
        for p in uncertain_tokens_pos:
            # 将不确定 token 映射到其所属的句子（可能同属两个句子），以便后续要求句子相同
            map_sentence_ids = [i for i, s in enumerate(sentences) if token_dicts[p] in s]
            # 拼凑原始 word，以便后续要求 word 相同
            word = self.reconstruct_full_word(token_dicts, p)  # word 已经 .strip().lower()
            for i, claim in enumerate(atomic_claims):
                # 要求 claim 和 uncertain_token 的所属句子相同
                if int(claim['sentence']) in map_sentence_ids:
                    span_words = claim['span'].split()  # span 已经 .strip().lower()
                    # 要求 word 相同，以防止 app 和 apple 相同的问题
                    if word in span_words:
                        unreliable_claim_ids.add(i)
        return unreliable_claim_ids
