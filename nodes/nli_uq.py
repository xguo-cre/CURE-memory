import torch


class NLITasklUQ:
    def __init__(self, tokenizer, model, batch_size: int = 100, ratio: float = 0.2):
        self.tokenizer = tokenizer
        self.model = model
        self.batch_size = batch_size
        self.ratio = ratio

    @torch.inference_mode()
    def nli_pred(self, premise: list[str], hypothesis: list[str]):
        """
        调用 NLI 模型预测语义类别
        :param premise: 前提
        :param hypothesis: 假设
        :return: 语义类别 contradict neutral entail
        """
        inputs = self.tokenizer(premise, hypothesis, return_tensors='pt', padding=True,
                           truncation=True, max_length=512).to(self.model.device)
        logits = self.model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)
        indices = probs.argmax(dim=-1).tolist()
        cls = ['contradict', 'neutral', 'entail']
        return [cls[idx] for idx in indices]

    @staticmethod
    def get_unreliable(conflict_pairs: list, total_claims: int, ratio: float) -> set[int]:
        """
        通过迭代剔除法获取不可靠索引，避免一个极度错误的声明把其他正常的声明带成了不可靠
        :param conflict_pairs: 所有的矛盾对列表
        :param total_claims: 原子声明的总数
        :param ratio: 控制最小剔除门槛的比例，矛盾次数低于原子声明的总数乘以比例则停止剔除
        """
        if not conflict_pairs:
            return set()

        threshold = total_claims * ratio
        unreliable_ids = set()
        while True:
            # 1. 字典统计当前剩余矛盾对中，每个索引出现的次数
            counts = {}
            for a, b in conflict_pairs:
                counts[a] = counts.get(a, 0) + 1
                counts[b] = counts.get(b, 0) + 1
            if not counts:
                break  # 如果字典没有统计到任何矛盾则停止

            # 2. 找到当前矛盾次数最多的索引
            top_idx = max(counts, key=counts.get)
            max_count = counts[top_idx]

            # 3. 如果当前最高矛盾次数低于阈值，则停止
            if max_count < threshold:
                break

            # 4. 将当前矛盾次数最多的索引标记为不可靠
            unreliable_ids.add(top_idx)

            # 5. 从矛盾对列表中删除所有包含该索引的对
            conflict_pairs = [pair for pair in conflict_pairs if top_idx not in pair]
        return unreliable_ids

    def run(self, atomic_claims: list[dict], batch_size: int | None = None,
            ratio: float | None = None) -> set[int]:
        """基于 NLI 模型交叉判定所有原子声明的关系，记录产生矛盾的双方原子声明，将矛盾次数多的原子声明标记为不可靠"""
        if batch_size is None:
            batch_size = self.batch_size
        if ratio is None:
            ratio = self.ratio
        atomic_claims_text = [claim['claim'].replace('`', '') for claim in atomic_claims]

        # 预生成所有需要对比的索引组合
        all_indices = []
        for i in range(len(atomic_claims)):
            for j in range(i):
                all_indices.append([i, j])

        # 记录所有被判定为矛盾的对
        conflict_pairs = []

        # 分批次处理
        for i in range(0, len(all_indices), batch_size):
            # 获取当前批次数据
            batch_indices = all_indices[i: i + batch_size]
            batch_premise = [atomic_claims_text[pair[0]] for pair in batch_indices]
            batch_hypothesis = [atomic_claims_text[pair[1]] for pair in batch_indices]

            # 调用模型进行预测
            batch_cls = self.nli_pred(batch_premise, batch_hypothesis)

            # 检查结果并记录矛盾项
            for idx, result in enumerate(batch_cls):
                if result == 'contradict':
                    conflict_pairs.append(batch_indices[idx])

        # 使用迭代剔除法，找到一个最不可靠的随后剔除其影响，直到矛盾数最大不超过原子声明总数的一定比例
        unreliable_claim_ids = self.get_unreliable(conflict_pairs, len(atomic_claims), ratio)
        return unreliable_claim_ids
