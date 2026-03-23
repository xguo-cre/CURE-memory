import bisect
import string
import torch
import nltk


class CCPAnalyzer:
    """Implements Claim-Conditioned Probability (CCP) analysis."""
    def __init__(self, tokenizer, model, beam_engine, ccp_threshold: float = 0.8):
        self.tokenizer = tokenizer
        self.model = model
        self.beam_engine = beam_engine
        self.ccp_threshold = ccp_threshold
        self.stop_words = set(nltk.corpus.stopwords.words('english'))

    def split_content_words(self, text: str) -> list[str]:
        """将输入的文本切分为独立的单词，去除标点符号和停止词，不改变单词原本大小写"""
        words = text.split()  # 用空格分割单词
        words = [w.strip(string.punctuation) for w in words]  # 去除单词首位标点符号
        words = [w for w in words if w not in self.stop_words]  # 去除停止词
        return words

    @staticmethod
    def words2tokens(words: list[str], sentence: list[dict]) -> list[int]:
        """
        将 nltk 提取的 words 映射到对应 token 在完整输出中的序号，以便确定 prefix_ids。
        若单个 word 对应多个 tokens，则返回第一个 token 的序号。
        :return: 返回一个和 words 同序的列表 [token_pos, ...]
        """
        # 拼接句子，同时记录每个 token 在字符串中的起始位置
        tokens_pos = []
        sentence_text = ''
        for token in sentence:
            pos = len(sentence_text)
            sentence_text += token['text']
            tokens_pos.append(pos)

        # 查找 word 在 sentence_text 中的位置，为避免重复词，找到就在句子文中抹除
        words_pos = []
        for word in words:
            start = sentence_text.find(word)
            end = start + len(word)
            sentence_text = sentence_text[:start] + ' '*len(word) + sentence_text[end:]  # 抹除
            words_pos.append(start)

        # 使用 bisect.bisect_left 找到 word_pos 应在有序数组 tokens_pos 中插入的位置
        words_map_tokens = []
        for word_pos in words_pos:
            if word_pos in tokens_pos:  # 如果 word_pos 恰好和 tokens_pos 中的某个元素相同，那么当前找到的位置就是对应的 token_pos
                token = sentence[bisect.bisect_left(tokens_pos, word_pos)]
            else:  # 如果 word_pos 不和 tokens_pos 的任意一个元素相同，那么当前找到的位置的前一个位置才是对应的 token_pos
                token = sentence[bisect.bisect_left(tokens_pos, word_pos) - 1]
            words_map_tokens.append(token['pos'])
        return words_map_tokens

    @torch.inference_mode()
    def nli_pred(self, premise: str, hypothesis: str):
        """
        调用 NLI 模型预测语义类别
        :param premise: 前提
        :param hypothesis: 假设
        :return: 语义类别 contradict neutral entail
        """
        inputs = self.tokenizer(premise, hypothesis, return_tensors='pt',
                                truncation=True, max_length=512).to(self.model.device)
        logits = self.model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)
        cls = ['contradict', 'neutral', 'entail']
        return cls[probs.argmax(dim=-1).item()]

    def sentence_claim_ccp(self, sentence: list[dict], input_ids: list[int], output_ids: list[int],
                           claim_id_map: dict[int, int], sentence_claims: list[str], sentence_spans: list[str],
                           ) -> dict[int, float]:
        """
        计算一个句子中对应的 claims 的 CCP
        :param sentence: 本句的 token_dicts
        :param input_ids: LRM 输入的 ids
        :param output_ids: LRM 输出的 ids
        :param claim_id_map: id 映射字典，sentence_claim_id -> original_claim_id
        :param sentence_claims: 本句对应的所有 claims 的文本
        :param sentence_spans: 本句对应的所有 spans 的文本，和 claims 顺序对应
        :return: 存储本句对应的所有 claim 的 CCP 的字典，键为 original_claim_id 值为 ccp
        """
        # 切分句子文本得到实意单词列表 content_words
        sentence_text = ''.join(token['text'] for token in sentence).strip()
        content_words: list[str] = self.split_content_words(sentence_text)

        # 将单词映射到 claims，得到 content_words 同序的 [[(claim_id, span_pos), ...], ...]，一个词可能对应多个 claim
        # 这里要将条件改为单词一致，而不能简单的用 in 判断
        words_map_claims: list[list[tuple[int, int]]] = [[
            (i, span.find(w.lower())) for i, span in enumerate(sentence_spans)
            if w.lower() in self.split_content_words(span)] for w in content_words]

        # 将单词映射到 tokens，得到 content_words 同序的 [token_pos, ...]，对应多个 tokens 时只记首个 token 的序号
        words_map_tokens: list[int] = self.words2tokens(content_words, sentence)

        # Beam search 候选词，得到 content_words 同序的 [[(alt_word, prob), ...], ...]
        alternative_words: list[list[tuple[str, float]]] = []
        for word_id, word in enumerate(content_words):
            if words_map_claims[word_id]:  # 检查该 word 是否有对应的 claims
                prefix_ids = input_ids + output_ids[:words_map_tokens[word_id]]
                alternative_words.append(self.beam_engine.next_word(prefix_ids))
            else:  # 没有对应 claims 时返回空列表占位，保证 content_words 和 alternative_words 同序
                alternative_words.append([])

        # 计算 word-level CCP，一个 word 可能对应多个 claim，依次计算每个 word 对应的每个 claim 的 CCP
        words_claims_ccp = []
        for word_id, word in enumerate(content_words):
            for claim_id, span_pos in words_map_claims[word_id]:
                claim_text = sentence_claims[claim_id]
                word_in_claim_pos = claim_text.find('`') + 1 + span_pos
                pre_text = claim_text[:word_in_claim_pos].replace('`', '')
                post_text = claim_text[word_in_claim_pos + len(word):].replace('`', '')
                original_claim = claim_text.replace('`', '')
                # 计算一组候选词的 CCP
                prob_meaning = 0.0  # 分子
                prob_claim_type = 1e-9  # 分母
                for alt_word, prob in alternative_words[word_id]:
                    alternative_claim = pre_text + alt_word + post_text
                    # 依据论文，这里的参数传递和一般的 nli 习惯是反着的
                    pred = self.nli_pred(premise=alternative_claim, hypothesis=original_claim)
                    if pred == 'entail':  # 属于同一 Claim Type，且语义相同
                        prob_meaning += prob
                        prob_claim_type += prob
                    elif pred == 'contradict':  # 属于同一 Claim Type，但语义不同
                        prob_claim_type += prob
                    # neutral: 属于不同 Claim Type，直接忽略
                words_claims_ccp.append({
                    'word_id': word_id,
                    'claim_id': claim_id,
                    'ccp': prob_meaning / prob_claim_type
                })

        # 聚合 word-level CCP 为 claim-level CCP
        sentence_claim_ccp: dict[int, float] = {}
        for sentence_claim_id in range(len(sentence_claims)):
            claim_ccp_list: list[float] = [item['ccp'] for item in words_claims_ccp
                                           if item['claim_id'] == sentence_claim_id]
            # 这里定义 claim-level CCP 为对应所有 word-level CCP 的最小值
            claim_ccp = min(claim_ccp_list) if claim_ccp_list else 1
            sentence_claim_ccp[claim_id_map[sentence_claim_id]] = claim_ccp
        return sentence_claim_ccp

    def run(self, sentences: list[list[dict]], atomic_claims: list[dict],
            input_ids: list[int], output_ids: list[int]) -> set[int]:
        """
        计算原句中所有包含在原子声明中的 word 的 CCP 指标，取最小值聚合为原子声明的 CCP 指标，将低指标原子声明标记为不可靠
        :param sentences: 按句子划分的 token 的信息字典列表
        :param atomic_claims: 提取的原子事实信息字典列表
        :param input_ids: LRM 输入的 ids
        :param output_ids: LRM 输出的 ids
        :return: 不可靠原子声明的 id 集合
        """
        unreliable_claim_ids = set()

        # 计算每个句子对应的 atomic_claims 的 CCP
        all_claim_ccp: dict[int, float] = {}  # 用于存储所有 claim 对应的 CCP，键为 original_claim_id 值为 ccp
        for sentence_id, sentence in enumerate(sentences):
            # 筛选句子相应的 atomic_claims，并提取其中的 fact 和 span 文本
            claim_id_map: dict[int, int] = {}  # sentence_claim_id -> original_claim_id
            sentence_claims: list[str] = []
            sentence_spans: list[str] = []
            sentence_claim_id = 0
            for original_claim_id, claim in enumerate(atomic_claims):
                if int(claim['sentence']) == sentence_id:
                    claim_id_map[sentence_claim_id] = original_claim_id
                    sentence_claims.append(claim['claim'])
                    sentence_spans.append(claim['span'])
                    sentence_claim_id += 1
            if sentence_claim_id:  # 判断该句子是否有对应的 claim
                all_claim_ccp.update(self.sentence_claim_ccp(sentence, input_ids, output_ids,
                                                             claim_id_map, sentence_claims, sentence_spans))

        # 标记不可靠的 atomic_claims
        for k, v in all_claim_ccp.items():
            if v < self.ccp_threshold:
                unreliable_claim_ids.add(k)
        return unreliable_claim_ids
