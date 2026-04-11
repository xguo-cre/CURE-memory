from nltk.tokenize import sent_tokenize


def sentence_parse(token_dicts: list[dict]) -> list[list[dict]]:
    """先使用 sent_tokenize 进行较为稳健的句子拆分，随后根据句子文本匹配 token_dicts"""
    text_sentences = sent_tokenize(''.join([d['text'] for d in token_dicts]))
    p = 0
    sentences = []
    for sentence in text_sentences:
        current_tokens = []
        accumulated_text = ''
        # 如果累计文本还没有覆盖 sentence，就继续吞掉 token
        while sentence not in accumulated_text and p < len(token_dicts):
            current_tokens.append(token_dicts[p])
            accumulated_text += token_dicts[p]['text']
            p += 1
        sentences.append(current_tokens)
        # 如果累计文本末尾超出了 sentence，则需要把末尾的 token 也加入到下一个句子中（指针前移）
        if not accumulated_text.strip().endswith(sentence.strip()):
            p -= 1
    return sentences
