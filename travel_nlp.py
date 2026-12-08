"""Local NLP engine. No remote inference or credentials required."""
import gc
import re
import threading
from collections import defaultdict

MODELS = {
    'sentiment': ('text-classification', 'lxyuan/distilbert-base-multilingual-cased-sentiments-student'),
    'zero_shot': ('zero-shot-classification', 'MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli'),
    'ner': ('token-classification', 'Davlan/distilbert-base-multilingual-cased-ner-hrl'),
}
ASPECTS = {
    'price': ['price', 'prices', 'cost', 'expensive', 'cheap', 'affordable', 'giá', 'đắt', 'rẻ', 'chi phí'],
    'service': ['service', 'staff', 'reception', 'employee', 'dịch vụ', 'nhân viên', 'lễ tân'],
    'rooms': ['room', 'rooms', 'bed', 'bathroom', 'phòng', 'giường'],
    'food': ['food', 'breakfast', 'meal', 'restaurant', 'đồ ăn', 'bữa sáng', 'món ăn', 'nhà hàng'],
    'transportation': ['bus', 'train', 'taxi', 'transport', 'flight', 'xe buýt', 'tàu', 'di chuyển', 'chuyến bay'],
    'location': ['location', 'beach', 'city center', 'vị trí', 'bãi biển', 'trung tâm'],
}
INTENTS = ['find a hotel', 'book a tour', 'ask for directions', 'find a restaurant', 'find transportation', 'make another request']
TOPICS = ['price', 'service', 'rooms and accommodation', 'food', 'transportation', 'location and attractions']
TIME = re.compile(r'\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?:\s*[ap]m)?|\d{1,2}\s*[ap]m|\d{1,2}\s*(?:giờ|h)(?:\s*\d{1,2})?|(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|tomorrow|today|next week|ngày mai|hôm nay|tuần sau|thứ\s+[2-7]|chủ nhật|ngày\s+\d{1,2}\s+tháng\s+\d{1,2})\b', re.I)
BUDGET = re.compile(r'(?:\$\s*\d+(?:[,.]\d+)*|\b\d+(?:[,.]\d+)*\s*(?:USD|VND|VNĐ|đồng|triệu|nghìn|k)\b)', re.I)
MAX_CHARS = 1200

def validate(text):
    text = text.strip()
    if not text:
        raise ValueError('Vui lòng nhập văn bản.')
    if len(text) > MAX_CHARS:
        raise ValueError(f'Văn bản tối đa {MAX_CHARS} ký tự.')
    return text


def split_clauses(text):
    return [p.strip() for p in re.split(r'[.!?;\n]+|,\s*|\b(?:but|however|although|nhưng|tuy nhiên|còn)\b', text, flags=re.I) if p.strip()]


def aspect_matches(text):
    lower = text.casefold()
    return [a for a, keys in ASPECTS.items() if any(re.search(r'(?<!\w)'+re.escape(k)+r'(?!\w)', lower) for k in keys)]


def rule_entities(text):
    rows = []
    for label, pattern in [('TIME', TIME), ('BUDGET', BUDGET)]:
        for m in pattern.finditer(text):
            rows.append({'text': m.group(), 'type': label, 'start': m.start(), 'end': m.end(), 'score': None, 'source': 'rule'})
    return rows


class LocalModels:
    """Keep one loaded pipeline at a time; serialize model calls across sessions."""
    def __init__(self):
        self._key = None
        self._pipe = None
        self._lock = threading.RLock()

    def _load(self, key):
        if key != self._key:
            self._pipe = None
            self._key = None
            gc.collect()
            import torch
            from transformers import pipeline
            torch.set_num_threads(min(2, torch.get_num_threads()))
            task, model = MODELS[key]
            opts = {'aggregation_strategy': 'simple'} if key == 'ner' else {}
            self._pipe = pipeline(task, model=model, device=-1, framework='pt',
                                  model_kwargs={'use_safetensors': True}, **opts)
            self._key = key
        return self._pipe

    def run(self, key, text, **kwargs):
        with self._lock:
            return self._load(key)(text, **kwargs)

    def release(self):
        with self._lock:
            self._pipe = None
            self._key = None
            gc.collect()


def sentiment(text, models):
    text = validate(text)
    rows = models.run('sentiment', text, top_k=None, truncation=True)
    scores = {r['label'].lower(): float(r['score']) for r in rows}
    label = max(scores, key=scores.get)
    return {'label': label, 'score': scores[label], 'scores': scores}


def aspect_sentiment(text, models):
    """Explicit aspect keywords + clause-level model, not a fine-tuned ABSA model."""
    text = validate(text)
    grouped = defaultdict(list)
    for clause in split_clauses(text):
        aspects = aspect_matches(clause)
        if aspects:
            pred = sentiment(clause, models)
            for a in aspects:
                grouped[a].append({'evidence': clause, 'label': pred['label'], 'score': pred['score']})
    result = []
    for aspect, evidence in grouped.items():
        labels = {r['label'] for r in evidence}
        label = 'mixed' if {'positive', 'negative'} <= labels else max(evidence, key=lambda r:r['score'])['label']
        result.append({'aspect': aspect, 'sentiment': label, 'evidence': evidence})
    return result


def classify_intent(text, models):
    text = validate(text)
    out = models.run('zero_shot', text, candidate_labels=INTENTS,
                     hypothesis_template='The user wants to {}.', multi_label=False)
    ranked = [{'label': l, 'score': float(s)} for l,s in zip(out['labels'], out['scores'])]
    best = ranked[0]
    return {'label': best['label'], 'score': best['score'], 'uncertain': best['score'] < 0.45, 'ranking': ranked}


def detect_topics(text, models, threshold=0.50):
    text = validate(text)
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1.')
    out = models.run('zero_shot', text, candidate_labels=TOPICS,
                     hypothesis_template='This review discusses {}.', multi_label=True)
    scores = [{'topic': l, 'score': float(s)} for l,s in zip(out['labels'], out['scores'])]
    return {'topics': [r for r in scores if r['score'] >= threshold], 'all_scores': scores, 'threshold': threshold}


def extract_entities(text, models):
    text = validate(text)
    raw = models.run('ner', text)
    result = rule_entities(text)
    for r in raw:
        start, end = int(r['start']), int(r['end'])
        if any(start < x['end'] and end > x['start'] for x in result if x['source']=='rule'):
            continue
        result.append({'text': text[start:end], 'type': r['entity_group'], 'start':start, 'end':end,
                       'score': float(r['score']), 'source':'model'})
    return sorted(result, key=lambda r: (r['start'], r['end']))


def analyze_review(text, models, threshold=0.5):
    return {'sentiment': sentiment(text, models), 'aspects': aspect_sentiment(text, models),
            'topics': detect_topics(text, models, threshold)}


def analyze_request(text, models):
    return {'intent': classify_intent(text, models), 'entities': extract_entities(text, models)}
