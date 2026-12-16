"""Translate supported shopping terms and keep explicit constraints separate."""

import re
from dataclasses import dataclass

TERMS = {
    "耳麦": "headphones",
    "耳塞式耳机": "earbuds headphones",
    "头戴式": "over ear",
    "入耳式": "in ear",
    "主动降噪": "noise cancelling",
    "消噪": "noise cancelling",
    "录音": "recording",
    "直播": "streaming",
    "播客": "podcast",
    "初学者": "beginner",
    "新手": "beginner",
    "敏感肌": "sensitive skin",
    "保湿": "moisturizing",
    "无香": "fragrance free",
    "温和": "gentle",
    "干性皮肤": "dry skin",
    "油性皮肤": "oily skin",
    "咖啡过滤纸": "coffee filter paper",
    "手冲": "pour over",
    "意式咖啡机": "espresso coffee maker",
    "降噪耳机": "noise cancelling headphones",
    "伤口清洗剂": "wound wash",
    "吉他品丝": "guitar fretwire",
    "吉他支架": "guitar stand",
    "吉他拨片": "guitar picks",
    "吉他背带": "guitar strap",
    "吉他包": "guitar bag",
    "吉他配件": "guitar accessory",
    "麦克风配件": "microphone accessory",
    "咖啡滤纸": "coffee filter paper",
    "咖啡机滤纸": "coffee filter paper",
    "咖啡机配件": "coffee replacement",
    "咖啡滤芯": "coffee filter",
    "伤口清洁剂": "wound wash",
    "雅马哈": "yamaha",
    "芬达": "fender",
    "舒尔": "shure",
    "索尼": "sony",
    "飞利浦": "philips",
    "吉它弦": "guitar strings",
    "吉它支架": "guitar stand",
    "话筒支架": "microphone stand",
    "洁面奶": "cleanser",
    "咖啡壶": "coffee maker",
    "咖啡机过滤纸": "coffee filter paper",
    "吉他": "guitar",
    "吉它": "guitar",
    "冰箱滤芯": "refrigerator filter",
    "冰箱滤网": "refrigerator filter",
    "冰箱配件": "refrigerator parts",
    "洗衣机排水泵": "washer drain pump",
    "洗衣机配件": "washer parts",
    "烤箱配件": "oven parts",
    "烤箱加热管": "oven heating element",
    "烤箱架": "oven rack",
    "耳机支架": "headphone stand",
    "耳机收纳盒": "headphone case",
    "耳机配件": "headphone accessories",
    "麦克风架": "microphone stand",
    "麦克风支架": "microphone stand",
    "电吉它": "electric guitar",
    "麦克风线": "microphone cable",
    "木吉他": "acoustic guitar",
    "电吉他": "electric guitar",
    "琴弦": "strings",
    "吉他弦": "guitar strings",
    "麦克风": "microphone",
    "话筒": "microphone",
    "耳机": "headphones",
    "键盘": "keyboard",
    "音箱": "speaker",
    "支架": "stand",
    "音频线": "audio cable",
    "踏板": "pedal",
    "冰箱": "refrigerator",
    "冰柜": "freezer",
    "洗衣机": "washer",
    "烘干机": "dryer",
    "制冰机": "ice maker",
    "咖啡机": "coffee maker",
    "滤芯": "filter",
    "净水器": "water filter",
    "洗碗机": "dishwasher",
    "烤箱": "oven",
    "配件": "accessories",
    "假发": "wig",
    "洗面奶": "cleanser",
    "洁面乳": "cleanser",
    "化妆刷": "makeup brush",
    "口红": "lipstick",
    "洗发水": "shampoo",
    "护发素": "conditioner",
    "香水": "perfume",
    "黑色": "black",
    "白色": "white",
    "红色": "red",
    "便携": "portable",
    "无线": "wireless",
    "蓝牙": "bluetooth",
    "防水": "waterproof",
    "降噪": "noise cancelling",
    "不锈钢": "stainless steel",
    "可调节": "adjustable",
    "替换": "replacement",
}
PATTERN = re.compile("|".join(sorted(TERMS, key=len, reverse=True)))
ATTRS = {
    "wireless": r"wireless|bluetooth",
    "bluetooth": "bluetooth",
    "waterproof": "waterproof",
    "portable": "portable",
    "noise cancelling": r"noise cancel(?:l)?ing|active noise cancellation|anc",
    "black": "black",
    "white": "white",
    "red": "red",
    "stainless steel": "stainless steel",
    "adjustable": "adjustable",
}


@dataclass(frozen=True)
class Intent:
    query: str
    required: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()


def parse(text, multilingual=False):
    text = re.sub(r"\s+", " ", text.casefold().strip())
    text = re.sub(r"(必须(?:支持|是|有)?|不要|排除) +", r"\1", text)
    for word, attr in TERMS.items():
        if attr in ATTRS:
            text = re.sub(r"不要求(?:支持|是|有)?\s*" + word, " ", text)
    text = re.sub(r"\b(?:anc|noise cancel(?:l)?ation|noise canceling)\b", "noise cancelling", text)
    text = re.sub(r"\b(?:must not (?:support |have |be )?|without |excluding )", "exclude ", text)
    required = []
    excluded = []
    for word in sorted(TERMS, key=len, reverse=True):
        attr = TERMS[word]
        if attr not in ATTRS:
            continue
        for prefix, values in [(r"必须(?:支持|是|有)?", required), (r"排除|不要", excluded)]:
            pattern = f"(?:{prefix}){word}"
            if re.search(pattern, text):
                values.append(attr)
                text = re.sub(pattern, " ", text)
    for attr in ATTRS:
        for prefix, values in [
            (r"must (?:support |be |have )?", required),
            (r"exclude ", excluded),
        ]:
            pattern = rf"\b{prefix}{attr}\b"
            if re.search(pattern, text):
                values.append(attr)
                text = re.sub(pattern, " ", text)
    if re.search(r"必须|不要|排除|\b(must|without|exclude|excluding|do not)\b", text):
        raise ValueError("请分别填写商品名称和所需属性。")
    if re.search(r"\b(under|below|budget|less than)\s*[:$€£]?\s*\d|预算|元以内", text):
        raise ValueError("请在预算筛选中填写金额和币种。")
    original = text
    text = PATTERN.sub(lambda m: " " + TERMS[m[0]] + " ", text)
    text = re.sub(
        r"我想买|帮我找|推荐|一款|的|，|想要|请问|给我|一把|适合|用于|使用|想找|最好是|最好|一个|有没有|用来|优先|一台",
        " ",
        text,
    )
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text):
        if not multilingual:
            raise ValueError("请换个商品名称，或输入英文关键词。")
        text = original
    words = {
        "guiter": "guitar",
        "gitar": "guitar",
        "mic": "microphone",
        "microfone": "microphone",
        "fridge": "refrigerator",
        "headpones": "headphones",
        "headphons": "headphones",
        "shampo": "shampoo",
        "cofee": "coffee",
        "guitarr": "guitar",
    }
    query = " ".join(words.get(word, word) for word in text.split())
    if not query or set(required) & set(excluded):
        raise ValueError("请核对商品名称和属性条件。")
    return Intent(query, tuple(required), tuple(excluded))


def evidence(product, attribute):
    text = " ".join([product.title, *product.features, *product.description]).casefold()
    return text_evidence(text, attribute)


def text_evidence(text, attribute):
    term = r"\b(?:" + ATTRS[attribute] + r")\b"
    if re.search(r"\b(?:not|no|without|non|does not support)[ -]+(?:a |any )?" + term, text):
        return False
    return True if re.search(term, text) else None


def accepts(product, intent):
    return all(evidence(product, a) is True for a in intent.required) and all(
        evidence(product, a) is not True for a in intent.excluded
    )
