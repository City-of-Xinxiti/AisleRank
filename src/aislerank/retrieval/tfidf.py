"""A reproducible lexical baseline, independent of business filters and pagination."""

from collections.abc import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from aislerank.schemas.catalog import Product
from aislerank.schemas.retrieval import Candidate


class TfidfRetriever:
    def __init__(self) -> None:
        self._products: tuple[Product, ...] = ()
        self._matrix = None
        self._vectorizer = None
        self._fitted = False

    def fit(self, products: Sequence[Product]) -> None:
        """Index title, description and features; never merge source records."""
        self._products = tuple(products)
        self._matrix = None
        self._vectorizer = None
        self._fitted = True
        texts = []
        for product in products:
            title = "" if product.title.startswith("商品名称缺失") else product.title
            # A transparent starting hypothesis: repeat title once to boost title terms.
            # Prices and ratings stay out of lexical matching.
            texts.append(" ".join([title, title, *product.description, *product.features]))
        if not texts:
            return
        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",  # 使用NKFD标准化，去除重音符号
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w[\w-]*\b",
            sublinear_tf=True,
            stop_words="english",
        )
        if not any(vectorizer.build_analyzer()(text) for text in texts):
            return
        self._matrix = vectorizer.fit_transform(texts)
        self._vectorizer = vectorizer

    def search(self, query: str, top_k: int | None = 10) -> list[Candidate]:
        """Return positive cosine matches. None lets the service filter before truncating."""
        if not self._fitted:
            raise RuntimeError("fit() must be called before search()")
        if top_k is not None and (isinstance(top_k, bool) or top_k < 1):
            raise ValueError("top_k must be positive or None")
        if self._matrix is None or self._vectorizer is None or not query.strip():
            return []
        vector = self._vectorizer.transform([query])
        matches = (self._matrix @ vector.T).tocoo()
        rows = sorted(
            zip(matches.row, matches.data, strict=True), key=lambda pair: (-pair[1], pair[0])
        )
        return [
            Candidate(
                product_id=self._products[index].product_id,
                row_index=int(index),
                score=float(score),
            )
            for index, score in (rows if top_k is None else rows[:top_k])
            if score > 0
        ]
