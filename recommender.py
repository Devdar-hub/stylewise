from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CATALOG_PATH = Path(__file__).parent / "data" / "fashion_catalog.csv"


@dataclass
class UserContext:
    text: str
    image_caption: str = ""
    image_tags: str = ""
    budget: int = 200
    occasion: str = "Any"
    season: str = "Any"
    sustainability_weight: float = 0.2

    @property
    def retrieval_query(self) -> str:
        parts = [self.text, self.image_caption, self.image_tags, self.occasion, self.season]
        return " ".join(part for part in parts if part and part.lower() != "any")


class FashionRecommender:
    def __init__(self, catalog_path: Path = CATALOG_PATH) -> None:
        self.catalog = pd.read_csv(catalog_path)
        self.catalog["search_text"] = self.catalog.apply(self._row_to_search_text, axis=1)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.catalog["search_text"])

    @staticmethod
    def _row_to_search_text(row: pd.Series) -> str:
        return " ".join(
            str(row[column])
            for column in [
                "name",
                "category",
                "gender",
                "occasion",
                "season",
                "color",
                "style",
                "description",
                "tags",
            ]
        )

    def recommend(self, context: UserContext, top_k: int = 5) -> list[dict]:
        query = context.retrieval_query.strip() or "versatile smart casual outfit"
        query_vector = self.vectorizer.transform([query])
        semantic_scores = cosine_similarity(query_vector, self.matrix).flatten()

        ranked = self.catalog.copy()
        ranked["semantic_score"] = semantic_scores
        ranked["budget_score"] = ranked["price_aud"].apply(lambda price: self._budget_score(price, context.budget))
        ranked["occasion_score"] = ranked["occasion"].apply(lambda value: self._field_score(value, context.occasion))
        ranked["season_score"] = ranked["season"].apply(lambda value: self._field_score(value, context.season))
        ranked["sustainability_norm"] = ranked["sustainability_score"] / 10

        ranked["final_score"] = (
            0.52 * ranked["semantic_score"]
            + 0.16 * ranked["budget_score"]
            + 0.12 * ranked["occasion_score"]
            + 0.10 * ranked["season_score"]
            + context.sustainability_weight * ranked["sustainability_norm"]
        )

        ranked = ranked.sort_values("final_score", ascending=False).head(top_k)
        return [self._format_result(row) for _, row in ranked.iterrows()]

    @staticmethod
    def _budget_score(price: float, budget: int) -> float:
        if price <= budget:
            return 1.0
        over_by = price - budget
        return max(0.0, 1.0 - over_by / max(budget, 1))

    @staticmethod
    def _field_score(value: str, desired: str) -> float:
        if not desired or desired.lower() == "any":
            return 0.5
        value_tokens = set(re.split(r"[\s,-]+", value.lower()))
        desired_tokens = set(re.split(r"[\s,-]+", desired.lower()))
        if value.lower() == desired.lower() or value.lower() == "all-season":
            return 1.0
        return 0.8 if value_tokens & desired_tokens else 0.0

    @staticmethod
    def _format_result(row: pd.Series) -> dict:
        confidence = float(np.clip(row["final_score"], 0, 1))
        return {
            "id": row["id"],
            "name": row["name"],
            "category": row["category"],
            "occasion": row["occasion"],
            "season": row["season"],
            "color": row["color"],
            "style": row["style"],
            "price_aud": int(row["price_aud"]),
            "sustainability_score": int(row["sustainability_score"]),
            "image_url": row["image_url"],
            "description": row["description"],
            "tags": row["tags"],
            "confidence": round(confidence, 3),
        }
