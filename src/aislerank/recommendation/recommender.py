"""A-05: personalized recommendations and cold start are learning tasks."""

from aislerank.schemas.retrieval import Candidate


class Recommender:
    def recommend(self, user_id: str, top_k: int = 10) -> list[Candidate]:
        """TODO: define interactions, splits, candidate scope, and cold-start behavior."""
        raise NotImplementedError("A-05: implement a recommendation baseline")
