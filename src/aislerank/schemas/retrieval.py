"""Internal candidate shape; scores are not calibrated purchase probabilities."""

from aislerank.schemas.catalog import ContractModel, NonEmptyText


class Candidate(ContractModel):
    product_id: NonEmptyText
    score: float
