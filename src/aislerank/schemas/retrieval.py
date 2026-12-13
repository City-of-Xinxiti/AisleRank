"""Internal candidate shape; scores are not calibrated purchase probabilities."""

from pydantic import Field

from aislerank.schemas.catalog import ContractModel, NonEmptyText


class Candidate(ContractModel):
    product_id: NonEmptyText
    row_index: int = Field(
        ge=0, description="Index of the exact source record in the fitted catalog."
    )
    score: float
