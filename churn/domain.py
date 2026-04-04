"""
Pydantic domain models.

UserEvent is the event-driven entry point — the inference pipeline accepts this
directly from the message broker. ChurnPrediction is what gets published back.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ChurnLabel(str, Enum):
    NOT_CHURNED = "not_churned"
    VOL_CHURN = "vol_churn"
    INVOL_CHURN = "invol_churn"

    # Column index in the classifier's predict_proba output
    @property
    def index(self) -> int:
        return [ChurnLabel.NOT_CHURNED, ChurnLabel.VOL_CHURN, ChurnLabel.INVOL_CHURN].index(self)


# ---------------------------------------------------------------------------
# Input models (UserEvent and its nested types)
# ---------------------------------------------------------------------------

class UserProperties(BaseModel):
    subscription_start_date: str | None = None
    subscription_plan: str | None = None
    country_code: str | None = None


class UserQuiz(BaseModel):
    source: str | None = None
    flow_type: str | None = None
    team_size: str | None = None
    experience: str | None = None
    usage_plan: str | None = None
    frustration: str | None = None
    first_feature: str | None = None
    role: str | None = None


class Purchase(BaseModel):
    transaction_id: str
    purchase_time: str
    purchase_type: str
    purchase_amount_dollars: float | None = None


class TransactionAttempt(BaseModel):
    transaction_id: str
    transaction_time: str
    amount_in_usd: float | None = None
    billing_address_country: str | None = None
    card_brand: str | None = None
    card_country: str | None = None
    card_funding: str | None = None
    cvc_check: str | None = None
    digital_wallet: str | None = None
    is_3d_secure: bool = False
    is_3d_secure_authenticated: bool = False
    payment_method_type: str | None = None
    bank_country: str | None = None
    is_prepaid: bool = False
    is_virtual: bool = False
    is_business: bool = False
    failure_code: str | None = None


class Generation(BaseModel):
    generation_id: str
    created_at: str
    completed_at: str | None = None
    failed_at: str | None = None
    status: str | None = None
    credit_cost: float | None = None
    generation_type: str | None = None
    resolution: str | None = None
    aspect_ratio: str | None = None
    duration: str | None = None


class UserEvent(BaseModel):
    """Single-user event received from the message broker."""
    user_id: str
    properties: UserProperties = Field(default_factory=UserProperties)
    quiz: UserQuiz | None = None
    purchases: list[Purchase] = Field(default_factory=list)
    transactions: list[TransactionAttempt] = Field(default_factory=list)
    generations: list[Generation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Output models
# ---------------------------------------------------------------------------

class ClusterProfile(BaseModel):
    cluster_id: int
    name: str
    size: int
    churn_rate: float
    dominant_churn_type: ChurnLabel
    top_features: dict[str, float]       # feature_name → mean value
    description: str
    recommended_action: str


class ChurnPrediction(BaseModel):
    user_id: str
    churn_probability: float
    predicted_label: ChurnLabel
    label_probabilities: dict[ChurnLabel, float]
    cluster_id: int
    cluster_name: str
    cluster_description: str
    recommended_action: str
    embedding: list[float]               # VAE μ vector, for debugging / downstream use
    predicted_at: datetime = Field(default_factory=datetime.utcnow)
