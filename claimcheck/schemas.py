"""Data models for a hospital bill.

The same models are used for:
  * ground truth written by the synthetic generator, and
  * the LLM extraction output (Weekend 2), validated with Pydantic.
Keeping one schema for both makes evaluation a field-by-field comparison.
"""
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class ItemCategory(str, Enum):
    ROOM = "room"
    ICU = "icu"            # ICU / ICCU bed charges (own daily limit in the policy)
    NURSING = "nursing"
    DOCTOR = "doctor"
    INVESTIGATION = "investigation"
    PHARMACY = "pharmacy"
    CONSUMABLE = "consumable"
    PROCEDURE = "procedure"
    MISC = "misc"


class PayableStatus(str, Enum):
    PAYABLE = "payable"
    NON_PAYABLE = "non_payable"            # on the reference non-payable list
    SUBJECT_TO_LIMIT = "subject_to_limit"  # e.g. room rent (capped by policy)


class LineItem(BaseModel):
    description: str = Field(min_length=1)
    category: ItemCategory
    quantity: float = Field(gt=0)
    rate: float = Field(ge=0)
    amount: float = Field(ge=0)
    # Ground truth only; the extractor does not need to predict this.
    payable_status: PayableStatus | None = None
    reference_item: str | None = None  # canonical name on the reference list, if any

    @model_validator(mode="after")
    def amount_matches(self):
        if abs(self.quantity * self.rate - self.amount) > 1.0:
            raise ValueError(f"amount {self.amount} != quantity x rate for '{self.description}'")
        return self


class Bill(BaseModel):
    bill_number: str
    hospital_name: str
    patient_name: str
    admission_date: date
    discharge_date: date
    room_type: str
    room_rent_per_day: float = Field(gt=0)
    line_items: list[LineItem] = Field(min_length=1)
    gross_total: float
    discount: float = 0.0
    net_payable: float

    @model_validator(mode="after")
    def totals_match(self):
        if self.discharge_date < self.admission_date:
            raise ValueError("discharge before admission")
        items_total = round(sum(i.amount for i in self.line_items), 2)
        if abs(items_total - self.gross_total) > 1.0:
            raise ValueError(f"gross_total {self.gross_total} != sum of items {items_total}")
        if abs(self.gross_total - self.discount - self.net_payable) > 1.0:
            raise ValueError("net_payable != gross_total - discount")
        return self

    @property
    def length_of_stay(self) -> int:
        return max((self.discharge_date - self.admission_date).days, 1)
