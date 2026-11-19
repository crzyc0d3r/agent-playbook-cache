"""The live system of record and the tools an agent can call against it.

Nothing here knows about language models. ``OrderStore`` is the mutable
"world" (order and refund state changes between questions), and ``Tools``
is the small, typed surface the agents are allowed to use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Order:
    order_id: str
    customer: str
    item: str
    amount: float
    refund_status: str  # none | requested | processing | refunded | rejected
    refund_eta_days: int = 0


@dataclass
class OrderStore:
    orders: dict[str, Order] = field(default_factory=dict)

    @classmethod
    def demo(cls) -> "OrderStore":
        store = cls()
        store.orders["1001"] = Order("1001", "Dana", "Noise-cancelling headphones", 199.0, "processing", 3)
        store.orders["1002"] = Order("1002", "Dana", "USB-C hub", 49.0, "none")
        store.orders["2001"] = Order("2001", "Lee", "Mechanical keyboard", 129.0, "refunded")
        return store

    def set_refund_status(self, order_id: str, status: str, eta_days: int = 0) -> None:
        self.orders[order_id].refund_status = status
        self.orders[order_id].refund_eta_days = eta_days


class Tools:
    """Tool registry. Every call is logged so a run can show what touched live data."""

    def __init__(self, store: OrderStore):
        self.store = store
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._registry: dict[str, Callable[..., dict[str, Any]]] = {
            "lookup_order": self.lookup_order,
            "get_refund_status": self.get_refund_status,
        }

    @property
    def names(self) -> list[str]:
        return sorted(self._registry)

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name not in self._registry:
            raise KeyError(f"unknown tool {name!r}")
        self.calls.append((name, dict(kwargs)))
        return self._registry[name](**kwargs)

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        o = self.store.orders.get(order_id)
        if o is None:
            return {"found": False, "order_id": order_id}
        return {"found": True, "order_id": o.order_id, "customer": o.customer, "item": o.item, "amount": o.amount}

    def get_refund_status(self, order_id: str) -> dict[str, Any]:
        o = self.store.orders.get(order_id)
        if o is None:
            return {"found": False, "order_id": order_id}
        return {"found": True, "order_id": o.order_id, "refund_status": o.refund_status, "eta_days": o.refund_eta_days}
