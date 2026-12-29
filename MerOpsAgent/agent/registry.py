"""Registry assembly: the agent's full tool catalog."""

from __future__ import annotations

from .actions.calendar import register_calendar_tools
from .actions.catalog import register_catalog_tools
from .actions.customers import register_customer_tools
from .actions.gmail import register_gmail_tools
from .builtin_tools import register_builtin_tools
from .clients import Clients, build_clients
from .config import SETTINGS, Settings
from .customers import CustomerStore
from .tools import ToolRegistry


def build_registry(
    settings: Settings | None = None,
    clients: Clients | None = None,
    customers: CustomerStore | None = None,
) -> ToolRegistry:
    """Build the registry the model sees."""
    settings = settings or SETTINGS
    clients = clients or build_clients(settings)
    customers = customers or CustomerStore(settings.db_path)

    registry = ToolRegistry()
    register_builtin_tools(registry, settings)
    register_catalog_tools(registry, clients, settings)
    register_calendar_tools(registry, clients, settings, customers)
    register_gmail_tools(registry, clients, settings)
    register_customer_tools(registry, customers)
    return registry
