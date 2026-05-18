"""Services own business logic, transactions, and tool orchestration.

A service is the only place where multiple repositories or external adapters
are combined. Routers depend on services; repositories never depend on them.
"""
