"""SQL repositories.

Repositories own SQL. They do NOT raise HTTP errors, invalidate caches, or
publish events. Callers receive domain models, not ORM rows.
"""
