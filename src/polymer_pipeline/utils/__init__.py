"""Cross-cutting utilities: seeding, logging, and artifact/config I/O.

Transformation logic stays pure and testable; file/network I/O is isolated here and in
the entry points (ENGINEERING_STANDARDS.md §6).
"""
