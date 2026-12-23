"""
The application's core package (DFX-133, DFX-17).

Backend code moves here over time: `core.tools` (the tool registry, DFX-75)
first, the rest with DFX-17. Rule for everything under `core/`: importing a
module has no side effects: no network or database connections, no model
clients, no threads, no reading .env. Create those when they are first used.
"""
