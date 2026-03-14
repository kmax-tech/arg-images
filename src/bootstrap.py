# src/bootstrap.py

def load_all() -> None:
    """
    Import all packages that register plugins via side effects.

    This must be called once at application startup before
    accessing registries (models, parsers, prompts, etc.).
    """

    # Models
    import src.models  # noqa: F401

    # Parsers
    import src.parsers  # noqa: F401

    # Prompts
    import src.prompts  # noqa: F401

    # Data loaders
    import src.data_loader.data_loader_registry  # noqa: F401
    # Note: importing registry might not be enough if loaders are in submodules.
    # But usually __init__ or registry imports them? 
    # Let's import the base modules/packages where registration happens.
    # The file is src/data_loader/data_loader_registry.py
    # But loaders are in data_loader_argument.py etc.
    # We should make sure they are imported.
    # Actually, looking at `src/bootstrap.py` structure, it imports packages.
    import src.data_loader.data_loader_argument
    
    # Unified stages are lazy-loaded on first use via src.pipeline.registry.
    # No eager import of src.stages here.

    # # Split strategies
    # import src.data_split_strategies  # noqa: F401
