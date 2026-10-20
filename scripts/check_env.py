for pkg in ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "catboost", "pyarrow"]:
    try:
        m = __import__(pkg)
        ver = getattr(m, '__version__', 'unknown')
        print(f"{pkg:15s}: available (version {ver})")
    except ImportError:
        print(f"{pkg:15s}: NOT installed")
