"""Strict JSON serialization and input helpers."""
import json, math
from datetime import date, datetime
from pathlib import Path
import numpy as np
import pandas as pd

def unavailable(message, **extra):
    return {'status':'requires_data', 'message':message, **extra}

def finite(v, name, lower=None, upper=None):
    if isinstance(v, (bool,np.bool_)):
        raise ValueError(f'{name}: expected a numeric value')
    try:
        x=float(v)
    except (TypeError,ValueError):
        raise ValueError(f'{name}: expected a numeric value') from None
    if not math.isfinite(x) or (lower is not None and x<lower) or (upper is not None and x>upper):
        raise ValueError(f'{name}: invalid range or non-finite value')
    return x

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if path else None


def protected(fn,*args):
    try: return fn(*args)
    except (ValueError,KeyError,FileNotFoundError,TypeError,ImportError,OSError,AttributeError,IndexError) as exc:
        return {'status':'invalid_data','message':str(exc)}


def json_ready(value):
    """Convert NumPy scalars and pandas dates without emitting nonstandard NaN."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, date, datetime)):
        return value.isoformat()
    return value

def json_text(value):
    return json.dumps(json_ready(value), indent=2, ensure_ascii=False, allow_nan=False)

def emit(value):
    print(json_text(value))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(value) + "\n", encoding="utf-8")
    return path

def read_object(path):
    def bad_constant(value):
        raise ValueError(f"Non-finite JSON value: {value}")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    result = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad_constant,
                        object_pairs_hook=unique_object)
    if not isinstance(result, dict):
        raise ValueError("JSON root must be an object")
    return result
