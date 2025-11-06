from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Annotated, get_origin, get_args, get_type_hints, Union
from collections import OrderedDict
import types as pytypes

_NO_DEFAULT = object()

class Direction(StrEnum):
    IN = "in"
    OUT = "out"

@dataclass(frozen=True, slots=True, kw_only=True)
class Field:
    role: Direction
    desc: str = ""
    required: bool = True
    default: Any = _NO_DEFAULT

def In(desc: str = "", **kw) -> Field:
    return Field(role=Direction.IN, desc=desc, **kw)

def Out(desc: str = "", **kw) -> Field:
    return Field(role=Direction.OUT, desc=desc, **kw)

@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    type: Any
    role: Direction
    desc: str = ""
    required: bool = True
    default: Any = _NO_DEFAULT

def _peel_field_meta(tp: Any) -> tuple[Any, Field | None]:
    if get_origin(tp) is Annotated:
        args = get_args(tp)
        base_type = args[0]
        meta = next((m for m in args[1:] if isinstance(m, Field)), None)
        return base_type, meta
    return tp, None

def format_field_value(field_spec: FieldSpec, value: Any) -> str:
    """Format a field value for display in prompts."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict, tuple, set, frozenset)):
        import json
        return json.dumps(value, indent=2)
    return str(value)

def get_field_description_string(fields: dict[str, FieldSpec]) -> str:
    """Format field descriptions for system message."""
    lines = []
    for name, spec in fields.items():
        type_str = getattr(spec.type, '__name__', str(spec.type))
        desc_part = f": {spec.desc}" if spec.desc else ""
        required_part = "" if spec.required else " (optional)"
        default_part = f" [default: {spec.default}]" if spec.default is not _NO_DEFAULT else ""
        lines.append(f"- {name} ({type_str}){required_part}{default_part}{desc_part}")
    return "\n".join(lines)

# validation helper
def validate_type(value: Any, expected: Any, path: str, *, strict: bool = False) -> Any:
    if get_origin(expected) is Annotated:
        expected = get_args(expected)[0]
    if expected is Any or expected is object:
        return value

    origin = get_origin(expected)
    args = get_args(expected)

    if origin in (Union, pytypes.UnionType):
        errors = []
        for t in args:
            try:
                return validate_type(value, t, path, strict=strict)
            except Exception as e:
                errors.append(e)
        raise TypeError(f"{path}: {value!r} doesn't match any of {args}")

    if expected is type(None):
        if value is None:
            return None
        raise TypeError(f"{path}: expected None, got {type(value).__name__}")

    if expected in (str, int, float, bool):
        if isinstance(value, expected):
            return value
        if not strict:
            try:
                if expected is bool and isinstance(value, str):
                    lv = value.lower()
                    if lv in ("true", "1", "yes"): return True
                    if lv in ("false", "0", "no"): return False
                    raise ValueError(f"Cannot coerce '{value}' to bool")
                return expected(value)
            except Exception as e:
                raise TypeError(f"{path}: expected {expected.__name__}, got {type(value).__name__}") from e
        raise TypeError(f"{path}: expected {expected.__name__}, got {type(value).__name__}")

    if origin is list:
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected list, got {type(value).__name__}")
        elem_t = args[0] if args else Any
        return [validate_type(v, elem_t, f"{path}[{i}]", strict=strict) for i, v in enumerate(value)]

    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected dict, got {type(value).__name__}")
        if len(args) == 2:
            kt, vt = args
            return {
                validate_type(k, kt, f"{path}.key", strict=strict):
                validate_type(v, vt, f"{path}[{k!r}]", strict=strict)
                for k, v in value.items()
            }
        return value

    if origin is tuple:
        if not isinstance(value, tuple):
            raise TypeError(f"{path}: expected tuple, got {type(value).__name__}")
        if args and args[-1] is Ellipsis:
            elem_t = args[0]
            return tuple(validate_type(v, elem_t, f"{path}[{i}]", strict=strict) for i, v in enumerate(value))
        if len(args) != len(value):
            raise ValueError(f"{path}: expected tuple of length {len(args)}, got {len(value)}")
        return tuple(validate_type(v, t, f"{path}[{i}]", strict=strict) for i, (v, t) in enumerate(zip(value, args)))

    if origin in (set, frozenset):
        if not isinstance(value, (set, frozenset)):
            raise TypeError(f"{path}: expected set, got {type(value).__name__}")
        elem_t = args[0] if args else Any
        validated = {validate_type(v, elem_t, f"{path}[]", strict=strict) for v in value}
        return frozenset(validated) if origin is frozenset else validated

    if isinstance(value, expected):
        return value

    raise TypeError(f"{path}: expected {expected}, got {type(value).__name__}")

class InterfaceMeta(type):
    def __prepare__(name, bases, **kwds):
        return OrderedDict()

    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)

        # Start with inherited fields, preserving first-appearance order
        fields_by_name: OrderedDict[str, FieldSpec] = OrderedDict()
        for base in bases:
            base_fields = getattr(base, "_fields", None)
            if base_fields:
                for f in base_fields:
                    if f.name not in fields_by_name:
                        fields_by_name[f.name] = f

        declared_order = list(namespace.get("__annotations__", {}).keys())
        hints = get_type_hints(cls, include_extras=True)

        for field_name in declared_order:
            tp = hints.get(field_name)
            if tp is None:
                continue
            base_type, field_meta = _peel_field_meta(tp)
            if not isinstance(field_meta, Field):
                field_meta = In()
            required = field_meta.required if field_meta.default is _NO_DEFAULT else False
            fields_by_name[field_name] = FieldSpec(
                name=field_name,
                type=base_type,
                role=field_meta.role,
                desc=field_meta.desc,
                required=required,
                default=field_meta.default,
            )

        instructions = (cls.__doc__ or "").strip()
        if not instructions:
            ins = [f for f in fields_by_name.values() if f.role is Direction.IN]
            outs = [f for f in fields_by_name.values() if f.role is Direction.OUT]
            instructions = f"Given {', '.join(x.name for x in ins)}, produce {', '.join(x.name for x in outs)}"

        cls._fields = tuple(fields_by_name.values())
        cls._instructions = instructions
        return cls

    @property
    def fields(cls) -> tuple[FieldSpec, ...]:
        return cls._fields

    @property
    def inputs(cls) -> list[str]:
        return [f.name for f in cls._fields if f.role is Direction.IN]

    @property
    def outputs(cls) -> list[str]:
        return [f.name for f in cls._fields if f.role is Direction.OUT]

    @property
    def input_fields(cls) -> dict[str, FieldSpec]:
        return {f.name: f for f in cls._fields if f.role is Direction.IN}

    @property
    def output_fields(cls) -> dict[str, FieldSpec]:
        return {f.name: f for f in cls._fields if f.role is Direction.OUT}

    @property
    def instructions(cls) -> str:
        return cls._instructions

    def __repr__(cls) -> str:
        ins = ", ".join(cls.inputs)
        outs = ", ".join(cls.outputs)
        return f"Interface({ins} -> {outs})"

class Interface(metaclass=InterfaceMeta):
    """Base class for defining LLM interfaces."""

    @classmethod
    def validate(
        cls,
        data: dict[str, Any],
        role: Direction,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        relevant = [f for f in cls._fields if f.role is role]
        result = {}

        for spec in relevant:
            if spec.name not in data:
                if spec.default is not _NO_DEFAULT:
                    result[spec.name] = spec.default
                elif spec.required:
                    raise ValueError(f"Missing required {role} field: {spec.name}")
                else:
                    result[spec.name] = None
            else:
                value = data[spec.name]
                result[spec.name] = validate_type(
                    value, spec.type, spec.name, strict=strict
                )

        expected = {f.name for f in relevant}
        extras = set(data.keys()) - expected
        if extras:
            raise ValueError(f"Unexpected {role} fields: {extras}")

        return result

    @classmethod
    def validate_inputs(cls, data: dict[str, Any], **kw) -> dict[str, Any]:
        return cls.validate(data, Direction.IN, **kw)

    @classmethod
    def validate_outputs(cls, data: dict[str, Any], **kw) -> dict[str, Any]:
        return cls.validate(data, Direction.OUT, **kw)

    @classmethod
    def from_string(cls, spec: str, instructions: str = "") -> type[Interface]:
        if spec.count("->") != 1:
            raise ValueError("Spec must contain exactly one '->'")
        left, right = (s.strip() for s in spec.split("->"))
        inputs = [s.strip() for s in left.split(",") if s.strip()]
        outputs = [s.strip() for s in right.split(",") if s.strip()]

        ns: dict[str, Any] = {}
        annotations: dict[str, Any] = OrderedDict()
        for n in inputs:
            annotations[n] = Annotated[Any, In()]
        for n in outputs:
            annotations[n] = Annotated[Any, Out()]
        ns["__annotations__"] = annotations

        if not instructions:
            instructions = f"Given {', '.join(inputs)}, produce {', '.join(outputs)}"
        ns["__doc__"] = instructions

        # Create an anonymous subclass that embodies this spec
        return InterfaceMeta(
            f"Interface_{'_'.join(inputs)}__{'_'.join(outputs)}" or "Interface_Anon",
            (cls,),
            ns,
        )

if __name__ == "__main__":
    class Summarize(Interface):
        """Given text, produce a concise summary."""
        text: Annotated[str, In("The text to summarize")]
        max_words: Annotated[int | None, In("Max words in summary", required=False, default=100)]
        summary: Annotated[str, Out("Generated summary")]

    print(Summarize)          # Sygnature(text, max_words -> summary)
    print(Summarize.inputs)   # ['text', 'max_words']

    # Validate inputs
    inputs = Summarize.validate_inputs({
        "text": "Long article...",
        "max_words": "50"  # coerces to int
    })
    print(inputs)  # {'text': 'Long article...', 'max_words': 50}

    # Validate outputs
    outputs = Summarize.validate_outputs({
        "summary": "Brief summary"
    })
    print(outputs)  # {'summary': 'Brief summary'}

    simple = Interface.from_string("question -> answer", "Answer the question")
    print(simple)          # Sygnature(question -> answer)
    print(simple.inputs)   # ['question']