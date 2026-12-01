"""Key map of the Bonsai pack: the component that owns each key of model.safetensors (I1, I4)."""

_LM = "language_model."
_FIXED = {
    "embed": "language_model.model.embed_tokens.",
    "norm": "language_model.model.norm.",
    "lm_head": "language_model.lm_head.",
}


def component_names(num_hidden_layers):
    return ["embed"] + [f"layers.{i}" for i in range(num_hidden_layers)] + ["norm", "lm_head"]


def component_prefix(component):
    if component in _FIXED:
        return _FIXED[component]
    index = component[len("layers."):] if component.startswith("layers.") else ""
    if index.isascii() and index.isdigit() and str(int(index)) == index:
        return f"language_model.model.layers.{index}."
    raise KeyError(component)


class BonsaiKeyIndex:
    def __init__(self, components, by_component, ignored):
        self.components = components        # list[str], in component_names order
        self.ignored = ignored              # sorted full keys, never loaded
        self._by_component = by_component   # component -> {local name: full key}

    @classmethod
    def from_keys(cls, keys, num_hidden_layers):
        components = component_names(num_hidden_layers)
        owner = {component_prefix(c): c for c in components}
        by_component = {c: {} for c in components}
        ignored = []
        for key in sorted(keys):
            if not key.startswith(_LM):
                ignored.append(key)
                continue
            prefix = next((p for p in owner if key.startswith(p)), None)
            if prefix is None:
                raise ValueError(f"key {key!r} matches no component of the pack")
            local = key[len(prefix):]
            if not local:
                raise ValueError(f"key {key!r} has no local name")
            by_component[owner[prefix]][local] = key
        for c in components:
            if not by_component[c]:
                raise ValueError(f"component {c!r} has no key in the pack")
        return cls(components, by_component, ignored)

    def keys_for(self, component):
        return dict(self._by_component[component])   # KeyError for an unknown component
