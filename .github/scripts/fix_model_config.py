"""Newer transformers save some settings in a nested rope_parameters block that MLC LLM doesn't read yet
(models trained here, such as Opal-1, are saved that way). Copies them back to the top level where MLC looks."""
import json, sys

path = sys.argv[1]
config = json.load(open(path))
rope = config.get("rope_parameters") or {}
for key in ("rope_theta",):
    if key not in config and key in rope:
        config[key] = rope[key]
if "rope_scaling" not in config and rope.get("rope_type", "default") != "default":
    config["rope_scaling"] = rope
json.dump(config, open(path, "w"), indent=2)
print(f"{path}: rope_theta = {config.get('rope_theta')}")
